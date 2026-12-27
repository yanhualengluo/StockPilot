"""On-policy terminal GRPO on frozen Qwen3 representations, with a rank-8 action adapter."""

import argparse
import hashlib
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from stockpilot.care.simulation import ACTIONS, LETTERS, LIMIT, PROMPT, Episode, expert, split


class Features:
    """Qwen is frozen. Repeated calls with the same fully observable history share one forward pass."""

    def __init__(self, base):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, padding_side="right")
        self.net = AutoModelForCausalLM.from_pretrained(
            base,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            attn_implementation="sdpa",
        ).eval()
        self.net.requires_grad_(False)
        self.cache = {}
        ids = [self.tokenizer.encode(a, add_special_tokens=False) for a in LETTERS]
        assert all(len(v) == 1 for v in ids)
        self.weights = self.net.get_output_embeddings().weight[[i[0] for i in ids]].float().cpu()
        self.tokens = 0

    @torch.no_grad()
    def __call__(self, observations):
        missing = list(dict.fromkeys(x for x in observations if x not in self.cache))
        for j in range(0, len(missing), 32):
            batch = missing[j : j + 32]
            prompts = [
                self.tokenizer.apply_chat_template(
                    [{"role": "system", "content": PROMPT}, {"role": "user", "content": text}],
                    tokenize=False,
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                for text in batch
            ]
            enc = self.tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(
                "cuda"
            )
            idx = enc.attention_mask.sum(-1) - 1
            self.tokens += int(enc.attention_mask.sum())
            out = self.net.model(**enc, use_cache=False).last_hidden_state
            features = out[torch.arange(len(batch)), idx].float().cpu()
            self.cache.update(zip(batch, features, strict=True))
        return torch.stack([self.cache[x] for x in observations])


class Adapter(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.register_buffer("base", weights, persistent=False)
        self.a = nn.Linear(weights.size(1), 8, bias=False)
        self.b = nn.Linear(8, weights.size(0), bias=False)
        nn.init.zeros_(self.b.weight)

    def forward(self, x, mask):
        raw = x @ self.base.T
        return (raw + self.b(self.a(x))).masked_fill(~mask, -1e4)


def batch(features, episodes):
    x = features([e.observe() for e in episodes])
    mask = torch.zeros((len(episodes), len(LETTERS)), dtype=torch.bool)
    for i, e in enumerate(episodes):
        mask[i, e.legal()] = True
    return x, mask


def supervise(pi, features, tasks):
    demos = []
    labels = []
    for t in tasks:
        e = Episode(t)
        for a in expert(t):
            demos.append(deepcopy(e))
            labels.append(a)
            e.step(a)
    x, mask = batch(features, demos)
    y = torch.tensor(labels)
    opt = torch.optim.AdamW(pi.parameters(), lr=0.006)
    for epoch in range(24):
        for idx in torch.randperm(len(y)).split(128):
            loss = nn.functional.cross_entropy(pi(x[idx], mask[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pi.parameters(), 1)
            opt.step()
    accuracy = (pi(x, mask).argmax(-1) == y).float().mean().item()
    print("expert steps", len(demos), "accuracy", accuracy, flush=True)
    return {"steps": len(demos), "epochs": 24, "action_accuracy": accuracy}


@torch.no_grad()
def rollout(pi, features, tasks, group=1):
    envs = [Episode(t) for t in tasks for _ in range(group)]
    records = []
    for _ in range(LIMIT):
        active = [i for i, e in enumerate(envs) if not e.done]
        if not active:
            break
        x, mask = batch(features, [envs[i] for i in active])
        logits = pi(x, mask)
        action = logits.argmax(-1) if group == 1 else torch.multinomial(logits.softmax(-1), 1).flatten()
        old = logits.log_softmax(-1).gather(1, action[:, None]).flatten()
        records.append((x, mask, action, old, torch.tensor(active)))
        for idx, a in zip(active, action.tolist(), strict=True):
            envs[idx].step(a)
    return envs, records


def improve(sft, features, tasks, seed):
    torch.manual_seed(seed)
    pi = deepcopy(sft)
    opt = torch.optim.AdamW(pi.parameters(), lr=0.00045)
    informative = 0
    total = 0
    group = 8
    for step in range(96):
        chosen = [tasks[i] for i in torch.randint(len(tasks), (24,)).tolist()]
        envs, recs = rollout(pi, features, chosen, group)
        r = torch.tensor([float(e.success) for e in envs]).view(-1, group)
        std = r.std(-1, keepdim=True, unbiased=False)
        informative += int((std > 0).sum())
        total += len(envs)
        adv = ((r - r.mean(-1, keepdim=True)) / (std + 1e-6)).flatten()
        if not adv.any():
            continue
        x, mask, act, old, index = [torch.cat(c) for c in zip(*recs, strict=True)]
        with torch.no_grad():
            ref = sft(x, mask).log_softmax(-1)
        for _ in range(2):
            logp = pi(x, mask).log_softmax(-1)
            ratio = (logp.gather(1, act[:, None]).flatten() - old).exp()
            a = adv[index]
            gain = torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)
            kl = (logp.exp() * (logp - ref)).sum(-1)
            loss = ((0.04 * kl - gain) / torch.bincount(index)[index]).sum() / len(envs)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pi.parameters(), 0.5)
            opt.step()
    print("seed", seed, "groups with reward variation", informative, flush=True)
    return pi, {"trajectories": total, "nonconstant_groups": informative}


def summary(envs):
    return {
        "n": len(envs),
        "passed": sum(e.success for e in envs),
        "mean_actions": round(sum(len(e.actions) for e in envs) / len(envs), 4),
        "wrong_applications": sum(not e.success and e.actions[-1] in (8, 9) for e in envs),
        "failures_by_expected": dict(Counter(ACTIONS[e.task.outcome()] for e in envs if not e.success)),
    }


def paired(a, b):
    d = torch.tensor(
        [int(y.success) - int(x.success) for x, y in zip(a, b, strict=True)], dtype=torch.float64
    )
    g = torch.Generator().manual_seed(153)
    draws = torch.cat([d[torch.randint(len(d), (100, len(d)), generator=g)].mean(1) for _ in range(20)])
    return {
        "rescued": int((d > 0).sum()),
        "regressed": int((d < 0).sum()),
        "delta_pp": d.mean().item() * 100,
        "paired_bootstrap_95_pp": (
            draws.quantile(torch.tensor([0.025, 0.975], dtype=d.dtype)) * 100
        ).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("olist-agent/data/raw"))
    parser.add_argument("--base", type=Path, default=Path(".runtime/qwen-base"))
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    start = time.monotonic()
    opts.out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(712)
    torch.set_num_threads(2)
    groups = split(opts.data)
    train = groups["train"][:1536]
    if min(map(len, groups.values())) < 1000:
        raise ValueError("Insufficient disjoint furniture orders")
    print("splits", {k: len(v) for k, v in groups.items()}, flush=True)
    seen = set(train)
    features = Features(opts.base)
    pi = Adapter(features.weights)
    result = {
        "source": "Olist delivery dates, simulated support tasks",
        "base": "Qwen3-4B frozen",
        "adapted": "rank 8 on ten output actions only",
        "training_orders": len(train),
        "splits": {k: len(v) for k, v in groups.items()},
        "coverage": {
            k: {"distinct_tasks": len(set(v)), "tasks_not_seen_in_sft": sum(t not in seen for t in v)}
            for k, v in groups.items()
            if k in ("dev", "test")
        },
        "budget": {"turns": LIMIT, "tokens_per_action": 1, "greedy_trajectories": 1},
        "sft": supervise(pi, features, train),
    }
    torch.save(pi.state_dict(), opts.out / "sft.pt")
    result["sft"]["sha256"] = hashlib.sha256((opts.out / "sft.pt").read_bytes()).hexdigest()
    policies = {"sft": pi}
    result["grpo"] = {}
    for seed in (56, 71, 91):
        trained, metrics = improve(pi, features, train, seed)
        key = f"grpo_{seed}"
        policies[key] = trained
        result["grpo"][key] = metrics
        torch.save(trained.state_dict(), opts.out / (key + ".pt"))
    for part in ("dev", "test"):
        runs = {k: rollout(p, features, groups[part])[0] for k, p in policies.items()}
        result[part] = {k: summary(e) for k, e in runs.items()}
        for k, envs in runs.items():
            if k != "sft":
                result[part][k]["paired"] = paired(runs["sft"], envs)
        print(part, result[part], flush=True)
        with (opts.out / (part + ".jsonl")).open("w") as f:
            for i in range(len(groups[part])):
                f.write(
                    json.dumps({k: {"steps": v[i].actions, "success": v[i].success} for k, v in runs.items()})
                    + "\n"
                )
    result.update(
        seconds=round(time.monotonic() - start, 2),
        cached_observations=len(features.cache),
        encoded_tokens=features.tokens,
        peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 1024**2),
    )
    (opts.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
