"""Prospective, dev-only comparison of two frozen LoRAs and their contract-based composition."""

import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

from stockpilot.decision_agent import run_policy
from stockpilot.rl.branch_train import audit_groups, training_requests
from stockpilot.rl.continual import check_adapter, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Environment, encode, scenario_task
from stockpilot.rl.evaluation import admission, evaluate
from stockpilot.rl.rewards import Reward, verify
from stockpilot.synthesis.export import digest


def public_key(contract):
    """Only fields supplied to the agent before it acts. Unknown contracts fail closed."""
    rules = {k: getattr(contract, k, None) for k in ("constraints", "workflow", "terminal")}
    tools = getattr(contract, "tools", None)
    turns = getattr(contract, "turns", None)
    if not isinstance(tools, dict) or not tools or type(turns) is not int or turns <= 0:
        return None
    if not all(isinstance(v, str) and v.strip() for v in rules.values()):
        return None
    schema = {}
    for tool, args in tools.items():
        if not isinstance(tool, str) or not tool.strip() or not isinstance(args, (tuple, list)):
            return None
        if not all(isinstance(arg, str) and arg.strip() for arg in args):
            return None
        schema[tool] = sorted(args)
    return hashlib.sha256(encode(dict(rules, tools=schema, turns=turns)).encode()).hexdigest()


def training_scope(job, groups, metrics):
    audit_groups(job, groups, metrics)
    active = set()
    for task, line in zip(training_requests(job), groups.read_text().splitlines(), strict=True):
        if task.key in metrics["excluded"]:
            continue
        norm = json.loads(line)["grad_norm"]
        key = public_key(Environment(task).contract)
        if not key or not math.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid evidence for active contract")
        active.add(key)
    if not active:
        raise ValueError("No effective training updates")
    return sorted(active)


def freeze(trial):
    job = json.loads((trial / "job.json").read_text())
    cfg = job["config"]
    if cfg.get("data") or cfg["prompt"] != "basic":
        raise ValueError("This comparison requires the complete public built-in contract")
    adapters = {"parent": Path(job["adapter"]), "candidate": trial / "lora_adapter"}
    for path in adapters.values():
        check_adapter(path)
    evidence = [trial / name for name in ("job.json", "metrics.json", "groups.jsonl")]
    evidence.extend(p / "adapter_model.safetensors" for p in adapters.values())
    inputs = {str(p): digest(p) for p in evidence}
    if inputs != json.loads((trial / "inputs.json").read_text()):
        raise ValueError("Training evidence or adapter changed")
    scope = training_scope(job, trial / "groups.jsonl", json.loads((trial / "metrics.json").read_text()))
    src = Path(__file__).resolve().parents[1] / "src" / "stockpilot"
    files = [Path(__file__).resolve(), src / "decision_agent.py"]
    files.extend(
        src / "rl" / (name + ".py")
        for name in (
            "branch_train",
            "dialogue",
            "environment",
            "evaluation",
            "prompts",
            "rewards",
            "teacher",
            "credit",
        )
    )
    files.extend(p / "adapter_config.json" for p in adapters.values())
    files.extend(p for p in Path(cfg["model"]).iterdir() if p.is_file())
    protocol = {
        "inputs": inputs,
        "files": {str(p): digest(p) for p in files},
        "scope": scope,
        "seed": seed_for(job["seed"], "contract-scope-replication"),
        "per_skill": 48,
        "batch": 16,
        "temperature": 0.0,
        "candidates": 1,
        "max_tokens": cfg["action_tokens"],
        "gate": cfg["gate"],
        "require_net_gain": True,
    }
    return job, adapters, protocol


def compare(parent, other, covered):
    result = {}
    for name, flag in (("all", None), ("covered", True), ("fallback", False)):
        pairs = [(x, y) for x, y, hit in zip(parent, other, covered, strict=True) if flag in (None, hit)]
        wins = sum(b and not a for a, b in pairs)
        losses = sum(a and not b for a, b in pairs)
        result[name] = {
            "tasks": len(pairs),
            "solved": sum(b for _, b in pairs),
            "wins": wins,
            "losses": losses,
            "gain_pp": 100 * (wins - losses) / len(pairs) if pairs else None,
        }
    return result


def assess(traces, covered, job):
    parent = traces["parent"]
    if not parent or any(t.task.split != "dev" for t in parent):
        raise ValueError("Only development scenarios are admissible")
    for task, candidate, scoped, hit in zip(
        parent, traces["candidate"], traces["scoped"], covered, strict=True
    ):
        if task.task != candidate.task or scoped != (candidate if hit else task):
            raise ValueError("Paired evaluation or routing mismatch")
    reports = {name: evaluate(rows, 4) for name, rows in traces.items()}
    solved = {name: [verify(t.replay()).success for t in rows] for name, rows in traces.items()}
    gate = job["config"]["gate"]
    rule = Reward.load(job["reward"])
    before, after = reports["parent"], reports["scoped"]
    result = admission(before, after, 4, gate)
    errors = {
        v: evaluate([t for t in traces["scoped"] if t.task.version == v], v, rule)["misjudgment_rate"]
        for v in range(1, 5)
    }
    result["checks"].update(
        reward=max(errors.values()) <= gate["max_reward_error"],
        trial=after["new_reward"] >= before["new_reward"] - gate["max_trial_drop"],
        net_gain=after["solved"] > before["solved"],
    )
    result.pop("accepted")
    return dict(
        result,
        eligible_for_blind=all(result["checks"].values()),
        reports=reports,
        paired={name: compare(solved["parent"], values, covered) for name, values in solved.items()},
        reward_error_by_stage=errors,
    )


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    job, adapters, protocol = freeze(args.trial.resolve())
    root.mkdir(parents=True, exist_ok=False)
    save(root / "protocol.json", protocol)
    cfg, seed = job["config"], protocol["seed"]
    tasks = [scenario_task(cfg, "dev", v, seed, i) for v in range(1, 5) for i in range(protocol["per_skill"])]
    covered = [public_key(Environment(t).contract) in protocol["scope"] for t in tasks]
    save(
        root / "routes.json", [{"task": asdict(t), "covered": c} for t, c in zip(tasks, covered, strict=True)]
    )
    batch = protocol["batch"]
    llm = LLM(
        model=cfg["model"],
        enable_lora=True,
        max_lora_rank=cfg["rank"],
        max_loras=1,
        enable_prefix_caching=False,
        max_num_seqs=batch,
        max_num_batched_tokens=4096,
        max_model_len=4864,
        dtype="bfloat16",
        enforce_eager=True,
        seed=seed,
        generation_config="vllm",
        gpu_memory_utilization=0.56,
    )
    params = SamplingParams(
        temperature=protocol["temperature"],
        n=protocol["candidates"],
        top_p=1.0,
        top_k=-1,
        max_tokens=protocol["max_tokens"],
        seed=seed,
    )
    requests = {name: LoRARequest(name, i, str(path)) for i, (name, path) in enumerate(adapters.items(), 1)}
    traces, tokens = {}, {}
    # Physically run all three arms. The same grouping and order apply to both controls.
    for name in (*requests, "scoped"):
        rows = [None] * len(tasks)
        tokens[name] = 0
        for hit in (False, True):
            which = ("candidate" if hit else "parent") if name == "scoped" else name
            indices = [i for i, selected in enumerate(covered) if selected == hit]
            for start in range(0, len(indices), batch):
                ids = indices[start : start + batch]
                output, used = run_policy(llm, requests[which], [tasks[i] for i in ids], params)
                for i, t in zip(ids, output, strict=True):
                    rows[i] = t
                tokens[name] += used
        traces[name] = rows
        with (root / f"{name}.jsonl").open("x") as stream:
            for trace in rows:
                stream.write(encode(asdict(trace)) + "\n")
        print(name, "tokens", tokens[name], flush=True)
    if protocol != freeze(args.trial.resolve())[2]:
        raise ValueError("Protocol changed during evaluation")
    result = assess(traces, covered, job)
    save(root / "decision.json", dict(result, generated=tokens))
    print(result["paired"], result["checks"])


if __name__ == "__main__":
    main()
