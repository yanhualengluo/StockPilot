"""Train an allocation policy on the frozen agent's proposed plans. Only train scenarios enter fitting."""

import argparse
import json
import os
import random
from dataclasses import asdict
from pathlib import Path

from stockpilot.decision_agent import run_policy
from stockpilot.rl.continual import check_adapter, read_traces, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import contract, encode, scenario_task
from stockpilot.synthesis.export import digest


def engine(model, adapter, seed):
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=str(model),
        distributed_executor_backend="uni",
        enable_lora=True,
        max_lora_rank=16,
        max_loras=1,
        enable_prefix_caching=False,
        max_num_seqs=128,
        max_num_batched_tokens=8192,
        max_model_len=4864,
        dtype="bfloat16",
        enforce_eager=True,
        seed=seed,
        generation_config="vllm",
        gpu_memory_utilization=0.65,
    )
    params = SamplingParams(temperature=0.0, top_p=1.0, top_k=-1, max_tokens=96, seed=seed)
    return llm, LoRARequest("strong_sft", 1, str(adapter)), params


def requests(seed, count):
    tasks = [
        scenario_task({}, "train", stage, seed, i)
        for stage in range(1, 5)
        if "plan" in contract(stage, True).tools
        for i in range(count)
    ]
    random.Random(seed).shuffle(tasks)
    return tasks


def collect(args):
    seed = seed_for(args.seed, "source-proposals")
    tasks = requests(seed, args.count)
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    check_adapter(args.adapter)
    stamp = {
        "seed": seed,
        "count": args.count,
        "adapter": digest(args.adapter / "adapter_model.safetensors"),
        "config": digest(args.adapter / "adapter_config.json"),
        "model": str(args.model),
    }
    llm, lora, params = engine(args.model, args.adapter, seed)
    tokens = 0
    path = root / "train.jsonl"
    with path.open("x") as log:
        for start in range(0, len(tasks), 96):
            traces, used = run_policy(llm, lora, tasks[start : start + 96], params)
            for trace in traces:
                log.write(encode(asdict(trace)) + "\n")
            log.flush()
            tokens += used
            print("Collected", start + len(traces), tokens, flush=True)
    save(root / "bank.json", dict(stamp, traces=digest(path), tokens=tokens))


def load_bank(args):
    path = args.bank / "train.jsonl"
    stamp = json.loads((args.bank / "bank.json").read_text())
    if (
        stamp["traces"] != digest(path)
        or stamp["model"] != str(args.model)
        or stamp["adapter"] != digest(args.adapter / "adapter_model.safetensors")
        or stamp["config"] != digest(args.adapter / "adapter_config.json")
    ):
        raise ValueError("SFT model or proposal bank changed")
    rows = read_traces(path)
    if [r.task for r in rows] != requests(stamp["seed"], stamp["count"]):
        raise ValueError("Unexpected training requests")
    return stamp, rows


def prepare_value(args, seed):
    """Fit the feedback-only policy before constructing any controls with expert labels."""
    import copy

    import torch

    from stockpilot.rl.move_train import fit_values, practice, snapshots
    from stockpilot.rl.moves import MovePolicy, ValuePolicy

    torch.set_num_threads(1)
    _, rows = load_bank(args)
    phases = (snapshots(rows[: len(rows) // 2]), snapshots(rows[len(rows) // 2 :]))
    path = args.output / str(seed)
    path.mkdir()
    torch.manual_seed(seed)
    initial = ValuePolicy()
    torch.save(initial.state_dict(), path / "keep.pt")
    report = {}
    for tag, mix in (("local", 0.5), ("uniform", 1.0)):
        head = copy.deepcopy(initial)
        with (path / (tag + ".jsonl")).open("x") as output:
            report[tag] = [
                fit_values(
                    head,
                    xs,
                    seed + i,
                    lr=lr,
                    exploration=mix,
                    audit=lambda entry: output.write(encode(entry) + "\n"),
                )
                for i, (xs, lr) in enumerate(zip(phases, (0.01, 0.005), strict=True))
            ]
        torch.save(head.state_dict(), path / (tag + ".pt"))
    # Compare both the same architecture and the original high-performing imitation head.
    torch.manual_seed(seed)
    for tag, head, rates in (("bc", initial, (0.01, 0.005)), ("continued", MovePolicy(), (0.005, 0.002))):
        report[tag] = [
            practice(head, xs, seed + i, lr=lr) for i, (xs, lr) in enumerate(zip(phases, rates, strict=True))
        ]
        torch.save(head.state_dict(), path / (tag + ".pt"))
    save(path / "pretraining.json", report)
    return seed


def fit(args):
    import copy

    import torch

    from stockpilot.rl.move_rollout import run_ensemble
    from stockpilot.rl.move_train import correction_targets, practice, snapshots, terminal_step, update
    from stockpilot.rl.moves import MovePolicy, ValuePolicy

    torch.set_num_threads(1)
    stamp, rows = load_bank(args)
    if not args.seeds or len(set(args.seeds)) != len(args.seeds) or len(rows) < 2:
        raise ValueError("Select distinct training seeds, and a nonempty bank for each phase")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    warmup = snapshots(rows[: len(rows) // 2])
    extension = snapshots(rows[len(rows) // 2 :])
    terminal_seed = seed_for(args.seed, "terminal")
    tasks = requests(terminal_seed, 16)
    if {t.task for t in rows}.intersection(tasks):
        raise ValueError("Terminal tasks must be independent of the bank")
    save(
        root / "setup.json",
        {
            "bank": stamp,
            "method": args.method,
            "warmup": len(warmup),
            "extension": len(extension),
            "tasks": [asdict(t) for t in tasks],
            "seeds": args.seeds,
            "group_size": 8,
            "terminal_seed": terminal_seed,
            "terminal_batch": 16,
            "sft_epochs": 12,
            "policy_epochs": 12,
            "terminal_lr": 0.001,
            "source": {
                str(p): digest(p)
                for p in [
                    Path(__file__).resolve(),
                    *sorted((Path(__file__).resolve().parents[1] / "src/stockpilot/rl").glob("move*.py")),
                ]
            },
        },
    )
    models, opts, refs, generators, summaries = {}, {}, {}, {}, {}
    if args.method == "value":
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(
            max_workers=min(len(args.seeds), 6), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            jobs = [pool.submit(prepare_value, args, seed) for seed in args.seeds]
            for job in jobs:
                print("Collected action feedback", job.result(), flush=True)
    for seed in args.seeds:
        path = root / str(seed)
        torch.manual_seed(seed)
        if args.method == "value":
            report = json.loads((path / "pretraining.json").read_text())
            controls = {"rl": ValuePolicy(), "bc": ValuePolicy(), "continued": MovePolicy()}
            for name, head in controls.items():
                file = "local" if name == "rl" else name
                head.load_state_dict(torch.load(path / (file + ".pt"), map_location="cpu", weights_only=True))
        else:
            path.mkdir()
            warm = MovePolicy()
            report = {"sft": practice(warm, warmup, seed)}
            torch.save(warm.state_dict(), path / "sft.pt")
            controls = {name: copy.deepcopy(warm) for name in ("continued", "rl")}
            for name, head in controls.items():
                report[name] = practice(head, extension, seed + 1, rl=name == "rl", lr=0.002)
            torch.save(controls["rl"].state_dict(), path / "local.pt")
            controls["local_bc"] = copy.deepcopy(controls["rl"])
        models[seed] = controls
        refs[seed] = copy.deepcopy(controls["rl"]).requires_grad_(False)
        opts[seed] = {name: torch.optim.AdamW(head.parameters(), lr=0.001) for name, head in controls.items()}
        generators[seed] = torch.Generator().manual_seed(seed_for(seed, "sample-edits"))
        report["terminal"] = []
        summaries[seed] = report
        print("Prepared", seed, report.get("rl", report.get("local")), flush=True)

    llm, lora, params = engine(args.model, args.adapter, terminal_seed)
    for start in range(0, len(tasks), 16):
        batch = tasks[start : start + 16]
        episodes = run_ensemble(
            llm, lora, batch, params, {s: m["rl"] for s, m in models.items()}, generators=generators
        )
        for seed, group in episodes.items():
            path = root / str(seed)
            heads = models[seed]
            with (path / "train.jsonl").open("a") as log:
                for ep in group:
                    log.write(
                        encode(
                            {
                                "trace": asdict(ep.trace),
                                "proposals": ep.proposals,
                                "logp": [p for _, _, p in ep.decisions],
                                "tokens": ep.tokens,
                            }
                        )
                        + "\n"
                    )
            stats = terminal_step(heads["rl"], refs[seed], opts[seed]["rl"], group)
            targets = correction_targets(group)
            for name in heads.keys() - {"rl"}:
                stats[name] = update(opts[seed][name], [-heads[name].log_probs(m)[i] for m, i in targets])
            stats.update(targets=len(targets), tokens=sum(ep.tokens for ep in group))
            summaries[seed]["terminal"].append(stats)
            print("Terminal", start, seed, stats, flush=True)
    for seed, heads in models.items():
        path = root / str(seed)
        for name, head in heads.items():
            torch.save(head.state_dict(), path / (name + ".pt"))
        save(path / "metrics.json", summaries[seed])
    save(
        root / "complete.json", {str(p.relative_to(root)): digest(p) for p in root.glob("*/*") if p.is_file()}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".runtime/Qwen3-4B"))
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=30191)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--bank", type=Path, help="Frozen proposal bank collected without --bank")
    parser.add_argument("--method", choices=["value", "warm"], default="value")
    parser.add_argument("--seeds", nargs="+", type=int, default=[4720, 5913, 8503])
    args = parser.parse_args()
    args.model, args.adapter = args.model.resolve(), args.adapter.resolve()
    if args.bank:
        fit(args)
    else:
        collect(args)


if __name__ == "__main__":
    main()
