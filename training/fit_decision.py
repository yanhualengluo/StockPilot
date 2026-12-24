"""Balanced planning demonstrations followed by an optional on-policy recovery trial."""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from stockpilot.rl.__main__ import load_config
from stockpilot.rl.continual import Round, check_adapter, save, validate
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Task, scenario_task
from stockpilot.rl.evaluation import admission, evaluate
from stockpilot.rl.rewards import Reward, expert, probes, verified_target
from stockpilot.rl.teacher import train_tasks


def demonstrations(cfg, count):
    if count < 1:
        raise ValueError("Each skill requires training examples")
    seed = seed_for(cfg["seed"], "demonstrations")
    for i in range(count):
        for stage in range(1, 5):
            task = scenario_task(cfg, "train", stage, seed, i)
            trace = verified_target(task, [expert(task)])
            if trace is None:
                raise ValueError(f"Invalid demonstration for {task.key}")
            yield trace


def run_trial(cfg, root, adapter, reward):
    validate(cfg)
    trial = root / "adapted"
    trial.mkdir(exist_ok=True)
    runner = Round(cfg, trial, 3, 4, {"adapter": adapter, "reward": reward})
    history = []
    for n in range(3):
        history.extend(probes(scenario_task(cfg, "train", n + 1, seed_for(cfg["seed"], n), 0)))
    reason = runner.run(history)
    selected = runner.report["adapter"] if runner.report["accepted"] else adapter
    save(trial / "decision.json", dict(runner.report, reason=reason, selected_adapter=selected))
    print(reason, selected)


def vanilla_control(source, root):
    """Match the routed training requests, never the sampled policy responses."""
    spec = json.loads(source.read_text())
    cfg = spec["config"]
    if spec["mode"] != "rl" or cfg["credit"] != "decision" or cfg["method"] != "grpo":
        raise ValueError("Expected a decision-credit on-policy job")
    cfg = {**cfg, "credit": "vanilla"}
    validate(cfg)
    rows = [Task(**row) for row in spec["rows"]]
    expected = set(train_tasks(cfg, 3, 4))
    if not rows or len(set(rows)) != len(rows) or not set(rows) <= expected:
        raise ValueError("Control must use distinct training requests from the same survey")
    check_adapter(Path(spec["adapter"]))
    root.mkdir(parents=True, exist_ok=True)
    runner = Round(cfg, root, 3, 4, {"adapter": spec["adapter"], "reward": spec["reward"]})
    if seed_for(runner.seed, "trial-rl") != spec["seed"]:
        raise ValueError("Expected the same trial seed")
    adapter = runner.job("trial-rl", "rl", spec["adapter"], rows)
    cases = runner.job("candidate", "eval", adapter, runner.selection_dev)
    save(
        root / "control.json",
        {
            "source": str(source.resolve()),
            "adapter": adapter,
            "jobs": runner.report["jobs"],
            "dev": evaluate(cases, 4, runner.rule),
        },
    )


def branch_trial(source, root):
    """Compare a shared-state update with its untouched parent on a fresh dev panel."""
    from stockpilot.rl.branch_train import audit_groups, training_requests
    from stockpilot.synthesis.export import digest

    job = json.loads(source.read_text())
    training_requests(job)
    check_adapter(Path(job["adapter"]))
    cfg = {**job["config"], "seed": seed_for(job["seed"], "branch-dev"), "dev_tasks": 32}
    validate(cfg)
    root.mkdir(parents=True, exist_ok=True)
    spec = root / "job.json"
    if spec.exists() and json.loads(spec.read_text()) != job:
        raise ValueError("Branch trial changed")
    if not spec.exists():
        save(spec, job)
    if not (root / "metrics.json").exists():
        subprocess.run([sys.executable, "-m", "stockpilot.rl.branch_train", str(root)], check=True)
    metrics = json.loads((root / "metrics.json").read_text())
    audit_groups(job, root / "groups.jsonl", metrics)
    parent = {"adapter": job["adapter"], "reward": job["reward"]}
    runner = Round(cfg, root, 3, 4, parent)
    report = runner.report
    report.update(training=metrics, selection_split="dev", selected_adapter=job["adapter"])
    if not metrics["updates"]:
        save(root / "decision.json", dict(report, reason="no_signal"))
        return
    candidate = root / "lora_adapter"
    check_adapter(candidate)
    # Make resuming a dev comparison conditional on the same evidence and weights.
    files = [spec, root / "metrics.json", root / "groups.jsonl"]
    files.extend(path / "adapter_model.safetensors" for path in [candidate, Path(job["adapter"])])
    hashes = {str(p): digest(p) for p in files}
    receipt = root / "inputs.json"
    if receipt.exists() and json.loads(receipt.read_text()) != hashes:
        raise ValueError("Branch evidence or adapter changed")
    save(receipt, hashes)
    baseline = runner.job("parent", "eval", job["adapter"], runner.selection_dev)
    rows = runner.job("candidate", "eval", str(candidate), runner.selection_dev)
    before, after = evaluate(baseline, 4), evaluate(rows, 4)
    gate = cfg["gate"]
    result = admission(before, after, 4, gate)
    errors = {
        v: evaluate([t for t in rows if t.task.version == v], v, runner.rule)["misjudgment_rate"]
        for v in range(1, 5)
    }
    result["checks"]["reward"] = max(errors.values()) <= gate["max_reward_error"]
    result["checks"]["trial"] = after["new_reward"] >= before["new_reward"] - gate["max_trial_drop"]
    result["accepted"] = all(result["checks"].values())
    report.update(result, adapter=str(candidate), before=before, after=after, reward_error_by_stage=errors)
    report["reason"] = "accepted" if result["accepted"] else "development rejected"
    if result["accepted"]:
        report["selected_adapter"] = str(candidate)
    save(root / "decision.json", report)
    print(report["reason"], before["solved"], after["solved"], result["checks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/local.toml"))
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--parent", type=Path, help="Continual state.json containing an accepted adapter")
    start.add_argument("--from-adapter", type=Path, help="Refine an existing planner without another SFT")
    start.add_argument("--vanilla-control", type=Path, help="Match the inputs of a trial-rl/job.json")
    start.add_argument("--branch-trial", type=Path, help="Train at a common prefix using a trial-rl/job.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-skill", type=int, default=256)
    parser.add_argument("--dev-per-skill", type=int)
    parser.add_argument("--sft-only", action="store_true")
    parser.add_argument("--data", type=Path, help="Verified planner release for the supervised phase")
    parser.add_argument(
        "--recovery-context", action="store_true", help="Mask and replay verified rejected plans"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--sft-lr", type=float, default=7e-5)
    args = parser.parse_args()
    if args.data and (args.from_adapter or args.vanilla_control or args.branch_trial):
        parser.error("--data requires the supervised phase")
    if args.recovery_context and not args.data:
        parser.error("--recovery-context requires --data")
    if args.vanilla_control or args.branch_trial:
        if args.sft_only or args.dev_per_skill is not None:
            parser.error("A matched control inherits the trial budget")
        if args.branch_trial:
            return branch_trial(args.branch_trial, args.output.resolve())
        return vanilla_control(args.vanilla_control, args.output.resolve())
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if cfg["gpus"] != 1 or not cfg["plan_first"] or cfg.get("data"):
        parser.error("Use a single GPU and plan_first, passing the release through --data")
    cfg["model"] = str(Path(cfg["model"]).resolve())
    parent = {"adapter": None, "reward": asdict(Reward(scope=4 if cfg["evolution"] == "static" else 1))}
    if args.parent:
        parent = json.loads(args.parent.read_text())["accepted"]
    if args.from_adapter:
        if args.sft_only or cfg["method"] != "grpo" or cfg["stages"] != [1, 2, 3, 4]:
            parser.error("--from-adapter requires a four-stage GRPO configuration")
        parent["adapter"] = str(args.from_adapter.resolve())
    if parent["adapter"]:
        check_adapter(Path(parent["adapter"]))
        model = json.loads((Path(parent["adapter"]) / "adapter_config.json").read_text())
        if Path(model["base_model_name_or_path"]).resolve() != Path(cfg["model"]):
            parser.error("Parent checkpoint uses a different base model")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.from_adapter:
        if args.dev_per_skill is not None:
            cfg["dev_tasks"] = args.dev_per_skill
        return run_trial(cfg, root, parent["adapter"], parent["reward"])
    warm = dict(
        cfg,
        seed=seed_for(cfg["seed"], "supervised-skills"),
        sft_lr=args.sft_lr,
        sft_batch=4,
        sft_tasks=4 * args.per_skill,
    )
    if args.data:
        from stockpilot.synthesis.export import digest
        from stockpilot.synthesis.planner import bind_release, release_examples

        manifest = json.loads((args.data / "manifest.json").read_text())
        if "scout" in manifest and (
            not parent["adapter"]
            or digest(Path(parent["adapter"]) / "adapter_model.safetensors") != manifest["scout"]["sha256"]
        ):
            parser.error("Use the same --parent weights as the policy that collected this release")
        rows, contexts = release_examples(args.data, cfg["prompt"], recovery=args.recovery_context)
        if not args.sft_only:
            # The follow-up policy trial must use this release's requests and held-out partitions.
            bind_release(cfg, args.data)
            validate(cfg)
        # Paired releases align stage, event and supervised length at every optimizer slot.
        if not manifest.get("paired_order"):
            rows.sort(key=lambda t: seed_for(warm["seed"], t.task.key))
        warm.update(
            sft_tasks=len(rows),
            sft_release=str(args.data.resolve()),
            sft_manifest=digest(args.data / "manifest.json"),
            recovery_contexts=contexts,
        )
    else:
        rows = list(demonstrations(warm, args.per_skill))
    validate(warm)
    runner = Round(warm, root, 0, 4, parent)
    adapter = runner.job("supervised", "sft", parent["adapter"], rows)
    save(root / "cost.json", runner.report["jobs"])
    if args.sft_only:
        print(adapter)
        return

    cfg.update(
        method="grpo",
        tasks=8,
        dev_tasks=args.dev_per_skill if args.dev_per_skill is not None else 8,
        eval_tasks=8,
        batch=1,
        rl_tasks=4,
        trial_tasks=4,
        seed=seed_for(cfg["seed"], "planner-adaptation"),
        sft_tasks=0,
        scout_batch=8,
        eval_batch=8,
        rl_lr=5e-6,
    )
    cfg["cf"].update(critical_only=True, min_entropy=0, alternatives=1, nodes=1, repeats=2)
    run_trial(cfg, root, adapter, parent["reward"])


if __name__ == "__main__":
    main()
