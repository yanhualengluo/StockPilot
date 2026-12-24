"""Paired single-stage ablations and cumulative full vs static SFT+GRPO."""

import argparse
import hashlib
import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from stockpilot.rl.__main__ import load_config
from stockpilot.rl.continual import Round, check_adapter, read_traces, resolve_model, run, save, validate
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Task, contract, encode, scenario_task
from stockpilot.rl.evaluation import evaluate
from stockpilot.rl.prompts import STYLES
from stockpilot.rl.rewards import PASS, Reward, expert, misjudged, probes, verify
from stockpilot.rl.routing import K
from stockpilot.rl.teacher import train_tasks

ARMS = {
    "full": {},
    "sft": {"method": "sft"},
    "grpo": {"method": "grpo"},
    "random": {"routing": "random"},
    "reward": {"routing": "reward"},
    "static": {"evolution": "static"},
    "ungated": {"evolution": "ungated"},
    "vanilla": {"credit": "vanilla"},
    "process": {"credit": "process"},
}


def profile(path):
    cfg = load_config(path)
    cfg.update(
        routing="entropy",
        evolution="governed",
        credit="counterfactual",
        seed=seed_for(cfg["seed"], "paired"),
        teacher="",
        stages=[1, 2],
        cold_start_tasks=0,
        stage_warmup_tasks=0,
        tasks=48,
        dev_tasks=8,
        eval_tasks=16,
        sft_tasks=1,
        rl_tasks=1,
        trial_tasks=2,
        batch=1,
        sft_batch=1,
        strict_budget=True,
    )
    cfg["cf"].update(match_budget=True, attempts=3, alternatives=1, min_entropy=0.0)
    validate(cfg)
    return cfg


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def initialize(cfg, root):
    """Freeze one training-only start and one K-sample survey before assigning arms."""
    directory = Path(tempfile.mkdtemp(prefix="shared-", dir=root))
    base = {"adapter": None, "reward": asdict(Reward())}
    runner = Round(cfg, directory, 1, 2, base)
    seed = seed_for(cfg["seed"], "warm")
    demos = [expert(scenario_task(cfg, "train", i % 2 + 1, seed, i // 2)) for i in range(32)]
    parent = {**base, "adapter": runner.job("warm", "sft", None, demos)}
    survey = Round(cfg, directory, 1, 2, parent)
    survey.job("scout", "scout", parent["adapter"], train_tasks(cfg, 1, 2))
    shared = {
        "config": cfg,
        "directory": str(directory),
        "parent": parent,
        "adapter_sha256": digest(Path(parent["adapter"]) / "adapter_model.safetensors"),
        "scout_sha256": digest(directory / "scout/traces.jsonl"),
        "jobs": {**runner.report["jobs"], **survey.report["jobs"]},
    }
    save(root / "shared.json", shared)
    return shared


class PairedRound(Round):
    def __init__(self, cfg, directory, shared, reference=None):
        super().__init__(cfg, directory, 1, 2, shared["parent"])
        self.shared = shared
        self.reference = reference

    def job(self, name, mode, adapter, rows):
        if self.reference and name == "trial-sft":
            # A common SFT checkpoint prevents nondeterministic attention gradients
            # from changing the starting policy of reward and credit controls.
            source = Path(self.reference["directory"]) / name
            spec = load(source / "job.json")
            if (
                self.reference["shared_scout"] != self.shared["scout_sha256"]
                or spec["adapter"] != adapter
                or spec["rows"] != [asdict(t) for t in rows]
                or spec["config"] != self.shared["config"]
                or spec["seed"] != seed_for(self.seed, name)
            ):
                raise ValueError("Reward and credit arms require the same SFT inputs")
            check_adapter(source / "lora_adapter")
            (self.directory / name).symlink_to(source, target_is_directory=True)
            self.report["jobs"][name] = {
                **self.reference["jobs"][name],
                "shared_from": "full",
                "allocated_gpu_seconds": 0.0,
                "seconds": 0.0,
            }
            return str(source / "lora_adapter")
        if name != "scout":
            # Each RL optimizer, including each control, generates its own fresh on-policy groups.
            return super().job(name, mode, adapter, rows)
        folder = Path(self.shared["directory"]) / "scout"
        job = load(folder / "job.json")
        traces = read_traces(folder / "traces.jsonl")
        if (
            adapter != job["adapter"]
            or job["seed"] != seed_for(self.seed, name)
            or digest(folder / "traces.jsonl") != self.shared["scout_sha256"]
            or [t.task for t in traces] != [task for task in rows for _ in range(K)]
        ):
            raise ValueError("The paired survey changed")
        self.report["shared_scout"] = self.shared["scout_sha256"]
        return traces


def experiment(cfg, root, shared, arm):
    directory = Path(tempfile.mkdtemp(prefix=arm + "-", dir=root))
    reference = load(root / "full.json") if arm in ("static", "ungated", "process", "vanilla") else None
    runner = PairedRound({**cfg, **ARMS[arm]}, directory, shared, reference)
    report = runner.report
    report["reason"] = runner.run(probes(Task("train", 1, seed_for(cfg["seed"], 0), 0)))
    report["arm"] = arm
    report["directory"] = str(directory)
    jobs = report["jobs"]
    training = [job for name, job in jobs.items() if name.endswith(("-rl", "-sft"))]
    report["cost"] = {
        "updates": sum(j["updates"] for j in training),
        "action_tokens_trained": sum(j.get("action_tokens", 0) for j in training),
        "on_policy_tokens": sum(j["generated_tokens"] for j in training),
        "fork_tokens": sum(j.get("fork_tokens", 0) for j in training),
        "allocated_gpu_seconds": sum(j["allocated_gpu_seconds"] for j in jobs.values()),
    }
    report["matched_updates"] = report["cost"]["updates"] == 2 and not any(
        j.get("excluded") for j in training
    )
    save(directory / "decision.json", report)
    save(root / f"{arm}.json", report)
    print(arm, report["reason"], report["cost"], flush=True)


def measure(cfg, root, shared, arm):
    """Post-decision diagnostics never influence routing, optimizer state or admission."""
    decision = load(root / f"{arm}.json")
    folder = Path(decision["directory"])
    if decision["shared_scout"] != shared["scout_sha256"] or decision["parent"] != shared["parent"]:
        raise ValueError("Unpaired decision")
    directory = Path(tempfile.mkdtemp(prefix="audit-", dir=folder))
    runner = Round({**cfg, **ARMS[arm]}, directory, 1, 2, shared["parent"])
    sft_tasks, policy_rows, candidate = [], 0, None
    for name in ("trial-sft", "trial-rl", "main-sft", "main-rl"):
        if name not in decision["jobs"]:
            continue
        job = load(folder / name / "job.json")
        if job["mode"] == "sft":
            sft_tasks.extend(Task(**row["task"]) for row in job["rows"])
        else:
            policy_rows += len(read_traces(folder / name / "traces.jsonl"))
        if decision["jobs"][name]["updates"]:
            candidate = str(folder / name / "lora_adapter")

    # Use the otherwise unused SFT draw slots to measure the initial policy on
    # those training tasks. These trajectories are never passed to either optimizer.
    diagnostics = []
    if sft_tasks:
        diagnostics = runner.job("sft-diagnostic", "scout", shared["parent"]["adapter"], sft_tasks)
    if decision["accepted"]:
        if candidate != decision["adapter"]:
            raise ValueError("Admitted adapter mismatch")
        candidate_eval = decision["evaluation"]
    elif candidate:
        candidate_eval = evaluate(runner.job("candidate-test", "eval", candidate, runner.benchmark), 2)
    else:
        candidate_eval = None
    options = cfg["cf"]
    branch_limit = (
        K
        * options["nodes"]
        * cfg["action_tokens"]
        * (
            options["attempts"]
            + (options["alternatives"] + 1)
            * options["repeats"]
            * (contract(2, cfg.get("plan_first", True)).turns - 1)
        )
    )
    if decision["cost"]["fork_tokens"] > branch_limit * (policy_rows // K):
        raise ValueError("Exceeded fork budget")
    save(
        root / f"{arm}-audit.json",
        {
            "arm": arm,
            "directory": str(directory),
            "jobs": runner.report["jobs"],
            "policy_rows": policy_rows,
            "diagnostic_rows": len(diagnostics),
            "diagnostic_solved": sum(verify(t.replay()).success for t in diagnostics),
            "fork_ceiling_per_rl_group": branch_limit,
            "matched": decision["matched_updates"] and len(diagnostics) + policy_rows == 2 * K,
            "candidate": candidate,
            "candidate_evaluation": candidate_eval,
            "selected_evaluation": decision["evaluation"],
        },
    )


def compare_prompts(cfg, root, adapter):
    """Keep weights, business cases and decoding fixed. Select only on dev."""
    validate(cfg)
    adapter = adapter.resolve()
    check_adapter(adapter)
    weights = adapter / "adapter_model.safetensors"
    sha = digest(weights)
    parent = {"adapter": str(adapter), "reward": asdict(Reward())}
    stage = cfg["stages"][-1]
    folder = Path(tempfile.mkdtemp(prefix="prompts-", dir=root))

    def score(style, split):
        if digest(weights) != sha:
            raise ValueError("Prompt experiment adapter changed")
        directory = folder / style
        directory.mkdir(exist_ok=True)
        runner = Round({**cfg, "prompt": style}, directory, 0, stage, parent)
        cases = runner.selection_dev if split == "dev" else runner.benchmark
        traces = runner.job(split, "eval", str(adapter), cases)
        summary = evaluate(traces, stage)
        return {
            "solved": summary["solved"],
            "tasks": summary["tasks"],
            "generated": runner.report["jobs"][split]["generated_tokens"],
            "calls_per_task": summary["calls_per_task"],
            "skills": {v: evaluate([t for t in traces if t.task.version == v], v) for v in cfg["stages"]},
        }

    dev = {style: score(style, "dev") for style in STYLES}
    candidate = max(
        (s for s in STYLES if s != "basic"), key=lambda s: (dev[s]["solved"], -dev[s]["generated"])
    )
    selection = {
        "adapter_sha256": sha,
        "dev": dev,
        "candidate": candidate,
        "selected": candidate if dev[candidate]["solved"] > dev["basic"]["solved"] else "basic",
    }
    save(folder / "selection.json", selection)
    results = {style: score(style, "eval") for style in ("basic", candidate)}
    save(folder / "evaluation.json", results)
    print(folder, {style: row["solved"] for style, row in results.items()})


def retained_metrics(traces, stage, reward, previous):
    """Post-decision diagnostics. No held-out predictions enter a training gate."""
    cases = [(t.task, verify(t.replay())) for t in traces]
    solved = {t.key for t, j in cases if j.success}
    old = {t.key for t, _ in cases if t.version < stage}
    if not previous.issubset({t.key for t, _ in cases}):
        raise ValueError("Historical benchmark changed")
    retained = previous & old
    lost = retained - solved
    high = [j for _, j in cases if reward.score(j) >= PASS]
    false_positives = sum(not j.success for j in high)
    metrics = {
        "retained_reference": len(retained),
        "lost": sorted(lost),
        "forgetting": len(lost) / len(retained) if retained else None,
        "reward_error": fmean(misjudged(reward, j) for _, j in cases),
        "high_rewards": len(high),
        "false_positives": false_positives,
        "high_reward_error": false_positives / len(high) if high else None,
    }
    return solved, metrics


def frozen_benchmark(root, state):
    # Evaluate each selected checkpoint once, after all admission decisions.
    # Keeping identical inputs and batch boundaries prevents numerical drift
    # from appearing as forgetting when the same checkpoint survives a rollback.
    cfg = {**state["config"], **state["models"]}
    if len(state["ledger"]) != len(cfg["stages"]) * cfg["rounds_per_stage"]:
        raise ValueError("The continual run has not finished")
    if cfg.get("eval_batch"):
        cfg["eval_batch"] = min(cfg["eval_batch"], cfg["eval_tasks"])
    stage = cfg["stages"][-1]
    tasks = [Task(**item) for item in load(Path(state["ledger"][-1]) / "held-out/job.json")["rows"]]
    results, cost = {}, {}
    for entry in state["ledger"]:
        report = load(Path(entry) / "decision.json")
        parent = report["parent"]
        adapter = report["adapter"] if report["accepted"] else parent["adapter"]
        if adapter in results:
            continue
        folder = root / "recheck" / str(report["round"])
        folder.mkdir(parents=True, exist_ok=True)
        runner = Round(cfg, folder, 0, stage, parent)
        results[adapter] = runner.job("fixed-benchmark", "eval", adapter, tasks)
        cost[report["round"]] = runner.report["jobs"]["fixed-benchmark"]
    return results, cost


def summarize(root, recheck=False):
    state = load(root / "state.json")
    fixed, cost_extra = frozen_benchmark(root, state) if recheck else ({}, {})
    rows, previous = [], set()
    for entry in state["ledger"]:
        path = Path(entry)
        report = load(path / "decision.json")
        stage = report["stage"]
        parent = report["parent"]
        selected = report["adapter"] if report["accepted"] else parent["adapter"]
        rule = Reward.load(report["candidate_reward"] if report["accepted"] else parent["reward"])
        survey = load(path / "scout/job.json")
        test = load(path / "held-out/job.json")
        if survey["adapter"] != parent["adapter"] or test["adapter"] != selected:
            raise ValueError("Parent, candidate or selected checkpoint mismatch")
        if (
            report["accepted"]
            and "delta" in report.get("audit", {})
            and not report["jobs"].get("trial-rl", {}).get("updates")
        ):
            raise ValueError("Reward promotion without an effective GRPO trial")
        sampled = read_traces(path / "scout/traces.jsonl")
        if [t.task for t in sampled] != [Task(**r) for r in survey["rows"] for _ in range(K)]:
            raise ValueError("Survey group mismatch")
        traces = read_traces(path / "held-out/traces.jsonl")
        result = evaluate(traces, stage)
        if result != report["evaluation"] or any(t.task.split != "eval" for t in traces):
            raise ValueError("Frozen evaluation mismatch")
        changed = []
        if recheck:
            repeated = [t for t in fixed[selected] if t.task.version <= stage]
            if [t.task for t in repeated] != [t.task for t in traces]:
                raise ValueError("Held-out tasks changed between stages")
            changed = [
                t.task.key for t, other in zip(traces, repeated, strict=True) if t.actions != other.actions
            ]
            traces = repeated
            result = evaluate(traces, stage)
        previous, errors = retained_metrics(traces, stage, rule, previous)
        rl = [j for k, j in report["jobs"].items() if k.endswith("-rl")]
        updates = sum(j["updates"] for j in rl)
        cost = {
            **report["cost"],
            "scout_draws": K * len(survey["rows"]),
            "policy_draws": K * sum(j["tasks"] for j in rl),
            "sft_examples": sum(j["tasks"] for k, j in report["jobs"].items() if k.endswith("-sft")),
            "rl_updates": updates,
            "fork_tokens": sum(j["fork_tokens"] for j in rl),
        }
        rows.append(
            {
                "stage": stage,
                "round": report["round"],
                "accepted": report["accepted"],
                "reason": report["reason"],
                "evaluation": result,
                "online_solved": report["evaluation"]["solved"],
                "recheck_changed_actions": changed,
                "diagnostics": errors,
                "cost": cost,
                "policy_entropy": report.get("policy_entropy"),
                "kl": sum(j.get("kl", 0) * j["updates"] for j in rl) / updates if updates else None,
                "nonzero_credit": sum(j.get("nonzero_steps", 0) for j in rl),
                "benchmark": digest_keys(test),
                "survey": digest_keys(survey),
            }
        )
    return {
        "rounds": rows,
        "teacher_seconds": state.get("teacher", {}).get("seconds", 0),
        "recheck_jobs": cost_extra,
    }


def digest_keys(job):
    return hashlib.sha256(encode(job["rows"]).encode()).hexdigest()


def continual_comparison(cfg, root):
    # Same routing, stage schedule, budget ceilings and model gates. Baseline
    # branches consume sampling budget but never influence vanilla GRPO.
    common = {**cfg, "method": "full", "cf": {**cfg["cf"], "match_budget": True}}
    for name, evolution, credit in [("full", "governed", "counterfactual"), ("static", "static", "vanilla")]:
        folder = root / name
        run({**common, "evolution": evolution, "credit": credit}, folder)
    results = {name: summarize(root / name, recheck=True) for name in ("full", "static")}
    matched = []
    for first, second in zip(results["full"]["rounds"], results["static"]["rounds"], strict=True):
        if any(first[k] != second[k] for k in ("stage", "round", "benchmark", "survey")):
            raise ValueError("Unpaired tasks")
        matched.append(
            all(
                first["cost"][k] == second["cost"][k]
                for k in ("updates", "rl_updates", "sft_examples", "policy_draws", "scout_draws")
            )
        )
    save(root / "comparison.json", {**results, "matched_updates_and_draws": matched})
    print("Matched updates and draws by round", matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("training/verify.toml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="*", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--prompt-adapter", type=Path, help="Compare prompts with a fixed LoRA, no training")
    parser.add_argument("--continual", action="store_true", help="Run cumulative full vs static SFT+GRPO")
    args = parser.parse_args()
    if args.continual:
        if args.prompt_adapter:
            parser.error("Choose one experiment")
        return continual_comparison(load_config(args.config), args.output.resolve())
    cfg = load_config(args.config) if args.prompt_adapter else profile(args.config)
    root = args.output.resolve()
    cfg["model"] = resolve_model(cfg["model"])
    root.mkdir(parents=True, exist_ok=True)
    if args.prompt_adapter:
        return compare_prompts(cfg, root, args.prompt_adapter)
    manifest = root / "shared.json"
    shared = load(manifest) if manifest.exists() else initialize(cfg, root)
    adapter = Path(shared["parent"]["adapter"])
    check_adapter(adapter)
    if cfg != shared["config"] or digest(adapter / "adapter_model.safetensors") != shared["adapter_sha256"]:
        raise ValueError("Experiment settings or parent changed. Use a new output directory.")
    arms = list(args.arms)
    if set(arms).intersection({"static", "ungated", "vanilla", "process"}):
        arms = ["full", *(a for a in arms if a != "full")]
    for arm in arms:
        if not (root / f"{arm}.json").exists():
            experiment(cfg, root, shared, arm)
        if not (root / f"{arm}-audit.json").exists():
            measure(cfg, root, shared, arm)


if __name__ == "__main__":
    main()
