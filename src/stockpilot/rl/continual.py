"""One immutable parent, one atomic decision per round. GPU jobs run in isolated processes."""

import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .credit import seed_for
from .environment import Trace, contract, encode, scenario_task
from .evaluation import admission, evaluate
from .prompts import STYLES
from .rewards import FROZEN, PASS, Reward, evolve, expert, misjudged, probes, verified_target, verify
from .routing import Evidence, K, route
from .teacher import prepare, train_tasks, verified_teachers, warmup_tasks


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(encode(data) + "\n")
    tmp.replace(path)


def read_traces(path):
    return [Trace.load(json.loads(line)) for line in path.read_text().splitlines()]


def artifacts(folder):
    """Bind a successfully completed job to its inputs, scores and exported weights."""
    paths = [
        "job.json",
        "metrics.json",
        "traces.jsonl",
        "lora_adapter/adapter_config.json",
        "lora_adapter/adapter_model.safetensors",
    ]
    digests = {}
    for name in paths:
        path = folder / name
        if path.is_file():
            with path.open("rb") as stream:
                digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def validate(cfg):
    if cfg.get("prompt", "basic") not in STYLES or type(cfg.get("plan_first", True)) is not bool:
        raise ValueError("Invalid prompt or planning configuration")
    choices = {
        "method": {"full", "sft", "grpo"},
        "routing": {"random", "reward", "entropy"},
        "evolution": {"static", "ungated", "governed"},
        "credit": {"vanilla", "process", "counterfactual", "decision"},
    }
    for name, values in choices.items():
        if cfg[name] not in values:
            raise ValueError(f"{name} must be one of {values}")
    if not cfg["stages"] or cfg["stages"] != list(range(1, len(cfg["stages"]) + 1)) or len(cfg["stages"]) > 4:
        raise ValueError("Use a cumulative prefix of [1,2,3,4]")
    if cfg.get("rehearse_previous") and (cfg["method"] != "grpo" or cfg.get("data")):
        raise ValueError("Previous-stage rehearsal requires built-in on-policy training")
    for key in (
        "gpus",
        "tp",
        "batch",
        "tasks",
        "rounds_per_stage",
        "dev_tasks",
        "eval_tasks",
        "trial_tasks",
        "teacher_samples",
        "rank",
        "action_tokens",
    ):
        if cfg[key] <= 0:
            raise ValueError(key)
    if cfg["gpus"] != 1 or cfg["tp"] != 1:
        raise ValueError("StockPilot training uses one GPU")
    if cfg.get("eval_batch", 0) < 0 or (cfg.get("eval_batch") and cfg["gpus"] != 1):
        raise ValueError("A local evaluation batch requires one GPU and a positive batch size")
    if cfg["action_tokens"] > 128 or cfg["sft_tasks"] < 0 or cfg["rl_tasks"] < 0:
        raise ValueError("Invalid task or context budget")
    if min(cfg.get("cold_start_tasks", 0), cfg.get("stage_warmup_tasks", 0)) < 0:
        raise ValueError("Invalid cold-start budget")
    if cfg.get("sft_batch", 1) < 1 or cfg.get("scout_batch", 1) < 1:
        raise ValueError("Invalid local batch size")
    if cfg.get("scout_batch") and cfg["gpus"] != 1:
        raise ValueError("Batched scouting requires a single GPU")
    cf = cfg["cf"]
    if min(cf["nodes"], cf["attempts"], cf["alternatives"]) < 1 or cf["repeats"] < 2:
        raise ValueError("Counterfactual estimates need alternatives and repeated suffixes")


def check_adapter(path):
    import torch
    from safetensors import safe_open

    config = json.loads((path / "adapter_config.json").read_text())
    with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        left = [k for k in keys if k.endswith("lora_A.weight")]
        if (
            config["peft_type"] != "LORA"
            or not left
            or any(k.replace("lora_A.weight", "lora_B.weight") not in keys for k in left)
        ):
            raise ValueError(f"Missing or incomplete PEFT export at {path}")
        for key in keys:
            if not torch.isfinite(weights.get_tensor(key)).all():
                raise ValueError(f"Nonfinite adapter tensor {key} at {path}")


def resolve_model(source):
    """Pin each Hub repository to one snapshot for all rounds."""
    if Path(source).expanduser().is_dir():
        return str(Path(source).expanduser().resolve())
    from huggingface_hub import snapshot_download

    repo, _, revision = source.partition("@")
    return snapshot_download(
        repo_id=repo,
        revision=revision or None,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"],
    )


def regression_digest(directory):
    path = directory / "regression.json"
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def commit(state, directory, report):
    report["regression_sha256"] = regression_digest(directory)
    save(directory / "decision.json", report)
    if report["accepted"]:
        state["accepted"] = {"adapter": report["adapter"], "reward": report["candidate_reward"]}
    state["ledger"].append(str(directory))
    state.pop("pending", None)
    # A failed worker or interrupted write can never advance just one half of the pair.
    save(directory.parent / "state.json", state)


class Round:
    def __init__(self, cfg, directory, number, stage, parent, teacher=None):
        self.cfg, self.directory, self.stage = cfg, directory, stage
        self.seed = seed_for(cfg["seed"], number)
        self.parent = parent
        self.teacher = teacher
        self.rule = Reward.load(parent["reward"])
        self.report = {
            "round": number,
            "stage": stage,
            "parent": parent,
            "contract": asdict(contract(stage, scenario_task(cfg, "train", stage, 0, 0).plan_first)),
            "prompt": scenario_task(cfg, "train", stage, 0, 0).prompt,
            "jobs": {},
            "accepted": False,
        }
        self.selection_dev = [
            scenario_task(cfg, "dev", v, cfg["seed"], i)
            for v in range(1, stage + 1)
            for i in range(cfg["dev_tasks"])
        ]
        self.dev = [t for t in self.selection_dev if t.version == stage]
        self.benchmark = [
            scenario_task(cfg, "eval", v, cfg["seed"], i)
            for v in range(1, stage + 1)
            for i in range(cfg["eval_tasks"])
        ]

    def job(self, name, mode, adapter, rows):
        if not rows:
            raise ValueError(f"Empty {name} job")
        if mode == "scout" and adapter != self.parent["adapter"]:
            raise ValueError("Routing requires the accepted parent")
        print(f"V{self.stage} {name} ({len(rows)} tasks)", flush=True)
        folder = self.directory / name
        spec = {
            "config": self.cfg,
            "seed": seed_for(self.seed, name),
            "mode": mode,
            "adapter": adapter,
            "rows": [asdict(x) for x in rows],
            "reward": asdict(FROZEN if mode == "eval" else self.rule),
        }
        if folder.exists():
            receipt = json.loads((folder / "completed.json").read_text())
            if (folder / "job.json").read_text() != encode(spec) + "\n" or receipt["artifacts"] != artifacts(
                folder
            ):
                raise ValueError(f"Completed job changed: {folder}")
            print(f"Reusing completed job {name}", flush=True)
            return self.result(name, mode, adapter, rows, folder, receipt["seconds"])
        # Never expose an incomplete worker output as a resumable job. In particular,
        # a killed optimizer must sample its own groups when restarted from its parent.
        pending = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.directory))
        save(pending / "job.json", spec)
        before = time.monotonic()
        subprocess.run(
            [sys.executable, "-m", "stockpilot.rl", "--job", str(pending)],
            check=True,
            env={**os.environ, "PYTHONHASHSEED": str(spec["seed"]), "TOKENIZERS_PARALLELISM": "false"},
        )
        elapsed = time.monotonic() - before
        value = self.result(name, mode, adapter, rows, pending, elapsed)
        save(pending / "completed.json", {"seconds": elapsed, "artifacts": artifacts(pending)})
        pending.rename(folder)
        if value == str(pending / "lora_adapter"):
            return str(folder / "lora_adapter")
        return value

    def result(self, name, mode, adapter, rows, folder, elapsed):
        metrics = json.loads((folder / "metrics.json").read_text())
        summary = {
            "tasks": len(rows),
            "seconds": elapsed,
            "allocated_gpu_seconds": elapsed * (1 if mode == "sft" else self.cfg["gpus"]),
            "generated_tokens": metrics.get("generated", 0),
        }
        self.report["jobs"][name] = summary
        if mode in ("rl", "sft"):
            if mode == "rl":
                attempts = metrics["steps"]
                traces = read_traces(folder / "traces.jsonl")
                if [t.task for t in traces] != [task for task in rows for _ in range(K)]:
                    raise ValueError("Incomplete on-policy groups")
                if sum(len(t.entropy) for t in traces) != metrics["generated"]:
                    raise ValueError("On-policy action count mismatch")
                for trace in traces:
                    trace.replay()
                steps = [s for s in attempts if "policy_loss" in s]
                summary["excluded"] = {k: v for s in attempts for k, v in s["excluded"].items()}
                summary["fork_tokens"] = sum(s["fork_tokens"] for s in attempts)
                summary["updates"] = len(steps)
                if not steps:
                    return adapter
                summary.update(
                    kl=fmean(s["kl"] for s in steps),
                    entropy=fmean(s["entropy"] for s in steps),
                    credited_steps=sum(s["credited_steps"] for s in steps),
                    nonzero_steps=sum(s["nonzero_steps"] for s in steps),
                    abs_credit=sum(s["abs_credit"] for s in steps),
                    grad_norm=fmean(s["grad_norm"] for s in steps),
                    policy_loss=fmean(s["policy_loss"] for s in steps),
                    action_tokens=sum(s["action_tokens"] for s in steps),
                )
            else:
                summary.update(
                    updates=metrics["updates"],
                    action_tokens=metrics["action_tokens"],
                    loss=fmean(metrics["losses"]),
                    grad_norm=fmean(metrics["grad_norms"]),
                )
            path = folder / "lora_adapter"
            check_adapter(path)
            return str(path)
        traces = read_traces(folder / "traces.jsonl")
        repeats = {"scout": K, "teacher": self.cfg["teacher_samples"], "eval": 1, "monitor": 1}[mode]
        if [t.task for t in traces] != [task for task in rows for _ in range(repeats)]:
            raise ValueError("Unexpected rollout count or group ordering")
        return traces

    def run(self, history):
        reason = self.train_round(history)
        # Evaluation is report-only, even after early rejection or an empty pool.
        selected = self.report["adapter"] if self.report["accepted"] else self.parent["adapter"]
        self.report["selection_split"] = "dev"
        self.report["evaluation"] = evaluate(
            self.job("held-out", "eval", selected, self.benchmark), self.stage
        )
        return reason

    def train_round(self, history):
        cfg, parent = self.cfg, self.parent["adapter"]
        imported = None
        if cfg.get("data"):
            from ..synthesis.export import digest, release_tasks, training_pool

            release = Path(cfg["data"])
            if digest(release / "manifest.json") != cfg["manifest"]:
                raise ValueError("Upstream release changed")
            development = release_tasks(release, "dev", range(1, self.stage + 1))
            benchmark = release_tasks(release, "eval", range(1, self.stage + 1))
            self.benchmark, self.selection_dev = [], []
            for v in range(1, self.stage + 1):
                subset = [item for item in benchmark if item.version == v]
                self.benchmark.extend(subset[: cfg["eval_tasks"]])
                self.dev = [item for item in development if item.version == v][: cfg["dev_tasks"]]
                self.selection_dev.extend(self.dev)
            tasks, imported = training_pool(release, self.stage)
            tasks.sort(key=lambda t: seed_for(self.seed, t.key))
            tasks = tasks[: cfg["tasks"]]
            self.report["data"] = cfg["manifest"]
        else:
            tasks = train_tasks(cfg, self.report["round"], self.stage)
        # Only the last accepted policy may determine the routing evidence.
        scouts = self.job("scout", "scout", parent, tasks)
        groups = defaultdict(list)
        for trace in scouts:
            groups[trace.task.key].append(trace)
        valid, invalid = [], []
        for key, group in groups.items():
            try:
                for t in group:
                    t.replay()
            except ValueError:
                invalid.append(key)
            else:
                valid.extend(group)
        self.report["invalid_replays"] = invalid
        if not valid:
            return "no reliable evidence"
        regressions = [t for t in valid if misjudged(self.rule, verify(t.replay()))][:K]
        save(self.directory / "regression.json", [asdict(t) for t in regressions + valid[:K]])
        # A supervised-only control cannot validate a new training reward by policy gradients.
        mode = "static" if cfg["method"] == "sft" else cfg["evolution"]
        self.rule, audit = evolve(self.rule, self.stage, valid, history, mode)
        self.report["audit"] = audit
        if self.rule is None:
            return "reward validation rejected"
        self.report["candidate_reward"] = asdict(self.rule)
        sft_budget = 0 if cfg["method"] == "grpo" else cfg["sft_tasks"]
        rl_budget = 0 if cfg["method"] == "sft" else cfg["rl_tasks"]
        if cfg["strict_budget"] and cfg["method"] != "full":
            total = cfg["sft_tasks"] + cfg["rl_tasks"]
            sft_budget, rl_budget = (total, 0) if cfg["method"] == "sft" else (0, total)
        # Separate training-only demonstrations consume SFT slots. They are not
        # optimizer updates until the parent survey has been routed and audited.
        cold = warmup_tasks(cfg, self.report["round"], self.stage)
        teachers = {}
        if self.teacher:
            teachers, stats = verified_teachers(cold + tasks, self.teacher)
            self.report["teacher"] = stats
            stats["cold_start"] = [t.key for t in cold if t.key in teachers]
            stats["routed"] = []
        if imported is None:
            demos = [teachers.get(t.key) or expert(t) for t in cold]
        else:
            sampled = {t.key for t in tasks}
            demos = [imported[k] for k in sorted(imported) if k not in sampled][: len(cold)]
        self.report["warmup"] = len(demos)
        sft_budget -= len(demos)
        evidence, targets = {}, {}
        by_key = {t.key: t for t in tasks}
        for key, group in groups.items():
            if key in invalid:
                continue
            task = by_key[key]
            # Reject bad teacher attempts, even if the training reward scored them highly.
            candidates = [imported[key]] if imported is not None and key in imported else []
            if imported is None:
                candidates = ([teachers[key]] if key in teachers else []) + [expert(task)]
            targets[key] = verified_target(task, candidates)
            evidence[key] = Evidence(
                [self.rule.score(verify(t.replay())) for t in group],
                [t.entropy for t in group],
                targets[key] is not None,
            )
        selection = route(evidence, cfg["routing"], self.seed, sft_budget, rl_budget)
        if cfg["credit"] == "decision" and cfg["routing"] != "random":
            # Keep the reward pools and their entropy order, promote contrasts
            # that can train a binary outcome objective within the RL pool.
            eligible = selection["pools"]["rl"]
            mixed = [k for k in eligible if min(evidence[k].scores) < PASS <= max(evidence[k].scores)]
            selection["mixed"] = mixed
            first = set(mixed)
            selection["rl"] = (mixed + [k for k in eligible if k not in first])[:rl_budget]
        selection["pools"]["quarantine"].extend(invalid)
        selection["scores"] = {k: evidence[k].scores for k in selection["uncertainty"]}
        save(self.directory / "routing.json", selection)
        self.report["pools"] = {k: len(v) for k, v in selection["pools"].items()}
        self.report["threshold"] = selection["threshold"]
        entropy = [h for t in valid for h in t.entropy]
        self.report["policy_entropy"] = fmean(entropy) if entropy else None
        sft = [targets[k] for k in selection["sft"]]
        rl = [by_key[k] for k in selection["rl"]]
        self.report["selected"] = {"sft": len(sft), "rl": len(rl)}
        if not sft and not rl and not demos:
            return "no eligible supervision"
        if cfg["strict_budget"] and (len(sft), len(rl)) != (sft_budget, rl_budget):
            return "underfilled matched budget"
        if self.teacher:
            stats["routed"] = [k for k in selection["sft"] if targets[k] is teachers.get(k)]

        # Finish SFT once. Every RL job samples K fresh trajectories from the
        # immediately preceding adapter. A successful SFT is not a reward trial.
        split_trial = "delta" in audit or cfg["strict_budget"] or cfg["cf"].get("match_budget")
        n = cfg["trial_tasks"] if split_trial else 0
        if "delta" in audit and not rl:
            return "no eligible reward trial"
        policy = parent
        if demos or sft:
            policy = self.job("trial-sft" if n else "main-sft", "sft", parent, demos + sft)
        trial = self.job("trial-rl", "rl", policy, rl[:n]) if rl[:n] else policy
        gate = cfg["gate"]
        if "delta" in audit:
            if trial == policy or not self.report["jobs"]["trial-rl"]["updates"]:
                return "no reliable trial update"
            baseline = evaluate(self.job("dev-pretrial", "eval", policy, self.dev), self.stage)
            test = evaluate(self.job("dev-trial", "eval", trial, self.dev), self.stage, self.rule)
            self.report["trial"] = {"before": baseline, "after": test}
            if (
                test["new_reward"] < baseline["new_reward"] - gate["max_trial_drop"]
                or test["misjudgment_rate"] > gate["max_reward_error"]
            ):
                return "trial rejected"
        adapter = self.job("main-rl", "rl", trial, rl[n:]) if rl[n:] else trial
        if adapter == parent:
            return "no reliable on-policy signal"
        if cfg["strict_budget"] and any(job.get("excluded") for job in self.report["jobs"].values()):
            return "on-policy groups excluded from matched budget"
        selection_set = self.selection_dev
        before = evaluate(self.job("parent", "eval", parent, selection_set), self.stage)
        cases = self.job("candidate", "eval", adapter, selection_set)
        after = evaluate(cases, self.stage)
        self.report.update(before=before, after=after, adapter=adapter)
        if "delta" in audit:
            dev = evaluate([t for t in cases if t.task.version == self.stage], self.stage, self.rule)
            self.report["final_dev"] = dev
            errors = {
                str(v): fmean(misjudged(self.rule, verify(t.replay())) for t in cases if t.task.version == v)
                for v in range(1, self.stage + 1)
            }
            self.report["reward_error_by_stage"] = errors
            if max(errors.values()) > gate["max_reward_error"]:
                return "reward drift after adaptation"
        monitors = [by_key[k] for k in selection["pools"]["monitor"]]
        if monitors:
            observed = self.job("monitor", "monitor", adapter, monitors)
            self.report["monitor_regressions"] = [
                t.task.key for t in observed if self.rule.score(verify(t.replay())) < selection["threshold"]
            ]
        self.report.update(admission(before, after, self.stage, gate))
        return "accepted" if self.report["accepted"] else "cumulative evaluation rejected"


def run(cfg, root: Path):
    validate(cfg)
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another training driver owns {root}") from exc
        run_locked(cfg, root)


def validate_resume(state, root, schedule):
    """Reconstruct the approved pair from decisions and check the actual export."""
    pair = {"adapter": None, "reward": asdict(Reward())}
    if len(state["ledger"]) > len(schedule):
        raise ValueError("Unexpected extra round")
    for n, item in enumerate(state["ledger"]):
        folder = Path(item).resolve()
        if folder.parent != root or not folder.name.startswith(f"{n:03d}-V{schedule[n]}-"):
            raise ValueError("Unexpected round directory")
        report = json.loads((folder / "decision.json").read_text())
        if report["regression_sha256"] != regression_digest(folder):
            raise ValueError("Historical regression evidence changed")
        if (report["round"], report["stage"]) != (n, schedule[n]) or encode(report["parent"]) != encode(pair):
            raise ValueError("Inconsistent round history")
        if report["accepted"]:
            pair = {"adapter": report["adapter"], "reward": report["candidate_reward"]}
    if encode(pair) != encode(state["accepted"]):
        raise ValueError("Accepted policy or reward changed")
    if pair["adapter"]:
        job = Path(pair["adapter"]).parent
        expected = json.loads((job / "completed.json").read_text())["artifacts"]
        if "lora_adapter/adapter_model.safetensors" not in expected or expected != artifacts(job):
            raise ValueError("Accepted checkpoint changed")


def run_locked(cfg, root):
    state_path = root / "state.json"
    # Freeze evaluation tasks, reference code and experiment settings across restarts.
    source = Path(__file__).parent
    files = [
        *sorted(source.glob("*.py")),
        source.parent / "policy.py",
        source.parent / "catalog.py",
    ]
    if cfg.get("data"):
        files.extend(sorted((source.parent / "synthesis").glob("*.py")))
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state["config"] != cfg or state["source"] != digest:
            raise ValueError("Configuration or source changed. Use a new output directory.")
    else:
        state = {
            "config": cfg,
            "source": digest,
            "models": {"model": resolve_model(cfg["model"])},
            "ledger": [],
            "accepted": {
                "adapter": None,
                "reward": asdict(Reward(scope=4 if cfg["evolution"] == "static" else 1)),
            },
        }
        if not cfg.get("data") and cfg["teacher"] and cfg["method"] != "grpo" and cfg["sft_tasks"]:
            state["models"]["teacher"] = resolve_model(cfg["teacher"])
        save(state_path, state)
    schedule = [v for v in cfg["stages"] for _ in range(cfg["rounds_per_stage"])]
    validate_resume(state, root, schedule)
    teacher = None
    if "teacher" in state["models"] and len(state["ledger"]) < len(schedule):
        folder = root / "teacher"
        resolved = {**cfg, **state["models"]}
        if not (folder / "teacher.json").exists():
            folder.mkdir(exist_ok=True)
            save(folder / "job.json", {"mode": "distill", "config": resolved})
            subprocess.run([sys.executable, "-m", "stockpilot.rl", "--job", str(folder)], check=True)
        teacher, manifest = prepare(resolved, folder)
        saved = state.setdefault("teacher", manifest)
        if any(saved[k] != manifest[k] for k in ("signature", "sha256")):
            raise ValueError("Teacher evidence changed")
    history = []
    for number, stage in enumerate(schedule):
        if number < len(state["ledger"]):
            directory = Path(state["ledger"][number])
        else:
            prefix = f"{number:03d}-V{stage}-"
            if "pending" not in state:
                state["pending"] = tempfile.mkdtemp(prefix=prefix, dir=root)
                save(state_path, state)
            directory = Path(state["pending"])
            if (
                not directory.is_dir()
                or directory.resolve().parent != root
                or not directory.name.startswith(prefix)
            ):
                raise ValueError("Invalid pending round")
            current = Round({**cfg, **state["models"]}, directory, number, stage, state["accepted"], teacher)
            reason = current.run(history)
            report = current.report
            report["reason"] = reason
            jobs = report["jobs"].values()
            report["cost"] = {
                "generated_tokens": sum(j["generated_tokens"] + j.get("fork_tokens", 0) for j in jobs)
                + report.get("teacher", {}).get("tokens", 0),
                "action_tokens_trained": sum(j.get("action_tokens", 0) for j in jobs),
                "updates": sum(j.get("updates", 0) for j in jobs),
                "allocated_gpu_seconds": sum(j["allocated_gpu_seconds"] for j in jobs),
            }
            commit(state, directory, report)
            print(f"V{stage} round {number}: {reason} ({directory})", flush=True)
        # Regressions include sampled past training rollouts as well as known-good / bad controls.
        history.extend(probes(scenario_task(cfg, "train", stage, seed_for(cfg["seed"], number), 0)))
        regression = directory / "regression.json"
        if regression.exists():
            history.extend(Trace.load(row) for row in json.loads(regression.read_text()))
        for name, metrics in json.loads((directory / "decision.json").read_text())["jobs"].items():
            anomalies = {k for k, reason in metrics.get("excluded", {}).items() if reason == "reward_error"}
            if anomalies:
                job = directory / name
                expected = json.loads((job / "completed.json").read_text())["artifacts"]
                if expected != artifacts(job):
                    raise ValueError("Historical on-policy evidence changed")
                history.extend(t for t in read_traces(job / "traces.jsonl") if t.task.key in anomalies)
