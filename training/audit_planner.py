"""Check the paired planner jobs against a frozen protocol before reporting gains."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from stockpilot.rl.continual import artifacts, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Trace, parse, scenario_task
from stockpilot.rl.rewards import verify
from stockpilot.rl.sft import training_tokens
from stockpilot.synthesis.export import digest, lines, write
from stockpilot.synthesis.planner import release_examples


def read(path):
    return json.loads(path.read_text())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit_train(root, design):
    from transformers import AutoTokenizer

    parent = Path(design["parent"]).resolve()
    model = Path(read(parent / "adapter_config.json")["base_model_name_or_path"]).resolve()
    require(model.name == design["base"], "Unexpected base model")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    parent_sha = digest(parent / "adapter_model.safetensors")
    scout = root / "scout" / "parent.jsonl"
    rows = Counter()
    scout_info = read(scout.with_suffix(".json"))
    scout_protocol = read(scout.parent / "protocol.json")
    require(
        digest(scout.parent / "protocol.json") == scout_info["protocol"]
        and scout_protocol["model"] == str(model)
        and scout_protocol["temperature"] == 0
        and scout_protocol["plan_candidates"] == 1
        and scout_protocol["action_tokens"] == 96,
        "Changed scout protocol",
    )
    sources = {}
    for row in lines(scout):
        trace = Trace.load(row)
        task = trace.task
        require(
            task.split == "train" and task.seed == design["train_scout"] and task.key not in sources,
            "Unexpected scout",
        )
        rows[task.version] += int(not verify(trace.replay()).success)
        sources[task.key] = row
    require([row["task"] for row in sources.values()] == scout_protocol["tasks"], "Incomplete scouting")
    summary = {
        "scout_tasks": len(sources),
        "failed_by_stage": rows,
        "parent": parent_sha,
        "scout_tokens": scout_info["generated_tokens"],
        "scout_traces": digest(scout),
    }
    paths = {"parent": parent}
    distinct = set()
    for seed in design["seeds"]:
        release = root / "data" / str(seed)
        info = read(release / "manifest.json")
        require(info["seed"] == seed, "Changed release seed")
        require(
            info["scout"] == scout_info
            and info["scout"]["sha256"] == parent_sha
            and info["scout"]["traces"] == digest(scout),
            "Scout model or trace drift",
        )
        experts, contexts = release_examples(release, "basic", recovery=True)
        require(all(row["failure"] == sources.get(k) for k, row in contexts.items()), "Not a scout failure")
        distinct.update(contexts)
        require(len(experts) == design["samples"] and len(contexts) == design["corrections"], "Sample drift")
        require(
            sum(bool(r.get("after_reset")) for r in contexts.values()) == design.get("after_reset", 0),
            "Changed dynamic repair quota",
        )
        train_seed = seed_for(seed, "supervised-skills")
        experts.sort(key=lambda t: seed_for(train_seed, t.task.key))
        controls = None
        for arm in ["control", "recovery"]:
            name = f"{arm}{seed}"
            folder = root / name / "supervised"
            receipt = read(folder / "completed.json")
            require(receipt["artifacts"] == artifacts(folder), "Changed training artifact")
            job, metrics = read(folder / "job.json"), read(folder / "metrics.json")
            cfg = dict(job["config"])
            mask = contexts if arm == "recovery" else {}
            require(
                cfg.pop("recovery_contexts") == mask
                and cfg["sft_manifest"] == digest(release / "manifest.json"),
                "Changed recovery evidence",
            )
            require(
                job["mode"] == "sft"
                and Path(job["adapter"]) == parent
                and Path(cfg["model"]) == model
                and cfg["plan_first"]
                and cfg["prompt"] == "basic"
                and cfg["seed"] == train_seed
                and cfg["sft_lr"] == design["learning_rate"]
                and cfg["sft_batch"] == design["batch"]
                and job["seed"] == seed_for(seed_for(train_seed, 0), "supervised")
                and job["rows"] == [asdict(t) for t in experts],
                "Unexpected training configuration",
            )
            if controls is not None:
                require(controls == cfg, "Unmatched training configuration")
            controls = cfg
            budget = Counter()
            for t in experts:
                ids, labels = training_tokens(
                    tokenizer, t, mask.get(t.task.key), action_limit=cfg["action_tokens"]
                )
                budget["input_tokens"] += len(ids)
                budget["action_tokens"] += sum(x != -100 for x in labels)
                budget["plans"] += sum(parse(x)["tool"] == "plan" for x in t.actions)
            require(
                all(metrics[k] == budget[k] for k in ["input_tokens", "action_tokens"])
                and metrics["recoveries"] == len(mask)
                and metrics["updates"] * design["batch"] == len(experts),
                "Budget mismatch",
            )
            paths[name] = folder / "lora_adapter"
            summary[name] = dict(
                budget,
                updates=metrics["updates"],
                recoveries=metrics["recoveries"],
                recovery_stages=dict(Counter(row["failure"]["task"]["version"] for row in mask.values())),
                job=receipt["artifacts"]["job.json"],
                manifest=cfg["sft_manifest"],
                adapter=digest(paths[name] / "adapter_model.safetensors"),
            )
    summary["distinct_corrections"] = len(distinct)
    return summary, paths, model


def paired(matrix, versions, *, draws=10000):
    """Keep one task's results from all seeds together, resampling within each stage."""
    rng = np.random.default_rng(79123)
    scores = np.mean(matrix, axis=0)
    totals = np.zeros(draws)
    for stage in sorted(set(versions)):
        block = scores[versions == stage]
        totals += rng.choice(block, (draws, len(block))).sum(axis=1)
    return {
        "tasks": len(scores),
        "gain_pp": float(100 * scores.mean()),
        "by_seed_pp": (100 * matrix.mean(axis=1)).tolist(),
        "improved": (matrix > 0).sum(axis=1).tolist(),
        "regressed": (matrix < 0).sum(axis=1).tolist(),
        "ci95_pp": np.quantile(100 * totals / len(scores), [0.025, 0.975]).tolist(),
    }


def audit_test(root, design, paths, model):
    test = read(root / "protocol.json")
    tasks = [
        scenario_task({}, "eval", v, design["test_seed"], i)
        for v, n in enumerate(design["test_counts"], 1)
        for i in range(n)
    ]
    require(
        test["tasks"] == [asdict(t) for t in tasks]
        and test["model"] == str(model)
        and test["plan_candidates"] == 1
        and test["temperature"] == 0
        and test["action_tokens"] == 96,
        "Evaluation protocol drift",
    )
    versions = np.array([t.version for t in tasks])
    results, scores, clean = {}, {}, {}
    cases = [{"id": t.key, "stage": t.version, "outcomes": {}} for t in tasks]
    for name, adapter in paths.items():
        meta = read(root / f"{name}.json")
        path = root / f"{name}.jsonl"
        require(
            meta["sha256"] == digest(adapter / "adapter_model.safetensors")
            and meta["traces"] == digest(path)
            and meta["protocol"] == digest(root / "protocol.json"),
            "Wrong checkpoint or changed evaluation",
        )
        traces = [Trace.load(row) for row in lines(path)]
        require([t.task for t in traces] == tasks, "Unpaired evaluation tasks")
        judgments = [verify(t.replay()) for t in traces]
        ok = scores[name] = np.array([int(j.success) for j in judgments])
        clean[name] = np.array([int(j.success and not j.rejections) for j in judgments])
        for row, judgment in zip(cases, judgments, strict=True):
            row["outcomes"][name] = [int(judgment.success), judgment.rejections, judgment.calls]
        stages = {}
        for v in sorted(set(versions.tolist())):
            selected = [j for t, j in zip(traces, judgments, strict=True) if t.task.version == v]
            stages[v] = {
                "tasks": len(selected),
                "solved": sum(j.success for j in selected),
                "clean": sum(j.success and not j.rejections for j in selected),
                "rejections": sum(j.rejections for j in selected),
            }
        results[name] = {
            "stages": stages,
            "primary_success": float(ok[versions >= 3].mean()),
            "trace_sha": meta["traces"],
            "generated_tokens": meta["generated_tokens"],
        }
    c, r = (np.stack([scores[f"{arm}{s}"] for s in design["seeds"]]) for arm in ["control", "recovery"])
    cc, rc = (np.stack([clean[f"{arm}{s}"] for s in design["seeds"]]) for arm in ["control", "recovery"])
    write(root / "cases.jsonl", cases)
    primary = versions >= 3
    effect = paired((r - c)[:, primary], versions[primary])
    parent = paired((r - scores["parent"])[:, primary], versions[primary])
    by_stage = {
        v: paired((r - c)[:, versions == v], versions[versions == v]) for v in sorted(set(versions.tolist()))
    }
    passed = (
        min(effect["by_seed_pp"]) > 0
        and effect["gain_pp"] >= 5
        and effect["ci95_pp"][0] > 0
        and parent["gain_pp"] > 0
    )
    return {
        "policies": results,
        "primary": effect,
        "cases": digest(root / "cases.jsonl"),
        "rates": {
            key: float(value[:, primary].mean())
            for key, value in {"control": c, "recovery": r, "clean_control": cc, "clean_recovery": rc}.items()
        },
        "zero_rejections": paired((rc - cc)[:, primary], versions[primary]),
        "vs_parent": parent,
        "by_stage": by_stage,
        "passed": passed,
        "protocol": digest(root / "protocol.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replication", action="store_true")
    args = parser.parse_args()
    protocol = read(args.root / "protocol.json")
    training, weights, base = audit_train(args.root, protocol)
    report = {
        "design": protocol,
        "training": training,
        "test": audit_test(args.root / "test", protocol, weights, base),
    }
    if args.replication:
        more = read(args.root / "replication.json")
        require(more["test_seed"] != protocol["test_seed"], "Repeated evaluation seed")
        report["replication_design"] = more
        report["replication"] = audit_test(args.root / "replication", {**protocol, **more}, weights, base)
    save(args.output, report)
    print(report["test"]["primary"])
