"""Independent replay plus a paired, stage-stratified family bootstrap."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np

from ..rl.environment import Trace, encode
from ..synthesis.export import digest, lines, write
from ..synthesis.quality import check
from .codec import decode


def paired(outcomes, controls, stages, criterion):
    matrix = np.asarray(outcomes, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != len(stages) or not np.isin(matrix, [0, 1]).all():
        raise ValueError("One binary outcome per model and task")
    strata = [np.flatnonzero(np.asarray(stages) == v) for v in range(1, 5)]
    if sum(len(s) for s in strata) != len(stages) or not strata[0].size or len({len(s) for s in strata}) != 1:
        raise ValueError("Require four equal stage strata")
    rng = np.random.default_rng(20261219)
    # Keep every model and seed paired within each sampled family.
    draws = np.hstack([rng.choice(s, (criterion["paired_stage_bootstrap"], s.size)) for s in strata])
    rates = matrix.mean(axis=1)
    mean_task = matrix.mean(axis=0)
    comparisons = {}
    for label, data in controls.items():
        ref = np.asarray(data, dtype=float)
        if ref.shape != mean_task.shape or not np.isin(ref, [0, 1]).all():
            raise ValueError("Invalid paired baseline")
        delta = mean_task - ref
        samples = delta[draws].mean(axis=1)
        q = criterion["lower_quantile"]
        ci = np.quantile(samples, [q, 1 - q])
        comparisons[label] = {
            "gain": float(delta.mean()),
            "interval": ci.tolist(),
            "seed_gains": (rates - ref.mean()).tolist(),
            "stage_gain": [float(delta[ix].mean()) for ix in strata],
            "clears_gate": bool(
                ci[0] > 0 and (rates > ref.mean()).all() and delta.mean() >= criterion["min_mean_difference"]
            ),
        }
    return {
        "mean": fmean(rates),
        "seed_sd": pstdev(rates),
        "by_seed": rates.tolist(),
        "stage_means": [float(mean_task[s].mean()) for s in strata],
        "comparisons": comparisons,
        "stable": bool(comparisons) and all(x["clears_gate"] for x in comparisons.values()),
    }


def audit(rows, path, budget):
    checked = []
    for row, item in zip(rows, lines(path), strict=True):
        t = Trace.load(item["trace"])
        if (
            item["id"] != row["id"]
            or row["family"] != item["family"]
            or t.task.version != item["stage"]
            or [decode(a["text"]) for a in item["generated"]] != t.actions
            or not all(0 < a["tokens"] <= budget for a in item["generated"])
        ):
            raise ValueError("Generation or task drift")
        result = check(row, t)
        for key in ("success", "hard_pass", "reasons", "rules"):
            if result[key] != item[key]:
                raise ValueError(f"Replay mismatch {row['id']} {key}")
        checked.append(item)
    return checked


def summarize(data):
    return {
        "passed": sum(x["success"] for x in data),
        "hard_pass": sum(x["hard_pass"] for x in data),
        "passed_by_stage": [sum(x["success"] for x in data if x["stage"] == v) for v in range(1, 5)],
        "avg_calls": fmean(len(x["trace"]["actions"]) for x in data),
        "avg_generated_tokens": fmean(sum(a["tokens"] for a in x["generated"]) for x in data),
        "computed_actions": sum(
            a["text"] != b for x in data for a, b in zip(x["generated"], x["trace"]["actions"], strict=True)
        ),
        "rejections": dict(Counter(k for x in data for k in x["reasons"])),
    }


def validate_run(design, run, protocol):
    """Reject incomplete controls and development runs before computing any claim."""
    plan = json.loads(protocol.read_text())
    expected = {f"{arm}{seed}" for seed in design["seeds"] for arm in ("native", "expr")}
    if (
        run["split"] != "eval"
        or run.get("protocol") != digest(protocol)
        or run["design"] != plan["study_digest"]
        or plan["seeds"] != design["seeds"]
        or plan["controls"] != design["baselines"]
        or set(run["arms"]) != expected.union(plan["controls"])
        or run["arms"]["base"] != "base"
        or run["arms"]["v7"] != plan["v7_sha256"]
        or len(set(run["arms"].values())) != len(run["arms"])
        or set(run["training"]) != expected
        or run["temperature"] != plan["temperature"]
        or any(m["updates"] != plan["training"]["updates"] for m in run["training"].values())
    ):
        raise ValueError("Incomplete or unregistered evaluation")
    return plan


def report(study, root, dest, protocol):
    design = json.loads((study / "design.json").read_text())
    run = json.loads((root / "run.json").read_text())
    plan = validate_run(design, run, protocol)
    path = study / (run["split"] + ".jsonl")
    if (
        digest(path) != run["tasks"]
        or digest(path) != design["files"][path.name]
        or run["design"] != digest(study / "design.json")
        or run["budget"] != design["budget"]
    ):
        raise ValueError("Inconsistent study or split")
    rows = list(lines(path))
    if len(rows) != design[run["split"]] or len({r["family"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicated task family")
    if any(r["task"]["split"] != run["split"] for r in rows):
        raise ValueError("Unexpected split")
    stages = [r["task"]["version"] for r in rows]
    if [stages.count(v) for v in range(1, 5)] != plan["stage_sizes"]:
        raise ValueError("Wrong balance of stages")
    arms = {}
    for key, weights in run["arms"].items():
        output = root / (key + ".jsonl")
        evidence = json.loads((root / (key + ".digest.json")).read_text())
        if evidence != {"adapter": weights, "predictions": digest(output)}:
            raise ValueError(f"Forecast mismatch for {key}")
        arms[key] = audit(rows, output, design["budget"])
    policies = ["expr" + str(s) for s in design["seeds"]]
    # Report the snapshot ID without exposing a local cache path.
    run["model"] = Path(run["model"]).name
    summary = {"run": run, "tasks": len(rows), "metrics": {k: summarize(data) for k, data in arms.items()}}
    summary["rollout_sha256"] = {k: digest(root / (k + ".jsonl")) for k in arms}
    for key in ("success", "hard_pass"):
        controls = {k: [r[key] for r in arms[k]] for k in design["baselines"]}
        summary[key] = paired(
            [[r[key] for r in arms[k]] for k in policies], controls, stages, design["criterion"]
        )
        native = [f"native{s}" for s in design["seeds"]]
        summary["native_" + key] = paired(
            [[r[key] for r in arms[k]] for k in native], controls, stages, design["criterion"]
        )
        summary["matched_" + key + "_rate_differences"] = [
            fmean(x[key] for x in arms[a]) - fmean(x[key] for x in arms[b])
            for a, b in zip(policies, native, strict=True)
        ]
    dest.mkdir(parents=True, exist_ok=True)
    write(
        dest / "families.jsonl",
        (
            {
                "family": r["family"],
                "stage": stages[i],
                "passed": {k: arm[i]["success"] for k, arm in arms.items()},
                "clean": {k: arm[i]["hard_pass"] for k, arm in arms.items()},
            }
            for i, r in enumerate(rows)
        ),
    )
    (dest / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(encode(summary["success"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--protocol", type=Path, default=Path("results/validation/protocol.json"))
    a = p.parse_args()
    report(a.study, a.run, a.output, a.protocol)
