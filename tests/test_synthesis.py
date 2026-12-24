"""Offline contracts use the real inventory engine, including negative and alternative executions."""

import json
import tomllib
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import pytest

from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Environment, Task, Trace, encode, execute, parse
from stockpilot.rl.rewards import expert
from stockpilot.synthesis.agents import (
    action_schema,
    history,
    relabel,
    repair_mode,
    snapshot_at,
    teacher_context,
    validate_pair,
    verified_retries,
)
from stockpilot.synthesis.config import Config
from stockpilot.synthesis.evolution import Curriculum, Feedback, from_trace, plan
from stockpilot.synthesis.experiment import schedule
from stockpilot.synthesis.export import (
    digest,
    load_hf_sft,
    publish,
    task_data,
    to_dpo,
    to_sft,
    training_pool,
    verl_row,
)
from stockpilot.synthesis.graph import closure, combinations, dependency_graph, signature, synthesize, variant
from stockpilot.synthesis.quality import Index, check, critical_steps
from stockpilot.synthesis.world import Controls, schemas


def task(version, **options):
    return Task("train", version, 763, 9, encode(Controls(**options).model_dump()))


def config(**options):
    raw = tomllib.loads((Path(__file__).parents[1] / "training/synthesis.toml").read_text())
    return Config.model_validate({**raw, "protocol": "extended", "families": 8, "heldout": 4, **options})


def test_dependencies_and_multiple_paths():
    t = task(3, checks=2, distractions=3, branches=3)
    graph = dependency_graph(schemas(Environment(t).contract))
    assert "source" in graph["query"]["transfer"]["parameters"]
    assert graph["quote"]["transfer"]["requires"] == ["quotes"]
    assert "audit" in closure(graph, "finish") and "catalog" not in closure(graph, "finish")
    row = synthesize(t)
    trace = expert(t)
    assert len(trace.replay().state.plan) == 3
    alternate = execute(t, [trace.actions[1], trace.actions[0], *trace.actions[2:]])
    assert check(row, alternate)["hard_pass"]
    skipped = execute(t, trace.actions[:-2] + trace.actions[-1:])
    assert "protocol" in check(row, skipped)["reasons"]
    forged = deepcopy(alternate)
    forged.observations[0]["revision"] = 100
    with pytest.raises(ValueError, match="drift"):
        check(row, forged)
    row["prompt"][1]["content"] += "另外修改实物库存。"
    with pytest.raises(ValueError, match="drift"):
        check(row, trace)


@pytest.mark.parametrize("change", ["correction", "policy", "delay", "stock"])
def test_interactions_share_goal_and_snapshots(change):
    base = task(4, change=change, checks=2)
    rows = [
        synthesize(t)
        for t in (
            base,
            variant(base, variant="progressive", missing=2),
            variant(base, variant="ambiguous", missing=1),
            variant(base, variant="recovery", timeouts=2),
        )
    ]
    assert all(r["family"] == rows[0]["family"] and r["goal"] == rows[0]["goal"] for r in rows)
    assert rows[1]["sku"] not in rows[1]["prompt"][1]["content"]
    assert all("transfer" not in r["prompt"][1]["content"] for r in rows)
    trace = Trace.load(rows[-1]["reference"])
    assert [x["error"] for x in trace.observations[:2]] == ["timeout", "timeout"]
    index = signature(trace).index("replan")
    env = Environment(trace.task)
    before = snapshot_at(trace, index)
    env.restore(before)
    assert env.step(encode({"tool": "policy"}))["error"] == "stale_revision"
    env.restore(before)
    assert env.step(trace.actions[index]) == trace.observations[index]
    assert before.stale and before.revision == 1 and not env.state.stale
    assert check(rows[-1], trace)["hard_pass"]


def test_legacy_critical_action_and_paired_replay_guards():
    t = Task("train", 1, 96, 0)
    row = synthesize(t)
    good = expert(t)
    rejected = parse(good.actions[-1])
    rejected["available"] += 1
    bad = execute(t, [good.actions[0], encode(rejected)])
    review = check(row, bad)
    assert not review["success"] and critical_steps(review)[0] == (1, "evidence")
    pair = {
        "prompt": history(bad, 1),
        "index": 1,
        "chosen": good.actions[-1],
        "rejected": bad.actions[-1],
        "failure": asdict(bad),
        "recovered": asdict(good),
        "remaining": Environment(t).contract.turns - 1,
        "seed": 17,
        "stability": 1,
        "replays": [
            {
                "seed": seed_for(17, 1, "suffix", i),
                "original": False,
                "alternative": True,
                "original_trace": asdict(execute(t, bad.actions)),
                "alternative_trace": asdict(execute(t, good.actions)),
            }
            for i in range(3)
        ],
    }
    validate_pair(row, pair)
    assert repair_mode(pair) == "terminal"
    hf, llama = to_dpo(pair)
    assert hf["prompt"] == history(good, 1)
    assert llama["conversations"][-1]["from"] == "human"
    pair["replays"][1]["original_trace"]["observations"][0] = {}
    with pytest.raises(ValueError, match="drift"):
        validate_pair(row, pair)
    pair["prompt"][1]["content"] = "another task"
    with pytest.raises(ValueError, match="context"):
        to_dpo(pair)


def test_counterfactual_requires_multiple_continuations():
    t = task(2)
    row = synthesize(t)
    good = expert(t)
    wrong = encode({**parse(good.actions[2]), "qty": 1})
    bad = execute(t, [*good.actions[:2], wrong, good.actions[-1]])
    assert not check(row, bad)["success"]
    pair = {
        "prompt": history(bad, 2),
        "index": 2,
        "chosen": good.actions[2],
        "rejected": wrong,
        "failure": asdict(bad),
        "recovered": asdict(good),
        "remaining": Environment(t).contract.turns - 2,
        "seed": 13,
        "stability": 1,
        "replays": [
            {
                "seed": seed_for(13, 2, "suffix", i),
                "original": False,
                "alternative": True,
                "original_trace": asdict(execute(t, bad.actions)),
                "alternative_trace": asdict(execute(t, good.actions)),
            }
            for i in range(2)
        ],
    }
    assert repair_mode(pair) == "paired_continuation"
    validate_pair(row, pair)
    pair["replays"].pop()
    with pytest.raises(ValueError, match="Invalid repair"):
        validate_pair(row, pair)


def test_timeout_adjudication_requires_identical_immediate_retry():
    t = task(2, variant="recovery", timeouts=2)
    trace = expert(t)
    assert check(synthesize(t), trace)["hard_pass"]
    assert verified_retries(trace, [0, 1, 2]) == [
        {"timeout": 0, "success": 2},
        {"timeout": 1, "success": 2},
    ]
    other = execute(t, [*trace.actions[:2], trace.actions[3], trace.actions[2], *trace.actions[4:]])
    assert check(synthesize(t), other)["hard_pass"]
    assert verified_retries(other, [0, 1]) == []


def test_teacher_uses_public_evidence_and_invalidates_it():
    from jsonschema import Draft202012Validator

    t = task(4, change="stock")
    trace = expert(t)
    validator = Draft202012Validator(action_schema(synthesize(t)["tools"]))
    assert all(validator.is_valid(parse(raw)) for raw in trace.actions)
    assert not validator.is_valid({"tool": "query", "sku": "S", "qty": None})
    assert "available=" not in teacher_context(history(trace, 0))[-1]["content"]
    prefix = history(trace, 1)
    note = teacher_context(prefix)[-1]["content"]
    assert prefix == history(trace, 1)
    assert f"尚需调拨 {Environment(t).destination.shortage}" in note
    stale = signature(trace).index("replan")
    assert "失效" in teacher_context(history(trace, stale))[-1]["content"]
    assert "尚需调拨" not in teacher_context(history(trace, stale + 1))[-1]["content"]
    assert "尚需调拨" in teacher_context(history(trace, stale + 2))[-1]["content"]
    assert (
        f"available={Environment(t).destination.available}"
        in teacher_context(history(trace, -1))[-1]["content"]
    )


def test_hugging_face_tool_calls_roundtrip(tmp_path):
    pytest.importorskip("datasets")
    path = tmp_path / "sft.jsonl"
    rows = [to_sft(synthesize(t), expert(t))[0] for t in [task(1), task(2, checks=1)]]
    path.write_text("".join(encode(row) + "\n" for row in rows))
    dataset = load_hf_sft(path, cache_dir=str(tmp_path / "hf"))
    assert list(dataset) == rows


def test_strict_relabel_and_no_offline_actions_in_grpo():
    t = task(2)
    trace = expert(t)
    incomplete = execute(t, [trace.actions[0], trace.actions[-1]])
    assert not check(synthesize(t), incomplete)["success"]
    row, recovered = relabel(incomplete)
    assert row["family"] == t.key.rsplit("-", 1)[0]
    assert recovered.actions == incomplete.actions and check(row, recovered)["hard_pass"]
    assert relabel(trace) is None
    hf, llama = to_sft(row, recovered)
    assert hf["messages"][2]["tool_calls"] and hf["messages"][3]["role"] == "tool"
    assert llama["conversations"][-1]["from"] == "function_call"
    record = verl_row(row, 0)
    assert json.loads(record["extra_info"]["scenario"]) == task_data(row)
    assert "reference" not in encode(record) and "observations" not in encode(record)
    assert "goal" not in encode(record["prompt"])


def test_feedback_control_and_fixed_heldout():
    cfg = config(families=12, bundle_variants=True)
    failure = Feedback(stage=4, trials=300, success=0, errors={"stale": 300}, gain=-0.1)
    mastered = Feedback(stage=1, trials=300, success=1, coverage=300)
    controller = Curriculum([failure, mastered])
    assert controller.weights[4] > controller.weights[1]
    guided, _ = plan(cfg, [failure, mastered])
    baseline, _ = plan(cfg, [])
    assert guided == plan(cfg, [failure, mastered])[0]
    assert guided[:8] == baseline[:8] and guided[8:] != baseline[8:]
    assert len({r["family"] for r in guided[8:]}) == 12
    assert not {r["sku"] for r in guided[:8]} & {r["sku"] for r in guided[8:]}
    with pytest.raises(ValueError, match="held-out"):
        from_trace(Trace.load(guided[0]["reference"]))


def test_v1_sampling_covers_both_inventory_outcomes():
    rows, _ = plan(config(heldout=8, stages=[1], adaptive=False), [])
    for split in ["dev", "eval", "train"]:
        gaps = {
            Environment(Task(**r["task"])).destination.shortage > 0
            for r in rows
            if r["task"]["split"] == split and r["task"]["version"] == 1
        }
        assert gaps == {True, False}


def test_index_and_matched_budget():
    assert combinations(["query", "finish"]) == ["query", "finish", "query>finish"]
    row = synthesize(task(2))
    vector = [s["on_hand"] for s in row["initial"]["stocks"].values()]
    index = Index(0.9, 0.99, 2, 7)
    assert index.add(row, vector)["cluster"] == 0
    assert index.add(row, vector)["reason"] == "minhash"
    sibling = synthesize(variant(task(2), variant="progressive", missing=1))
    assert index.add(sibling, vector)["cluster"] == 0
    costs = [17, 23, 41]
    indices = schedule(costs, 500, 5)
    assert sum(costs[i] for i in indices) == 500
    assert schedule(costs, 500, 5) == indices
    with pytest.raises(ValueError, match="Cannot match"):
        schedule([8, 16], 23, 5)


def test_release_roundtrip_and_digest_guard(tmp_path):
    t = task(4, checks=1, change="correction")
    row = synthesize(t)
    trace = expert(t)
    candidate = {"trace": asdict(trace), "origin": "solver", "seed": t.seed, "review": check(row, trace)}
    stock = [s["on_hand"] for s in row["initial"]["stocks"].values()]
    job = {"row": row, "candidates": [candidate], "policies": [], "repairs": [], "embedding": stock}
    other = synthesize(task(1))
    failed = execute(task(1), [expert(task(1)).actions[-1]])
    failure = {"trace": asdict(failed), "origin": "policy", "seed": t.seed, "review": check(other, failed)}
    inventory = [s["on_hand"] for s in other["initial"]["stocks"].values()]
    rejected = {**job, "row": other, "embedding": inventory, "candidates": [failure]}
    metrics = publish(config(), tmp_path, [job, rejected])
    assert metrics["counts"]["retained"] == 1
    assert metrics["coverage"]["finish"] == 1
    assert metrics["reference_coverage"]["finish"] == 2
    files = {path.name: digest(path) for path in tmp_path.iterdir()}
    (tmp_path / "manifest.json").write_text(encode({"files": files}))
    tasks, demos = training_pool(tmp_path, 4)
    assert tasks == [t] and demos == {t.key: trace}
    (tmp_path / "experts.jsonl").write_text("")
    with pytest.raises(ValueError, match="digest"):
        training_pool(tmp_path, 4)
