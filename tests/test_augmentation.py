"""Checks at the boundary between trajectory synthesis and the StockPilot learner."""

import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from stockpilot.rl.environment import Environment, Trace, execute, parse, scenario_task
from stockpilot.rl.rewards import expert, verify
from stockpilot.rl.sft import training_tokens
from stockpilot.synthesis.augment import (
    build,
    failure_pool,
    load_terminal,
    match,
    plan_issue,
    read_bank,
    residual_feedback,
    stratum,
)
from stockpilot.synthesis.evolution import Curriculum, from_trace, planner_priority
from stockpilot.synthesis.export import lines
from stockpilot.synthesis.graph import synthesize
from stockpilot.synthesis.planner import release_examples


def bad_number(stage, seed, index):
    t = scenario_task({}, "train", stage, seed, index)
    trace = expert(t)
    i = 1 if stage == 1 else 2
    action = parse(trace.actions[i])
    action["shortage"] += 1
    if stage > 1:
        action["allocations"][next(iter(action["allocations"]))] += 1
    raw = json.dumps(action, separators=(",", ":"))
    n = 1 if stage == 1 else Environment(t).contract.turns - i
    failed = execute(t, trace.actions[:i] + [raw] * n)
    assert not verify(failed.replay()).success
    return failed


def test_native_graph_respects_observation_and_proposal_order():
    for v in range(1, 5):
        for i in range(6):
            task = scenario_task({}, "train", v, 5648, i)
            ref = synthesize(task, Counter({"query": 100, "plan>transfer": 100}))
            assert Trace.load(ref["reference"]) == expert(task)


def test_arithmetic_priority_uses_train_failures_and_deduplicates_retries():
    failed = bad_number(1, 617, 1)
    row = from_trace(failed)
    data = Curriculum([row])
    assert data.errors[1]["inventory_calculation_mismatch"] == 1
    same = synthesize(failed.task)
    assert planner_priority(same, data.errors[1], data.arithmetic[1])[1] == "inventory_calculation_mismatch"
    assert planner_priority(same, data.errors[1], Counter()) == (0, "")
    assert not Curriculum([row.model_copy(update={"split": "dev"})]).arithmetic
    with pytest.raises(ValueError, match="non-training"):
        failure_pool([replace(failed, task=replace(failed.task, split="eval"))])
    with pytest.raises(ValueError, match="Duplicate"):
        failure_pool([failed, failed])


def test_local_plan_replay_does_not_consume_a_turn():
    failed = bad_number(3, 904, 4)
    env = Environment(failed.task)
    for a in failed.actions[:2]:
        env.step(a)
    state = env.snapshot()
    assert plan_issue(env, failed.actions[2]) == "inventory_calculation_mismatch"
    assert plan_issue(env, expert(failed.task).actions[2]) == ""
    assert env.state == state
    failed.observations[2] = {"plan_accepted": True}
    with pytest.raises(ValueError, match="Observation drift"):
        failure_pool([failed])


def test_match_preserves_slot_budgets_and_rejected_action_is_never_a_target():
    model = Path(".runtime/Qwen3-4B")
    if not (model / "tokenizer.json").exists():
        pytest.skip("Requires native tokenizer")
    tokenizer = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(
        model, local_files_only=True
    )
    native = [expert(scenario_task({}, "train", v, 711, i)) for i in range(12) for v in range(1, 5)]
    feedback = [bad_number(v, 654, i) for i in range(12) for v in (2, 3)]
    mixed, contexts, origins, _ = match(native, feedback, tokenizer, 301, 0.5)
    assert contexts and origins.count("native") >= len(native) // 2
    assert mixed == match(native, feedback, tokenizer, 301, 0.5)[0]
    assert len({t.task for t in mixed}) == len(mixed)
    for before, after in zip(native, mixed, strict=True):
        assert stratum(before, tokenizer) == stratum(after, tokenizer)
        assert after == expert(after.task)
        if after.task.key in contexts:
            _, clean = training_tokens(tokenizer, after)
            ids, corrected = training_tokens(tokenizer, after, contexts[after.task.key])
            assert len(ids) > len(clean)
            assert [x for x in clean if x != -100] == [x for x in corrected if x != -100]
    with pytest.raises(ValueError, match="No verified failures"):
        match(native, [expert(t.task) for t in feedback], tokenizer, 301)


def test_deployed_head_screening_and_real_training_release(tmp_path):
    bank = Path(".runtime/post-sft/bank")
    parent = Path(".runtime/initial-rl-attribution/lora_adapter")
    policy = Path(".runtime/focus/p0/16843/rl.pt")
    if not all(p.exists() for p in [bank, parent, policy]):
        pytest.skip("Requires the installed StockPilot checkpoints and training bank")
    _, rows = read_bank(bank, parent)
    head = load_terminal(policy, parent)
    keep, skipped, residual = residual_feedback(rows, head)
    assert skipped and residual
    assert not set(skipped) & {t.task.key for t in keep}
    assert set(residual) <= {t.task.key for t in rows}
    assert "inventory_calculation_mismatch" in residual.values()
    output = tmp_path / "release"
    report = build(bank, parent, output, 1801, 32, 0.75, terminal_policy=policy)
    assert report["arms"]["targeted"]["action_tokens"] == report["arms"]["native"]["action_tokens"]
    selected, contexts = release_examples(output / "targeted", "basic", recovery=True)
    assert len(selected) == 128 and contexts
    assert not {t.task.key for t in selected} & set(skipped)
    source = list(lines(output / "targeted" / "sources.jsonl"))
    assert [t.task.key for t in selected] == [r["id"] for r in source]
    assert all(verify(t.replay()).success for t in selected)
