"""The producer and the consuming planner must agree on decisions, evidence and loss."""

import json
import tomllib
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from stockpilot.rl.continual import save
from stockpilot.rl.dialogue import decision_prefix, supervised
from stockpilot.rl.environment import Environment, Task, Trace, execute, parse, scenario_task
from stockpilot.rl.rewards import expert, verify
from stockpilot.rl.sft import training_tokens
from stockpilot.rl.teacher import train_tasks
from stockpilot.synthesis.agents import action_schema, history, teacher_context
from stockpilot.synthesis.config import Config
from stockpilot.synthesis.evolution import Feedback, plan
from stockpilot.synthesis.export import digest, lines, publish, release_tasks, to_sft, training_pool
from stockpilot.synthesis.graph import dependency_graph, signature, synthesize
from stockpilot.synthesis.planner import PROTOCOL, bind_release, recover, release_examples
from stockpilot.synthesis.quality import check
from stockpilot.synthesis.world import schemas


def config():
    raw = tomllib.loads(Path("training/synthesis.toml").read_text())
    return Config.model_validate({**raw, "families": 12, "heldout": 4})


@pytest.mark.parametrize("stage", [1, 2, 3, 4])
def test_producer_uses_actual_planning_contract(stage):
    from jsonschema import Draft202012Validator

    task = scenario_task({}, "train", stage, 3447, 0)
    row = synthesize(task, guided=False)
    trace = Trace.load(row["reference"])
    assert trace == expert(task)
    assert check(row, Trace.load(synthesize(task)["reference"]))["hard_pass"]
    assert all(next(iter(parse(a))) == "tool" for a in trace.actions)
    schema = Draft202012Validator(action_schema(row["tools"]))
    assert all(schema.is_valid(parse(a)) for a in trace.actions)
    hf, llama = to_sft(row, trace)
    assert hf["messages"][:2] == Environment(task).messages()
    assert [m["content"] for m in hf["messages"] if m["role"] == "assistant"] == trace.actions
    assert [m["value"] for m in llama["conversations"] if m["from"] == "gpt"] == trace.actions
    if stage == 1:
        assert signature(trace) == ["query", "finish"]
        return
    graph = dependency_graph(schemas(Environment(task).contract))
    assert graph["plan"]["transfer"]["requires"] == ["proposal"]
    assert {"query", "policy"} <= set(graph.predecessors("plan"))
    invalid = {**parse(trace.actions[2]), "allocations": {"BJ": 0}}
    assert not schema.is_valid(invalid)
    assert "先提交 plan" in teacher_context(history(trace, 2))[-1]["content"]
    assert signature(trace).count("plan") == 1 + int(stage == 4)
    if stage == 4:
        i = signature(trace).index("replan")
        assert signature(trace)[i + 1 : i + 4] == ["query", "policy", "plan"]
        assert "失效" in teacher_context(history(trace, i))[-1]["content"]
    else:
        assert "已通过的计划" in teacher_context(history(trace, 3))[-1]["content"]


def rejection(stage):
    task = scenario_task({}, "train", stage, 685, 3)
    trace = expert(task)
    action = parse(trace.actions[2])
    action["available"] += 1
    raw = json.dumps(action, ensure_ascii=False, separators=(",", ":"))
    return trace, execute(task, [*trace.actions[:2]] + [raw] * (Environment(task).contract.turns - 2))


def test_masked_rejection_cannot_change_a_target_or_cross_an_event():
    clean, failure = rejection(3)
    fixed, i = recover(clean, failure)
    assert verify(fixed.replay()).success and i == 2
    assert fixed.observations[i] == failure.observations[i]
    assert recover(*rejection(4)) is None
    with pytest.raises(ValueError):
        recover(clean, replace(failure, task=replace(failure.task, split="eval")))
    failure.observations[i] = {"plan_accepted": True}
    with pytest.raises(ValueError, match="Observation drift"):
        recover(clean, failure)


def post_reset_rejection():
    clean, _ = rejection(4)
    index = signature(clean).index("replan")
    proposal = index + 3
    assert signature(clean)[index:proposal] == ["replan", "query", "policy"]
    actions = list(clean.actions[:proposal])
    # The pre-event rejection is superseded by the same reset.
    initial = parse(actions[2])
    initial["available"] += 1
    actions[2] = json.dumps(initial)
    wrong = parse(clean.actions[proposal])
    wrong["shortage"] += 1
    end = Environment(clean.task).contract.turns
    failed = execute(clean.task, actions + [json.dumps(wrong)] * (end - proposal))
    return clean, failed


def test_recovery_after_identical_reset_keeps_the_current_revision_and_turn_budget():
    clean, failed = post_reset_rejection()
    index = signature(clean).index("replan")
    proposal = index + 3
    assert recover(clean, failed) is None
    recovered, i = recover(clean, failed, after_reset=True)
    assert i == proposal and verify(recovered.replay()).success
    assert recovered.observations[i] == failed.observations[i]
    late = execute(clean.task, failed.actions[:index] + [failed.actions[0]] + failed.actions[index:-1])
    assert recover(clean, late, after_reset=True) is None


@pytest.mark.parametrize("reset", [False, True])
def test_actual_qwen_loss_boundaries(reset):
    model = Path(".runtime/Qwen3-4B")
    if not (model / "tokenizer.json").exists():
        pytest.skip("Requires the deployed Qwen3 tokenizer")
    tokenizer = pytest.importorskip("transformers").AutoTokenizer.from_pretrained(
        model, local_files_only=True
    )
    clean, failure = post_reset_rejection() if reset else rejection(3)
    with pytest.raises(ValueError, match="inference budget"):
        training_tokens(tokenizer, clean, action_limit=1)
    fixed, i = recover(clean, failure, after_reset=reset)
    ids, labels = training_tokens(
        tokenizer, clean, {"index": i, "failure": asdict(failure), "after_reset": reset}
    )
    before = decision_prefix(tokenizer, fixed, i)
    after = decision_prefix(tokenizer, fixed, i + 1)
    assert ids[: len(after)] == after
    assert all(x == -100 for x in labels[len(before) : len(after)])
    assert labels[len(after)] == ids[len(after)] != -100
    assert [x for x in labels if x != -100] == [x for x in supervised(tokenizer, clean)[1] if x != -100]


def test_release_drives_sft_and_online_requests(tmp_path):
    pytest.importorskip("pyarrow")
    cfg = config()
    feedback = [Feedback(stage=4, trials=100, success=0, errors={"stale_revision": 100})]
    rows, _ = plan(cfg, feedback)
    baseline, _ = plan(cfg, [])
    assert rows[:8] == baseline[:8] and rows[8:] != baseline[8:]
    jobs = []
    for row in rows:
        trace = Trace.load(row["reference"])
        candidate = {
            "trace": row["reference"],
            "origin": "solver",
            "seed": trace.task.seed,
            "review": check(row, trace),
        }
        jobs.append(
            {
                "row": row,
                "candidates": [candidate] if trace.task.split == "train" else [],
                "policies": [],
                "repairs": [],
                "embedding": [
                    value for _, stock in sorted(row["initial"]["stocks"].items()) for value in stock.values()
                ],
            }
        )
    publish(cfg, tmp_path, jobs)
    manifest = {
        "protocol": PROTOCOL,
        "prompt": "basic",
        "files": {p.name: digest(p) for p in tmp_path.iterdir()},
    }
    save(tmp_path / "manifest.json", manifest)
    consumer = {"plan_first": True, "prompt": "basic"}
    bind_release(consumer, tmp_path)
    assert scenario_task(consumer, "train", 3, 2, 4).plan_first
    assert not scenario_task(consumer, "train", 1, 2, 4).plan_first
    experts, _ = release_examples(tmp_path, "basic")
    assert Counter(t.task.version for t in experts).keys() == {1, 2, 3, 4}
    for v in range(1, 5):
        tasks, targets = training_pool(tmp_path, v)
        online = train_tasks({**consumer, "seed": 2156, "tasks": 32}, 3, v)
        assert set(online) == set(tasks) and all(isinstance(t, Task) for t in online)
        assert set(targets) == {t.key for t in tasks}
        assert all(t.plan_first == (v >= 2) for t in tasks)
        for split in ("dev", "eval"):
            assert all(
                t.split == split and t.plan_first == (v >= 2) for t in release_tasks(tmp_path, split, [v])
            )
    for name in ("grpo", "dev", "evaluation"):
        assert all(
            "reference" not in row and "actions" not in row for row in lines(tmp_path / f"{name}.jsonl")
        )
    with pytest.raises(ValueError):
        bind_release({"prompt": "guided"}, tmp_path)
    save(tmp_path / "manifest.json", {**manifest, "protocol": "extended"})
    with pytest.raises(ValueError):
        bind_release({}, tmp_path)
    with pytest.raises(ValueError, match="explicit planning"):
        scenario_task({"data": str(tmp_path), "plan_first": True}, "train", 3, 2, 4)
    with pytest.raises(ValueError):
        release_examples(tmp_path, "basic")
    with pytest.raises(ValueError):
        plan(cfg, [], [Task("train", 3, 44, 1)])
