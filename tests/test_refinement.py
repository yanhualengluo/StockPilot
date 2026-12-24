from dataclasses import asdict, replace
from pathlib import Path

import pytest

from stockpilot.decision_agent import can_compare, choose_plan
from stockpilot.rl.__main__ import load_config
from stockpilot.rl.continual import validate
from stockpilot.rl.credit import decision_feedback
from stockpilot.rl.environment import Environment, encode, execute, parse, scenario_task
from stockpilot.rl.rewards import FROZEN, allocation, cost, expert, verify
from stockpilot.rl.routing import K, filter_updates
from stockpilot.rl.teacher import train_tasks


def test_refinement_rehearses_without_losing_event_families():
    cfg = load_config(Path("training/refine.toml"))
    validate(cfg)
    rows = train_tasks(cfg, 3, 4)
    assert len(set(rows)) == cfg["tasks"]
    assert {t.version for t in rows} == {3, 4}
    assert {t.split for t in rows} == {"train"}
    assert {e.kind for t in rows for e in Environment(t).events} == {"stock", "delay", "policy"}
    with pytest.raises(ValueError, match="rehearsal"):
        validate({**cfg, "method": "sft"})


def prepared(version, index):
    task = scenario_task({}, "train", version, 15, index)
    env = Environment(task)
    query, policy, plan = expert(task).actions[:3]
    assert not can_compare(env, plan)
    env.step(query)
    assert not can_compare(env, plan)
    env.step(policy)
    return env, plan


def test_choose_plan_never_creates_a_better_allocation_or_advances_time():
    env, optimal = prepared(3, 0)
    state = env.snapshot()
    expensive = allocation(env, expensive_first=True)
    assert cost(env, expensive) > cost(env, parse(optimal)["allocations"])
    feasible = encode({**parse(optimal), "allocations": expensive})
    wrong = encode({**parse(optimal), "allocations": {}})
    assert choose_plan(env, [wrong, feasible]) == 1
    assert choose_plan(env, [feasible, optimal, optimal]) == 1
    assert choose_plan(env, [wrong, "{}", "not json"]) == 0
    assert env.state == state


def test_quote_comparison_is_invariant_to_unseen_future_events():
    env, plan = prepared(4, 0)
    before = env.snapshot()
    event = env.events[0]
    source = next(iter(parse(plan)["allocations"]))
    env.events = (replace(event, turn=3, kind="delay", wh=source, value=env.deadline + 1),)
    wrong = encode({**parse(plan), "shortage": -1})
    assert choose_plan(env, [wrong, plan]) == 1
    assert env.state == before
    assert "event" in env.step(plan)
    assert not can_compare(env, plan)
    with pytest.raises(ValueError, match="freshly checked"):
        choose_plan(env, [plan])


def feedback(traces):
    import numpy as np

    records = [
        {
            "trace": t,
            "steps": [{"raw": a, "span": (2 * i, 2 * i + 1)} for i, a in enumerate(t.actions)],
        }
        for t in traces
    ]
    cases = [verify(t.replay()) for t in traces]
    # verl passes DataProto.non_tensor_batch fields as NumPy object arrays.
    return decision_feedback(np.asarray(records, dtype=object), [FROZEN.score(c) for c in cases], cases)


def test_live_plan_receives_credit_only_for_verified_impacts():
    good = expert(scenario_task({}, "train", 4, 3, 1))
    last = max(i for i, a in enumerate(good.actions) if parse(a).get("tool") == "plan")
    limit = Environment(good.task).contract.turns
    # Valid plan followed by no execution. No claim that the plan caused this failure.
    abandoned = execute(good.task, good.actions[: last + 1] + ["{}"] * (limit - last - 1))
    invalid = encode({**parse(good.actions[last]), "allocations": {}})
    rejected = execute(good.task, good.actions[:last] + [invalid] + ["{}"] * (limit - last - 1))
    outcomes, local = feedback([good, abandoned] + [rejected] * (K - 2))
    assert outcomes == [1] + [0] * (K - 1)
    assert local[0] == [(2 * last, 2 * last + 1, 1)]
    assert local[1] == []
    assert local[2] == [(2 * last, 2 * last + 1, -1)]
    outcomes, local = feedback([rejected] * K)
    assert filter_updates(outcomes, local, [False] * K) == ([], {0: "no_signal"})
    with pytest.raises(ValueError, match="one task"):
        feedback([good] * (K - 1) + [expert(scenario_task({}, "train", 4, 3, 2))])


def test_decision_credit_cannot_use_held_out_tasks():
    case = scenario_task({}, "dev", 4, 3, 1)
    failed = execute(case, ["{}"] * Environment(case).contract.turns)
    with pytest.raises(ValueError, match="training"):
        feedback([failed] * K)


def test_terminal_credit_goes_only_to_the_final_accepted_proposal():
    env, optimal = prepared(3, 0)
    original = expert(env.task)
    earlier = encode({**parse(optimal), "allocations": allocation(env, expensive_first=True)})
    wrong = encode({**parse(optimal), "allocations": {}})
    improved = execute(env.task, original.actions[:2] + [earlier, wrong] + original.actions[2:])
    assert verify(improved.replay()).success
    failed = execute(env.task, ["{}"] * env.contract.turns)
    _, local = feedback([improved] + [failed] * (K - 1))
    assert local[0] == [(6, 7, -1.0), (8, 9, 1.0)]


def test_native_study_roundtrip_is_split_safe_and_preserves_public_inputs(tmp_path):
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from stockpilot.rl.continual import save
    from stockpilot.rl.environment import Task
    from stockpilot.synthesis.export import digest, task_data, training_pool, write
    from stockpilot.synthesis.graph import synthesize
    from training.prepare_study import prepare

    source = tmp_path / "source"
    source.mkdir()
    design = {"files": {}}
    for split in ["train", "dev", "eval"]:
        rows = [synthesize(Task(split, v, 11, v, "{}"), guided=False) for v in range(1, 5)]
        path = source / f"{split}.jsonl"
        write(path, (r["reference"] if split == "train" else task_data(r) for r in rows))
        design[split] = len(rows)
        design["files"][path.name] = digest(path)
    save(source / "design.json", design)
    dst = tmp_path / "release"
    counts = prepare(source, dst)
    assert counts["train"] == {1: 1, 2: 1, 3: 1, 4: 1}
    tasks, demos = training_pool(dst, 4)
    assert len(tasks) == len(demos) == 1
    assert tasks[0].spec and not tasks[0].plan_first
    row = pq.read_table(dst / "grpo.parquet").to_pylist()[-1]
    assert row["prompt"] == Environment(tasks[0]).messages()
    assert row["reward_model"]["ground_truth"] == tasks[0].key
    with pytest.raises(FileExistsError):
        prepare(source, dst)
    (source / "train.jsonl").write_text((source / "eval.jsonl").read_text())
    with pytest.raises(ValueError, match="file changed"):
        prepare(source, tmp_path / "damaged")
    assert not (tmp_path / "damaged").exists()


def test_branch_group_compares_current_cost_without_changing_the_state():
    from stockpilot.rl.branch_train import quote_scores

    env, plan = prepared(3, 0)
    state = env.snapshot()
    costly = encode({**parse(plan), "allocations": allocation(env, expensive_first=True)})
    wrong = encode({**parse(plan), "shortage": -1})
    group = [plan, costly, wrong, "not json"] * 2
    scores = quote_scores(env, group)
    assert scores[:4] == scores[4:]
    assert scores[0] == 1 > scores[1] > 0
    assert scores[2] == scores[3] == 0
    assert env.state == state
    with pytest.raises(ValueError, match="complete group"):
        quote_scores(env, group[:-1])


def test_branch_group_observes_changes_before_credit_and_rejects_bad_replay(tmp_path):
    import json

    from stockpilot.rl.branch_train import audit_groups, quote_scores, ready

    cfg = load_config(Path("training/refine.toml"))
    task = train_tasks(cfg, 3, 4)[0]
    sample = expert(task)
    prefix = []
    env = Environment(task)
    for raw in sample.actions:
        if ready(env):
            break
        prefix.append([raw, env.step(raw)])
    assert env.state.recovered and env.state.checked and env.state.queried
    actions = [sample.actions[len(prefix)]] * K
    scores = quote_scores(env, actions)
    assert scores == [1.0] * K
    row = {
        "key": task.key,
        "prefix": prefix,
        "remaining": env.contract.turns - env.state.turn,
        "actions": actions,
        "scores": scores,
    }
    job = {"rows": [asdict(task)], "mode": "rl", "config": cfg}
    metrics = {"updates": 0, "excluded": {task.key: "no_signal"}}
    path = tmp_path / "groups.jsonl"
    path.write_text(json.dumps(row))
    audit_groups(job, path, metrics)
    row["scores"][0] = 0.0
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="score drift"):
        audit_groups(job, path, metrics)
    job["rows"][0]["split"] = "eval"
    with pytest.raises(ValueError, match="training partition"):
        audit_groups(job, path, metrics)
