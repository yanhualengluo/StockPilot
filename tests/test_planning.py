from dataclasses import asdict
from pathlib import Path

import pytest

from stockpilot.rl.continual import Round, artifacts, read_traces, save
from stockpilot.rl.credit import decision_nodes, identity, seed_for
from stockpilot.rl.environment import Environment, Task, Trace, encode, parse, scenario_task
from stockpilot.rl.rewards import FROZEN, Reward, evolve, expert, probes, verify
from stockpilot.rl.teacher import train_tasks


def task(version, index=0):
    return scenario_task({}, "train", version, 75, index)


def test_plan_required_and_untrusted_quantities():
    case = task(2)
    old = Environment(Task("train", 2, 75, 0))
    env = Environment(case)
    assert env.state == old.state and env.sku == old.sku and env.target == old.target
    assert "plan" not in old.contract.tools and "plan" in env.contract.tools
    actions = expert(case).actions
    for a in actions[:2]:
        env.step(a)
    snapshot = env.snapshot()
    assert env.step(actions[3]) == {"error": "plan_required"}
    assert env.step(actions[-1]) == {"error": "draft_incomplete"} and not env.done
    plan = parse(actions[2])
    wh, qty = next(iter(plan["allocations"].items()))
    for value in [True, -1, 0, 1.5, "3", {"bad": 1}]:
        env.restore(snapshot)
        assert env.step(encode({**plan, "allocations": {wh: value}})) == {"error": "invalid_quantities"}
        assert not env.state.proposal and not env.state.plan
    env.restore(snapshot)
    assert env.step(encode({**plan, "allocations": {wh: qty - 1}})) == {"error": "plan_total_mismatch"}
    assert env.step(encode({**plan, "available": plan["available"] + 1})) == {
        "error": "inventory_calculation_mismatch"
    }
    assert env.step(actions[2])["plan_accepted"]
    assert env.step(encode({**parse(actions[3]), "qty": qty - 1})) == {"error": "transfer_plan_mismatch"}
    assert not env.state.plan
    assert env.step(actions[3])["draft"] == {wh: qty}
    assert env.step(actions[-1])["submitted"]
    assert verify(env).success and verify(env).rejections == 3


def test_multistep_partial_and_inconsistent_submit_do_not_commit():
    case = task(3)
    actions = expert(case).actions
    env = Environment(case)
    for raw in actions[:4]:
        env.step(raw)
    first_draft = env.snapshot()
    assert not env.feasible()
    assert env.step(actions[-1]) == {"error": "draft_incomplete"}
    assert not env.done and env.state.answer is None
    for raw in actions[4:-1]:
        env.step(raw)
    assert env.feasible()
    wrong = encode({**parse(actions[-1]), "shortage": 0})
    assert env.step(wrong) == {"error": "report_plan_mismatch"} and not env.done
    assert env.step(actions[-1])["submitted"] and verify(env).success
    env.restore(first_draft)
    proposal = parse(actions[2])
    wh = next(iter(env.state.plan))
    plan = proposal["allocations"]
    other = next(k for k in plan if k != wh)
    plan[wh] -= 1
    plan[other] += 1
    assert env.step(encode(proposal)) == {"error": "existing_draft_conflict"}
    assert env.state.proposal == first_draft.proposal


@pytest.mark.parametrize("index", range(3))
def test_plan_is_invalidated_on_each_event_and_replay_is_deterministic(index):
    case = task(4, index)
    trace = expert(case)
    env = Environment(case)
    event = env.events[0]
    for action in trace.actions[: event.turn]:
        env.step(action)
    assert env.state.stale and env.state.proposal is None
    stale = env.snapshot()
    assert env.step(trace.actions[-1]) == {"error": "stale_revision"}
    env.restore(stale)
    assert env.step(trace.actions[event.turn]) == {"reset": True}
    assert not env.state.plan and env.state.proposal is None
    assert not env.state.checked and not env.state.queried
    for action in trace.actions[event.turn + 1 :]:
        env.step(action)
    assert verify(env).recovered and env.state == trace.replay().state


def test_plan_is_a_distinct_counterfactual_node_and_sft_has_no_hindsight():
    case = task(2)
    t = expert(case)
    env = Environment(case)
    for raw in t.actions[:2]:
        env.step(raw)
    action = parse(t.actions[2])
    assert identity(t.actions[2]) == identity(encode(action))
    assert identity(encode({**action, "allocations": {"X": False}})) is None
    step = {"raw": t.actions[2], "span": (1, 3), "state": env.snapshot()}
    assert decision_nodes(
        [step], [0.0, 0.7, 0.8], {"critical_only": True, "min_entropy": 0.3, "nodes": 1}
    ) == [0]
    assert not env.state.proposal and "allocations" not in encode(t.observations[:2])
    assert env.step(t.actions[2]) == {"plan_accepted": True, "revision": 0}


def test_plan_contract_used_in_scout_selection_and_reward_regression():
    cfg = {"seed": 3, "tasks": 4, "dev_tasks": 3, "eval_tasks": 4}
    driver = Round(cfg, Path("."), 1, 2, {"adapter": None, "reward": asdict(Reward())})
    assert "plan" in driver.report["contract"]["tools"]
    for item in [*driver.selection_dev, *driver.benchmark, *train_tasks(cfg, 1, 2)]:
        assert item.plan_first == (item.version > 1)
    for v in (2, 3, 4):
        good, *wrong = probes(task(v))
        assert verify(good.replay()).success
        assert all(not verify(t.replay()).success for t in wrong)
        rule, audit = evolve(Reward(), v, [good, *wrong], [], "governed")
        assert rule and all(audit["gates"].values())


def test_resume_only_verified_complete_job(tmp_path):
    cfg = {"seed": 3, "tasks": 4, "dev_tasks": 3, "eval_tasks": 4, "gpus": 1, "teacher_samples": 2}
    driver = Round(cfg, tmp_path, 0, 1, {"adapter": None, "reward": asdict(Reward())})
    folder = tmp_path / "held-out"
    folder.mkdir()
    t = driver.benchmark[0]
    env = Environment(t)
    raw = '{"tool":"finish","available":0,"shortage":0}'
    trace = Trace(t, [raw], [env.step(raw)])
    spec = {
        "config": cfg,
        "seed": seed_for(driver.seed, "held-out"),
        "mode": "eval",
        "adapter": None,
        "rows": [asdict(t)],
        "reward": asdict(FROZEN),
    }
    save(folder / "job.json", spec)
    save(folder / "metrics.json", {"generated": len(trace.actions)})
    (folder / "traces.jsonl").write_text(encode(asdict(trace)) + "\n")
    save(folder / "completed.json", {"seconds": 1.0, "artifacts": artifacts(folder)})
    assert driver.job("held-out", "eval", None, [t]) == read_traces(folder / "traces.jsonl")
    with pytest.raises(ValueError, match="changed"):
        driver.job("held-out", "eval", None, [driver.benchmark[1]])
    (folder / "traces.jsonl").write_text("")
    with pytest.raises(ValueError, match="changed"):
        driver.job("held-out", "eval", None, [t])


def test_resume_rejects_a_swapped_parent_or_reward(tmp_path):
    import json

    from stockpilot.rl.continual import commit, validate_resume

    state = {"accepted": {"adapter": None, "reward": asdict(Reward())}, "ledger": []}
    folder = tmp_path / "000-V1-run"
    folder.mkdir()
    commit(state, folder, {"round": 0, "stage": 1, "parent": state["accepted"], "accepted": False})
    loaded = json.loads((tmp_path / "state.json").read_text())
    validate_resume(loaded, tmp_path, [1, 2])
    save(folder / "regression.json", [])
    with pytest.raises(ValueError, match="regression evidence"):
        validate_resume(loaded, tmp_path, [1, 2])
    (folder / "regression.json").unlink()
    with pytest.raises(ValueError, match="round directory"):
        validate_resume(loaded, tmp_path, [2])
    for key, value in [("adapter", "/unexpected"), ("reward", asdict(FROZEN))]:
        changed = {**loaded, "accepted": {**loaded["accepted"], key: value}}
        with pytest.raises(ValueError, match="Accepted policy or reward changed"):
            validate_resume(changed, tmp_path, [1])


def test_prompt_is_public_consistent_and_does_not_change_world_or_answer():
    from stockpilot.rl.prompts import STYLES

    for v in range(1, 5):
        control = task(v)
        expected = expert(control)
        for style in STYLES:
            case = scenario_task({"prompt": style}, "train", v, 75, 0)
            env = Environment(case)
            base = Environment(control)
            assert (env.state, env.sku, env.target, env.events) == (
                base.state,
                base.sku,
                base.target,
                base.events,
            )
            system = env.messages()[0]["content"]
            assert all(f'"tool":"{tool}"' in system for tool in env.contract.tools)
            assert ('"tool":"plan"' in system) == (v >= 2)
            assert ('"tool":"replan"' in system) == (v == 4)
            assert env.messages()[1] == base.messages()[1]
            assert (
                system
                == Environment(scenario_task({"prompt": style}, "eval", v, 222, 2)).messages()[0]["content"]
            )
            trace = expert(case)
            assert trace.actions == expected.actions and trace.observations == expected.observations
            assert Trace.load(asdict(trace)).replay().state == trace.replay().state
    external = scenario_task({"data": "release", "prompt": "guided"}, "train", 3, 7, 1)
    assert not external.plan_first and external.prompt == "basic"


def test_rejected_proposal_counted_only_after_latest_revision():
    from stockpilot.rl.evaluation import evaluate

    case = scenario_task({}, "dev", 4, 76, 1)
    env = Environment(case)
    trace = Trace(case, [], [])
    actions = [
        encode({"tool": "query", "sku": env.sku}),
        encode({"tool": "policy"}),
        encode({"tool": "plan", "available": 0, "shortage": 0, "allocations": {}}),
    ]
    while not env.done:
        raw = actions[env.state.turn] if env.state.turn < len(actions) else encode({"tool": "replan"})
        trace.actions.append(raw)
        trace.observations.append(env.step(raw))
    assert "plan" in env.state.calls and env.state.revision
    counts = evaluate([trace], 4)["new_planning"]
    assert counts["tasks"] == 1 and counts["proposed"] == counts["valid"] == counts["solved"] == 0


def test_accepted_plan_invalidated_by_same_turn_event_requires_new_submission():
    from stockpilot.rl.environment import execute
    from stockpilot.rl.evaluation import evaluate

    case = scenario_task({}, "dev", 4, 42, 11)
    env = Environment(case)
    assert (env.events[0].turn, env.events[0].kind, env.events[0].value) == (3, "policy", 34)
    queries = [encode({"tool": "query", "sku": env.sku}), encode({"tool": "policy"})]
    totals = {"available": 42, "shortage": 72}
    old = queries + [encode({"tool": "plan", "allocations": {"BJ": 60, "HZ": 12}, **totals})]
    reset = encode({"tool": "replan"})
    abandoned = execute(case, old + [reset] * (env.contract.turns - len(old)))
    assert abandoned.observations[2]["plan_accepted"] and "event" in abandoned.observations[2]
    assert not evaluate([abandoned], 4)["new_planning"]["valid"]
    revised = {"BJ": 34, "HZ": 34, "GZ": 4}
    new = queries + [encode({"tool": "plan", "allocations": revised, **totals})]
    new.extend(encode({"tool": "transfer", "source": k, "qty": v}) for k, v in revised.items())
    recovered = execute(case, old + [reset] + new + [encode({"tool": "finish", **totals})])
    prior = scenario_task({}, "dev", 2, 42, 0)
    failed = execute(prior, ["{}"] * Environment(prior).contract.turns)
    assert set(evaluate([failed, recovered], 4)["new_planning"].values()) == {1}


def test_pre_planner_releases_preserve_explicit_values():
    from stockpilot.synthesis.quality import with_plan_defaults

    original = {"task": {"version": 3}, "initial": {"limit": 10}}
    restored = with_plan_defaults(original)
    assert restored["task"] == {"version": 3, "plan_first": False, "prompt": "basic"}
    assert restored["initial"] == {"limit": 10, "proposal": None}
    assert "prompt" not in original["task"]
    changed = {"task": {"version": 3, "prompt": "altered"}, "initial": {"proposal": {}}}
    assert with_plan_defaults(changed)["task"]["prompt"] == "altered"
    assert with_plan_defaults(changed)["initial"]["proposal"] == {}


def test_concurrent_driver_cannot_claim_the_same_output(tmp_path):
    import fcntl

    from stockpilot.rl.__main__ import load_config
    from stockpilot.rl.continual import run

    cfg = load_config(Path("training/local.toml"))
    with (tmp_path / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Another training driver"):
            run(cfg, tmp_path)
    assert not (tmp_path / "state.json").exists()


def test_routing_rejects_unaccepted_sft_weights(tmp_path):
    cfg = {"seed": 7, "dev_tasks": 2, "eval_tasks": 2}
    runner = Round(cfg, tmp_path, 0, 1, {"adapter": None, "reward": asdict(Reward())})
    with pytest.raises(ValueError, match="accepted parent"):
        runner.job("scout", "scout", "unapproved", [task(1)])
    assert not (tmp_path / "scout").exists()


def test_held_out_forgetting_counts_previously_solved_tasks_only():
    from stockpilot.rl.environment import execute
    from training.ablate import retained_metrics

    old = Task("eval", 1, 633, 1)
    current = Task("eval", 2, 633, 2)
    fail = encode({"tool": "finish", "available": -1, "shortage": -1})
    rows = [execute(t, [fail]) for t in [old, current]]
    solved, stats = retained_metrics(rows, 2, Reward(), {old.key})
    assert not solved and stats["lost"] == [old.key] and stats["forgetting"] == 1
    assert stats["high_rewards"] == 0 and stats["high_reward_error"] is None
    assert retained_metrics(rows, 2, Reward(), set())[1]["forgetting"] is None
    with pytest.raises(ValueError, match="benchmark changed"):
        retained_metrics(rows, 2, Reward(), {"missing"})


def test_stockpilot_keeps_existing_work_and_escalates_only_late_drafts():
    from stockpilot.decision_agent import Recommendation, decide, needs_planning

    case = next(
        t
        for t in (task(2, i) for i in range(100))
        if any(s.days > Environment(t).deadline for s in Environment(t).state.stocks.values())
    )
    env = Environment(case)
    late = next(k for k, r in env.state.stocks.items() if r.days > env.deadline)
    on_time = next(k for k, r in env.state.stocks.items() if k != env.target and r.days <= env.deadline)
    draft = Recommendation(50, 20, {late: 20}, True)
    assert needs_planning(case, draft)
    assert not needs_planning(case, Recommendation(50, 20, {on_time: 20}, True))
    blocked = Recommendation(None, None, {}, False)
    assert decide(case, blocked, None) == (blocked, None)
    assert decide(task(1), draft, None) == (draft, None)
    for t in [case, task(3), task(4)]:
        rec, trace = decide(t, draft if t == case else None, expert)
        assert rec.submitted and rec.allocations == trace.replay().state.plan
        with pytest.raises(ValueError, match="different task"):
            decide(t, draft if t == case else None, lambda _: expert(task(1)))


def test_paired_comparison_rejects_train_and_different_tasks():
    from training.compare_agent import compare

    with pytest.raises(ValueError, match="unseen"):
        compare([expert(task(2))], [expert(task(2))])
    with pytest.raises(ValueError, match="identical"):
        compare([expert(task(1))], [expert(task(2))])


def test_balanced_training_replays_each_skill_and_keeps_evaluation_separate():
    from training.fit_decision import demonstrations

    cfg = {"seed": 1729, "plan_first": True, "prompt": "basic"}
    traces = list(demonstrations(cfg, 3))
    assert traces == list(demonstrations(cfg, 3))
    assert [t.task.version for t in traces] == [1, 2, 3, 4] * 3
    assert len({t.task.key for t in traces}) == 12
    for t in traces:
        assert t.task.split == "train" and verify(t.replay()).success
        held = scenario_task(cfg, "eval", t.task.version, t.task.seed, t.task.index)
        assert Environment(t.task).sku != Environment(held).sku


def test_existing_draft_requires_timely_delivery_and_exact_figures():
    from stockpilot.decision_agent import Recommendation
    from training.compare_stockpilot import common_success

    case = next(
        t
        for t in (scenario_task({}, "eval", 2, 42, i) for i in range(100))
        if any(s.days > Environment(t).deadline for s in Environment(t).state.stocks.values())
    )
    env = Environment(case)
    a, q = env.destination.available, env.destination.shortage
    late = next(k for k, s in env.state.stocks.items() if s.days > env.deadline)
    ok = next(k for k in env.state.stocks if env.capacity(k) >= q)
    assert common_success(case, Recommendation(a, q, {ok: q}, True))
    for rec in [
        Recommendation(a, q, {ok: q}, False),
        Recommendation(a, q, {late: q}, True),
        Recommendation(a, q, {ok: q - 1}, True),
        Recommendation(a + 1, q, {ok: q}, True),
    ]:
        assert not common_success(case, rec)


def test_stockpilot_comparison_checks_evidence_and_counts_paired_cases(tmp_path):
    import json

    from stockpilot.rl.environment import execute
    from stockpilot.synthesis.export import digest
    from training.compare_stockpilot import benchmark

    case = scenario_task({}, "eval", 1, 42, 0)
    env = Environment(case)
    stock = env.destination
    save(tmp_path / "protocol.json", {"seed": case.seed})
    save(
        tmp_path / "original.jsonl",
        {
            "key": case.key,
            "available": stock.available,
            "shortage": stock.shortage,
            "plan": {},
            "submitted": True,
        },
    )
    trace = execute(case, ["{}"] * env.contract.turns)
    for name in ["base", "post"]:
        path = tmp_path / f"policy-{name}.jsonl"
        save(path, asdict(trace))
        save(
            tmp_path / f"policy-{name}.json",
            {
                "adapter": None if name == "base" else "adapter",
                "traces": digest(path),
                "protocol": digest(tmp_path / "protocol.json"),
            },
        )
    benchmark(tmp_path, [case], ["base", "post"])
    report = json.loads((tmp_path / "stockpilot-results.json").read_text())
    assert report["post"]["vs_base"]["wins"] == 0
    assert report["post"]["vs_stockpilot"]["after"] == 1
    assert "vs_post" not in report["post"]
    with pytest.raises(ValueError, match="distinct"):
        benchmark(tmp_path, [case, case], ["base", "post"])
    save(tmp_path / "protocol.json", {"seed": case.seed + 1})
    with pytest.raises(ValueError, match="protocol"):
        benchmark(tmp_path, [case], ["base", "post"])


@pytest.mark.parametrize("accepted", [False, True])
def test_policy_comparison_labels_the_selected_checkpoint_by_digest(tmp_path, accepted):
    from stockpilot.synthesis.export import digest
    from training.compare_stockpilot import decision_roles

    parent, trial = tmp_path / "parent", tmp_path / "trial"
    for folder in [parent, trial]:
        folder.mkdir()
        (folder / "adapter_model.safetensors").write_bytes(folder.name.encode())
    decision = tmp_path / "decision.json"
    save(
        decision,
        {
            "parent": {"adapter": str(parent)},
            "adapter": str(trial),
            "accepted": accepted,
            "reason": "accepted" if accepted else "cumulative evaluation rejected",
        },
    )
    by_hash = decision_roles(decision)
    assert by_hash[digest(parent / "adapter_model.safetensors")]["selected"] is not accepted
    assert by_hash[digest(trial / "adapter_model.safetensors")]["selected"] is accepted
