"""Core invariants. No GPU, model weights, network, stock database or Ray cluster needed."""

import asyncio
import math
import tomllib
from dataclasses import asdict
from pathlib import Path

import pytest

from stockpilot.rl.credit import branch, decision_nodes, token_credit
from stockpilot.rl.dialogue import Response, record_turn, trim_padding
from stockpilot.rl.environment import Environment, Task, Trace, contract, encode, execute, parse
from stockpilot.rl.evaluation import admission, evaluate
from stockpilot.rl.rewards import FROZEN, Reward, evolve, expert, misjudged, probes, verified_target, verify
from stockpilot.rl.routing import Evidence, p90, route, trimmed_mean


def test_round_trim_p90_and_exclusive_pools():
    assert trimmed_mean([float("nan"), *([0.0] * 6), *([0.5] * 10), *([1.0] * 4)]) == pytest.approx(8 / 18)
    assert p90([0, 1, 2, 3]) == pytest.approx(2.7)

    def group(scores, h, target=True):
        return Evidence(scores, [[0.1]] * 7 + [[0, h]], target)

    groups = {
        "easy": group([1] * 8, 9),
        "hard": group([0] * 8, 2),
        "harder": group([0] * 8, 3),
        "mixed": group([0, 1] * 4, 4),
        "mixed_uncertain": group([0, 1] * 4, 6),
        "absent": group([0] * 8, 1, False),
        "bad": group([math.nan] * 8, 10),
        "missing": group([1] * 7, 1),
        "bad_entropy": group([1] * 8, float("inf")),
    }
    out = route(groups, "entropy", 1, 1, 1)
    assert out["sft"] == ["harder"]
    assert out["rl"] == ["mixed_uncertain"]
    assert out["pools"]["monitor"] == ["easy"]
    assert set(out["pools"]["quarantine"]) == {"absent", "bad", "missing", "bad_entropy"}
    assert out["uncertainty"]["harder"] == pytest.approx(2.7)
    assert route({"tie": group([0.5] * 8, 1)}, "reward", 1, 1, 1)["pools"]["monitor"] == ["tie"]
    for arm in ("random", "reward", "entropy"):
        a = route(groups, arm, 7, 1, 1)
        assert a == route(groups, arm, 7, 1, 1)
        assert not set(a["sft"]) & set(a["rl"])


@pytest.mark.parametrize("version", range(1, 5))
def test_contract_experts_and_mutated_negative_cases(version):
    for i in range(12):
        task = Task("train", version, 19, i)
        good, *bad = probes(task)
        env = good.replay()
        assert verify(env).success
        assert env.state.turn <= contract(version).turns
        assert verified_target(task, bad) is None
        assert verified_target(task, [*bad, good]) is good
        for trace in bad:
            assert not verify(trace.replay()).success
            assert FROZEN.score(verify(trace.replay())) < FROZEN.score(verify(env))
        if version >= 3:
            assert len(env.state.plan) >= 2
            assert sum(env.state.plan.values()) == env.destination.shortage
        if version == 4:
            assert env.state.revision == 1 and verify(env).recovered
            assert env.events[0].kind == ("stock", "delay", "policy")[i % 3]
        with pytest.raises(ValueError):
            env.step(good.actions[-1])
        good.observations[0] = {}
        with pytest.raises(ValueError, match="drift"):
            good.replay()


def test_exact_snapshot_isolation_and_no_solution_in_observations():
    task = Task("train", 4, 51, 2)
    env = Environment(task)
    good = expert(task)
    for text in good.actions[: env.events[0].turn - 1]:
        env.step(text)
    snapshot = env.snapshot()
    a = env.step(good.actions[snapshot.turn])
    env.restore(snapshot)
    b = env.step('{"tool":"transfer","source":"unknown","qty":true}')
    assert a["event"] == b["event"] and b["error"] == "arguments"
    assert env.state.turn == snapshot.turn + 1
    assert snapshot.revision == 0
    assert env.step('{"tool":"policy"}') == {"error": "stale_revision"}
    env.restore(snapshot)
    assert env.step(good.actions[snapshot.turn]) == a
    assert "plan" not in good.observations[0]
    assert set(good.observations[0]) == set(env.state.stocks)
    assert parse('{"tool":"policy","tool":"query"}') == {}


def test_data_partitions_and_replay_guards():
    families = [
        {Environment(Task(split, 2, 11, i)).sku for i in range(64)} for split in ("train", "dev", "eval")
    ]
    assert sum(map(len, families)) == len(set.union(*families))
    held = Task("eval", 1, 11, 0)
    with pytest.raises(ValueError):
        expert(held)
    trace = execute(held, ['{"tool":"finish","available":0,"shortage":0}'])
    with pytest.raises(ValueError):
        evolve(Reward(), 1, [trace], [], "governed")
    with pytest.raises(ValueError):
        evaluate([trace], 1, Reward())
    with pytest.raises(ValueError):
        evaluate([expert(Task("train", 1, 11, 0))], 1)


def test_reward_repair_and_frozen_measure():
    task = Task("train", 2, 11, 0)
    good, wrong, incomplete = probes(task)
    parent = Reward()
    invalid = verify(incomplete.replay())
    assert misjudged(parent, invalid)
    frozen = FROZEN.score(invalid)
    history = probes(Task("train", 1, 11, 0))
    rule, report = evolve(parent, 2, [good, wrong, incomplete], history, "governed")
    assert all(report["gates"].values()) and rule.version == 2
    assert "constraints" in report["delta"]["add_terms"]
    assert not misjudged(rule, invalid)
    assert rule == Reward.load(asdict(rule))
    assert FROZEN.score(invalid) == frozen
    assert evolve(parent, 2, [good], history, "static")[0] == parent
    ungated = evolve(parent, 2, [good], history, "ungated")[0]
    assert ungated.scope == 4 and evolve(ungated, 3, [good], history, "ungated")[0] == ungated


def test_same_contract_high_reward_abuse_triggers_delta():
    task = Task("train", 1, 9, 0)
    good = expert(task)
    repeated = execute(task, [good.actions[0]] * 3 + good.actions[1:])
    j = verify(repeated.replay())
    assert not j.success and misjudged(Reward(), j)
    rule, report = evolve(Reward(), 1, [repeated], [], "governed")
    assert not misjudged(rule, j)
    assert "tool" in report["delta"]["add_penalties"]


def test_regressions_can_block_a_new_task_gain():
    cfg = tomllib.loads((Path(__file__).parents[1] / "training/agent.toml").read_text())
    before = {
        "retained_solved": ["one"],
        "slices": {"1": 0.8, "2": 0.1},
        "new_reward": 0.1,
        "new_success": 0.25,
        "cumulative_reward": 0.45,
    }
    after = {**before, "new_reward": 0.5, "cumulative_reward": 0.65}
    assert admission(before, after, 2, cfg["gate"])["accepted"]
    assert not admission(before, {**after, "new_success": 0.0}, 2, cfg["gate"])["accepted"]
    result = admission(before, {**after, "retained_solved": []}, 2, cfg["gate"])
    assert not result["accepted"] and result["forgetting_rate"] == 1
    result = admission(before, {**after, "slices": {"1": 0.7, "2": 0.5}}, 2, cfg["gate"])
    assert not result["checks"]["retention"]


def test_paired_branch_return_and_suffix_seed():
    task = Task("train", 1, 9, 0)
    env = Environment(task)
    good = expert(task)
    first, last = good.actions
    wrong = encode({"tool": "query", "sku": "invalid"})
    step = {"state": env.snapshot(), "raw": first, "tokens": [23], "span": (0, 1)}
    calls = []

    async def draw(context, seed):
        calls.append((context.copy(), seed))
        return (wrong, [24]) if len(context) == 1 else (last, [25])

    options = {
        "attempts": 1,
        "alternatives": 1,
        "repeats": 3,
        "nodes": 1,
        "critical_only": True,
        "min_entropy": 1.5,
    }
    assert decision_nodes([step], [2.0], options) == [0]
    assert decision_nodes([step], [1.0], options) == []
    effect = asyncio.run(branch(task, step, [22], draw, lambda obs, tokens: [99], FROZEN, options, 7))
    assert effect == pytest.approx(
        FROZEN.score(verify(good.replay())) - FROZEN.score(verify(execute(task, [wrong, last]).replay()))
    )
    assert [seed for _, seed in calls[1:4]] == [seed for _, seed in calls[4:]]
    assert len({seed for _, seed in calls[1:4]}) == 3
    assert step["state"].turn == 0 and env.state.turn == 0


@pytest.mark.parametrize(
    "ids, expected, suffix",
    [([7, 2, 0], [7, 2], "\n"), ([7, 0, 0], [7, 0], "!\n"), ([7], [7], "!\n")],
)
def test_record_turn(ids, expected, suffix):
    from unittest.mock import Mock

    task = Task("train", 1, 9, 0)
    demo = expert(task)
    env, trace, context = Environment(task), Trace(task, [], []), [3]
    tokenizer = Mock(eos_token_id=2, pad_token_id=0, eos_token="!")
    tokenizer.decode.side_effect = demo.actions
    tokenizer.apply_chat_template.return_value = "obs"
    tokenizer.encode.return_value = [8]
    record_turn(tokenizer, env, trace, context, trim_padding(ids, {0, 2}))
    tokenizer.decode.assert_called_once_with([7], skip_special_tokens=False)
    tokenizer.encode.assert_called_once_with(suffix + "obs", add_special_tokens=False)
    assert context == [3, *expected, 8]
    record_turn(tokenizer, env, trace, context, [9, 2])
    assert env.done and trace == demo
    assert context == [3, *expected, 8]


def test_action_spans_and_organization_of_masks():
    response = Response()
    response.append([1, 2], [8, 9, 10])
    response.append([3])
    assert response.spans == [(0, 2), (5, 6)]
    assert response.mask == [1, 1, 0, 0, 0, 1]


def test_registered_verl_estimator_changes_only_selected_action_gradients():
    torch = pytest.importorskip("torch")
    pytest.importorskip("verl")
    import numpy as np
    from omegaconf import OmegaConf
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla, get_adv_estimator_fn

    from stockpilot.rl.worker import stock_advantage

    assert get_adv_estimator_fn("stockpilot") is stock_advantage
    mask = torch.tensor([[1, 1, 0, 1, 0]] * 8)
    with pytest.raises(ValueError):
        token_credit([[(1, 3, 1.0)]], mask, 0.5)
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    rewards[:, 3] = torch.arange(8) / 8
    cfg = OmegaConf.create(
        {"clip_ratio": 0.2, "clip_ratio_low": None, "clip_ratio_high": None, "global_batch_info": {}}
    )

    def gradient(weight):
        local = token_credit([[(0, 2, 0.8)]] + [[] for _ in range(7)], mask, weight)
        advantages, _ = stock_advantage(rewards, mask, np.zeros(8, dtype=int), local)
        policy = torch.zeros_like(rewards, requires_grad=True)
        loss, _ = compute_policy_loss_vanilla(policy.detach(), policy, advantages, mask, config=cfg)
        loss.backward()
        return policy.grad

    vanilla, adjusted = gradient(0), gradient(0.5)
    assert not adjusted[mask == 0].any()
    assert torch.all(adjusted[0, :2] < vanilla[0, :2])
    assert torch.equal(adjusted[0, 2:], vanilla[0, 2:])
    assert torch.equal(adjusted[1:], vanilla[1:])


def test_atomic_admission_keeps_both_parent_versions_on_rejection(tmp_path):
    import json

    from stockpilot.rl.continual import commit

    state = {"ledger": [], "accepted": {"adapter": None, "reward": asdict(Reward())}}
    for i, accepted in enumerate((True, False)):
        folder = tmp_path / str(i)
        folder.mkdir()
        commit(
            state,
            folder,
            {"accepted": accepted, "adapter": str(folder), "candidate_reward": asdict(Reward(i + 2, i + 2))},
        )
    saved = json.loads((tmp_path / "state.json").read_text())
    assert len(saved["ledger"]) == 2
    assert saved["accepted"]["adapter"] == str(tmp_path / "0")
    assert Reward.load(saved["accepted"]["reward"]) == Reward(2, 2)


def test_single_device_keeps_every_on_policy_task():
    pytest.importorskip("verl")
    from stockpilot.rl.worker import batches

    cfg = tomllib.loads((Path(__file__).parents[1] / "training/agent.toml").read_text())
    assert cfg["gpus"] == cfg["tp"] == 1 and cfg["credit"] == "vanilla"
    tasks = [Task("train", 1, 7, i) for i in range(7)]
    job = {"config": cfg, "mode": "rl", "rows": [asdict(t) for t in tasks]}
    chunks = list(batches(job))
    assert [len(group) for group in chunks] == [4, 3]
    assert [t for group in chunks for t in group] == tasks
    with pytest.raises(ValueError):
        list(batches(dict(job, config=dict(cfg, gpus=2))))
    with pytest.raises(ValueError):
        list(batches(dict(job, rows=[asdict(Task("dev", 1, 7, 1))])))
    with pytest.raises(ValueError):
        list(batches(dict(job, rows=[job["rows"][0]] * 2)))


def test_fresh_groups_keep_local_credit_but_drop_bad_or_empty_supervision():
    from stockpilot.rl.routing import filter_updates

    local = [[] for _ in range(32)]
    local[10] = [(1, 2, 0.2)]
    unreliable = [False] * 32
    unreliable[18] = True
    scores = [0.5] * 16 + [0.0, 1.0] * 8
    keep, dropped = filter_updates(scores, local, unreliable)
    assert keep == [*range(8, 16), *range(24, 32)]
    assert dropped == {0: "no_signal", 16: "reward_error"}
    with pytest.raises(ValueError):
        filter_updates(scores[:-1], local, unreliable)


def test_governed_branch_rejects_reward_hacking():
    task = Task("train", 1, 9, 0)
    first, last = expert(task).actions
    env = Environment(task)
    env.step(first)
    env.step(first)
    step = {"state": env.snapshot(), "raw": last, "tokens": [7]}

    async def draw(context, seed):
        return (first, [8]) if len(context) == 1 else (last, [7])

    async def compare(governed):
        return await branch(
            task,
            step,
            [1],
            draw,
            lambda obs, tokens: [9],
            Reward(),
            {"attempts": 1, "alternatives": 1, "repeats": 2},
            42,
            governed=governed,
        )

    assert asyncio.run(compare(False)) is not None
    assert asyncio.run(compare(True)) is None


def test_local_profile_inherits_production_gates():
    from stockpilot.rl.__main__ import load_config
    from stockpilot.rl.continual import validate

    root = Path(__file__).parents[1] / "training"
    local = load_config(root / "local.toml")
    full = load_config(root / "agent.toml")
    validate(local)
    assert local["gpus"] == 1 and local["teacher"] == ""
    assert 0 < local["cold_start_tasks"] < local["sft_tasks"]
    assert local["gate"] == full["gate"]
    assert local["cf"]["weight"] == full["cf"]["weight"] > 0
    assert local["cf"]["repeats"] >= 2
    with pytest.raises(ValueError):
        validate({**local, "eval_batch": -1})
    with pytest.raises(ValueError):
        validate({**local, "cold_start_tasks": -1})


def test_export_rejects_nonfinite_weights(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    from stockpilot.rl.continual import check_adapter

    (tmp_path / "adapter_config.json").write_text(encode({"peft_type": "LORA"}))
    weights = {"lora_A.weight": torch.ones(2, 1), "lora_B.weight": torch.full((1, 2), float("nan"))}
    save_file(weights, tmp_path / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="Nonfinite"):
        check_adapter(tmp_path)


def test_teacher_rejection_and_cumulative_selection_split():
    from stockpilot.rl.__main__ import load_config
    from stockpilot.rl.continual import Round, validate
    from stockpilot.rl.teacher import train_tasks, verified_teachers, warmup_tasks

    cfg = load_config(Path(__file__).parents[1] / "training/verify.toml")
    validate(cfg)
    cold, tasks = warmup_tasks(cfg), train_tasks(cfg, 0, 1)
    assert not set(cold).intersection(tasks)
    good, wrong, *_ = probes(cold[0])
    _, invalid, *_ = probes(tasks[0])
    targets, counts = verified_teachers(
        [cold[0], tasks[0]],
        {cold[0].key: [(wrong, 21), (good, 19)], tasks[0].key: [(invalid, 10)]},
    )
    assert targets == {cold[0].key: good}
    assert counts == {"generated": 3, "valid": 1, "rejected": 2, "verified_tasks": 1, "tokens": 50}
    current = Round(cfg, Path("."), 3, 4, {"adapter": None, "reward": asdict(Reward())})
    for group, split in ((current.selection_dev, "dev"), (current.benchmark, "eval")):
        assert {t.split for t in group} == {split}
        assert {t.version for t in group} == {1, 2, 3, 4}
        assert len(set(group)) == 4 * cfg[f"{split}_tasks"]
    assert all(t.version == 4 and t.split == "dev" for t in current.dev)


def test_event_metrics_do_not_count_early_exit_or_recheck_as_success():
    traces = []
    for index in range(3):
        task = Task("eval", 4, 144, index)
        env = Environment(task)
        early = ['{"tool":"finish","available":0,"shortage":0}']
        query = encode({"tool": "query", "sku": env.sku})
        prefix = [query] * env.events[0].turn
        recheck = ['{"tool":"replan"}', query, '{"tool":"policy"}']
        traces.append(execute(task, [[], prefix, prefix + recheck][index] + early))
    metrics = evaluate(traces, 4)
    assert metrics["tasks"] == metrics["new_tasks"] == 3
    assert metrics["solved"] == metrics["new_solved"] == metrics["recovery"] == 0
    assert metrics["events"]["stock"]["triggered"] == 0
    assert metrics["events"]["delay"]["triggered"] == 1
    assert metrics["events"]["policy"] == {
        "tasks": 1,
        "triggered": 1,
        "rechecked": 1,
        "feasible": 0,
        "solved": 0,
    }


def test_paired_trial_changes_one_axis_and_reserves_two_updates():
    from training.ablate import ARMS, profile

    cfg = profile(Path(__file__).parents[1] / "training/verify.toml")
    assert cfg["strict_budget"] and cfg["cf"]["match_budget"]
    assert cfg["batch"] == cfg["sft_batch"] == 1
    assert cfg["trial_tasks"] == cfg["sft_tasks"] + cfg["rl_tasks"] == 2
    assert not cfg["cold_start_tasks"] and not cfg["teacher"]
    axes = ("method", "routing", "evolution", "credit")
    assert ARMS["full"] == {} and len(ARMS) == 9
    for axis in axes:
        assert len({arm.get(axis, cfg[axis]) for arm in ARMS.values()}) == 3
    for name, arm in ARMS.items():
        assert len(arm) == (name != "full")
