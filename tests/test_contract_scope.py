from dataclasses import asdict, replace
from pathlib import Path

import pytest

from stockpilot.rl.__main__ import load_config
from stockpilot.rl.branch_train import quote_scores, ready
from stockpilot.rl.environment import Environment, contract, encode, execute, scenario_task
from stockpilot.rl.rewards import Reward, expert
from stockpilot.rl.routing import K
from stockpilot.rl.teacher import train_tasks
from training.check_scope import assess, public_key, training_scope


def test_scope_ignores_identity_and_format_but_distinguishes_public_rules():
    current = contract(3, True)
    tools = {k: v[::-1] for k, v in reversed(current.tools.items())}
    renamed = replace(current, version=17, skill="新名称", tools=tools, rewards=(), min_efficiency=0.99)
    assert public_key(renamed) == public_key(current)
    for field in ("terminal", "constraints", "workflow"):
        assert public_key(replace(current, **{field: "变更规则"})) != public_key(current)
        assert public_key(replace(current, **{field: ""})) is None
    assert public_key(replace(current, turns=current.turns + 1)) != public_key(current)
    assert public_key(replace(current, tools={**tools, "approval": ()})) != public_key(current)
    assert public_key(None) is None


def test_scope_follows_effective_updates_only(tmp_path):
    cfg = load_config(Path("training/refine.toml"))
    tasks = train_tasks(cfg, 3, 4)[:2]
    assert tasks[0].version != tasks[1].version
    job = {"mode": "rl", "config": cfg, "rows": list(map(asdict, tasks))}
    records = []
    for t in tasks:
        env = Environment(t)
        prefix = []
        demo = expert(t)
        for raw in demo.actions:
            if ready(env):
                break
            prefix.append([raw, env.step(raw)])
        actions = [demo.actions[len(prefix)]] * K
        if t == tasks[0]:
            actions[-1] = "{}"
        records.append(
            {
                "key": t.key,
                "prefix": prefix,
                "actions": actions,
                "scores": quote_scores(env, actions),
                "remaining": env.contract.turns - env.state.turn,
            }
        )
    records[0]["grad_norm"] = 0.25
    groups = tmp_path / "groups.jsonl"
    groups.write_text("\n".join(map(encode, records)))
    metrics = {"updates": 1, "excluded": {tasks[1].key: "no_signal"}}
    assert training_scope(job, groups, metrics) == [public_key(Environment(tasks[0]).contract)]
    with pytest.raises(ValueError, match="count mismatch"):
        training_scope(job, groups, {**metrics, "excluded": {}})
    job["rows"][0]["split"] = "dev"
    with pytest.raises(ValueError, match="training partition"):
        training_scope(job, groups, metrics)


def test_scope_rejects_posthoc_switches_and_ties():
    cfg = load_config(Path("training/refine.toml"))
    job = {"config": cfg, "reward": asdict(Reward())}
    tasks = [scenario_task(cfg, "dev", v, 7, 0) for v in range(1, 5)]
    parent = [execute(t, ["not json"] * Environment(t).contract.turns) for t in tasks]
    task = parent[-1].task
    failed = execute(task, ["{}"] * Environment(task).contract.turns)
    candidate = parent[:-1] + [failed]
    traces = {"parent": parent, "candidate": candidate, "scoped": parent}
    with pytest.raises(ValueError, match="routing mismatch"):
        assess(traces, [False] * 3 + [True], job)
    result = assess(traces, [False] * 4, job)
    assert not result["eligible_for_blind"] and not result["checks"]["net_gain"]
    assert result["paired"]["candidate"]["fallback"]["tasks"] == 4
    assert result["paired"]["scoped"]["covered"]["tasks"] == 0
