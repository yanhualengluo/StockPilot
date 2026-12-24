"""StockPilot planner release contract and context-only repair examples."""

import json
from pathlib import Path

from ..rl.environment import PLANNER_PROTOCOL as PROTOCOL
from ..rl.environment import Environment, Trace, execute, parse, scenario_task
from ..rl.rewards import verified_target, verify
from .export import digest, lines
from .graph import synthesize
from .quality import check


def bind_release(cfg, directory, *, legacy=False):
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    protocol = manifest.get("protocol", "extended")
    if protocol == PROTOCOL:
        if legacy or not cfg.get("plan_first", True) or cfg.get("prompt", "basic") != manifest["prompt"]:
            raise ValueError("Incompatible planner configuration or prompt")
    elif protocol != "extended" or not legacy:
        raise ValueError("Expected a planner release. Only use --legacy-tools for extended scenarios.")
    if not {"grpo.parquet", "dev.parquet", "evaluation.parquet"} <= manifest["files"].keys():
        raise ValueError("Online training needs a full task release")
    cfg.update(
        data=str(directory.resolve()),
        manifest=digest(path),
        data_protocol=protocol,
        plan_first=protocol == PROTOCOL,
    )


def require_task(task, prompt):
    expected = scenario_task(
        {"plan_first": True, "prompt": prompt}, task.split, task.version, task.seed, task.index
    )
    if task != expected:
        raise ValueError(f"Incompatible planner task {task.key}")


def validate_expert(trace, prompt):
    require_task(trace.task, prompt)
    env = Environment(trace.task)
    for raw in trace.actions:
        action = parse(raw)
        if not action or next(iter(action)) != "tool":
            raise ValueError("Planner actions must predict tool first")
        env.step(raw)
    if (
        verified_target(trace.task, [trace]) is None
        or not check(synthesize(trace.task, guided=False), trace)["hard_pass"]
    ):
        raise ValueError(f"Invalid planner demonstration {trace.task.key}")


def recover(clean, failed, *, after_reset=False):
    """Replay a real rejection after an identical prefix or verified same-turn reset.

    Keep every correct target. Never reuse a rejection across a timed event,
    transplant it to another inventory, or train on the rejected action.
    """
    if clean.task != failed.task or clean.task.split != "train" or not clean.task.plan_first:
        raise ValueError("Expected the same training planner task")
    if verify(failed.replay()).success or verified_target(clean.task, [clean]) is None:
        raise ValueError("Expected a verified target and an actual failure")
    start = 0
    if after_reset:
        # SFT only. The pre-event histories may differ. The reset must occur at
        # the same turn and clear all drafts before identical new observations.
        if clean.task.version != 4:
            return None
        reset = [i for i, obs in enumerate(clean.observations) if obs.get("reset")]
        if len(reset) != 1:
            return None
        start = reset[0]
        if failed.observations[start : start + 1] != [{"reset": True}]:
            return None
        if failed.observations[start - 1].get("event") != clean.observations[start - 1].get("event"):
            return None
    for i in range(start, len(failed.actions)):
        raw, obs = failed.actions[i], failed.observations[i]
        if i >= len(clean.actions):
            break
        if raw == clean.actions[i]:
            if obs != clean.observations[i]:
                break
            continue
        if (
            parse(raw).get("tool") != "plan"
            or parse(clean.actions[i]).get("tool") != "plan"
            or not obs.get("error")
            or "event" in obs
            or any("event" in o for o in clean.observations[i:])
        ):
            break
        actions = [*clean.actions[:i], raw, *clean.actions[i:]]
        if len(actions) > Environment(clean.task).contract.turns:
            break
        corrected = execute(clean.task, actions)
        result = verify(corrected.replay())
        if (
            result.success
            and result.rejections == 1
            and corrected.observations[i] == obs
            and corrected.observations[i + 1].get("plan_accepted")
            and corrected.observations[:i] + corrected.observations[i + 1 :] == clean.observations
        ):
            return corrected, i
        break
    return None


def release_examples(directory: Path, prompt: str, *, recovery=False):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("protocol") != PROTOCOL or manifest.get("prompt") != prompt:
        raise ValueError("Expected a matching stockpilot.plan.v1 release and prompt")

    def read(name):
        if digest(directory / name) != manifest["files"][name]:
            raise ValueError(f"Data digest mismatch for {name}")
        return lines(directory / name)

    experts = {}
    for item in read("experts.jsonl"):
        trace = Trace.load(item)
        validate_expert(trace, prompt)
        if trace.task.key in experts:
            raise ValueError("Duplicate demonstration")
        experts[trace.task.key] = trace
    if not experts:
        raise ValueError("No verified demonstrations")
    if "grpo.parquet" in manifest["files"]:
        from .export import release_tasks

        tasks = set(release_tasks(directory, "train", {t.task.version for t in experts.values()}))
        if any(t.task not in tasks for t in experts.values()):
            raise ValueError("Expert outside the release task partition")
    contexts = {}
    if recovery:
        for row in read("recovery_contexts.jsonl"):
            failed = Trace.load(row["failure"])
            key = failed.task.key
            if key in contexts or key not in experts:
                raise ValueError("Unexpected recovery context")
            pair = recover(experts[key], failed, after_reset=row.get("after_reset", False))
            if not pair or pair[1] != row["index"] or row["error"] != failed.observations[pair[1]]["error"]:
                raise ValueError("Unverifiable correction")
            contexts[key] = row
        if not contexts:
            raise ValueError("No eligible recovery contexts")
    return list(experts.values()), contexts
