"""Build matched native and feedback-guided planner continuations from a StockPilot rollout bank."""

import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from ..rl.continual import save
from ..rl.credit import seed_for
from ..rl.environment import Environment, Trace, parse, scenario_task
from ..rl.rewards import Reward, expert, plan_efficiency, verify
from ..rl.sft import training_tokens
from .evolution import arithmetic_features
from .export import digest, lines, write
from .planner import PROTOCOL, recover, require_task, validate_expert


def read_bank(bank, adapter):
    stamp = json.loads((bank / "bank.json").read_text())
    if (
        stamp["traces"] != digest(bank / "train.jsonl")
        or stamp["adapter"] != digest(adapter / "adapter_model.safetensors")
        or stamp["config"] != digest(adapter / "adapter_config.json")
    ):
        raise ValueError("Rollout bank or parent changed")
    records = [Trace.load(x) for x in lines(bank / "train.jsonl")]
    ids = {scenario_task({}, "train", v, stamp["seed"], i) for v in (2, 3, 4) for i in range(stamp["count"])}
    if not records or len(records) != len(ids) or {r.task for r in records} != ids:
        raise ValueError("Expected complete, distinct training tasks from learn_moves.collect")
    return stamp, records


def load_terminal(path, parent):
    """Only use a completed policy trained on the same SFT parent as the rollout bank."""
    import torch

    from ..rl.moves import AllocationPolicy

    run = path.parent.parent
    setup = json.loads((run / "setup.json").read_text())
    receipt = json.loads((run / "complete.json").read_text())
    if (
        setup["method"] != "terminal"
        or path.name != "rl.pt"
        or path.parent.name not in {str(seed) for seed in setup["seeds"]}
        or receipt.get(str(path.relative_to(run))) != digest(path)
        or setup["bank"]["adapter"] != digest(parent / "adapter_model.safetensors")
        or setup["bank"]["config"] != digest(parent / "adapter_config.json")
    ):
        raise ValueError("Unverified terminal policy or incompatible parent")
    head = AllocationPolicy()
    head.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not torch.isfinite(head.weights).all():
        raise ValueError("Invalid allocation weights")
    return head.eval()


def plan_issue(env, action):
    """Compare local decisions without advancing the source snapshot."""
    state = env.snapshot()
    try:
        obs = env.step(action)
        if not obs.get("plan_accepted"):
            return obs["error"]
        if "efficiency" in env.contract.rewards:
            efficiency = plan_efficiency(env, parse(action)["allocations"])
            if efficiency < env.contract.min_efficiency:
                return "efficiency"
        return ""
    finally:
        env.restore(state)


def residual_feedback(records, policy):
    """Remove locally resolved plan mistakes only. This is not an episode success label."""
    from ..rl.moves import options

    records = list(records)
    skipped, residual = [], {}
    for trace in records:
        if trace.task.split != "train" or trace.task.spec:
            raise ValueError("Terminal feedback must be native training-only")
        if verify(trace.replay()).success:
            continue
        # Inspect the first eligible proposal on the final revision. A pre-event
        # acceptance provides no information about post-reset feasibility.
        env = Environment(trace.task)
        for i, raw in enumerate(trace.actions):
            if any(event.turn > env.state.turn for event in env.events):
                env.step(raw)
                continue
            moves = options(
                Trace(trace.task, trace.actions[:i], trace.observations[:i]),
                raw,
                env.target,
                env.deadline,
                env.contract.constraints,
            )
            if not moves:
                env.step(raw)
                continue

            choice = policy.choose(moves)
            error = plan_issue(env, moves.action(choice))
            if error:
                residual[trace.task.key] = error
            elif choice and plan_issue(env, raw):
                skipped.append(trace.task.key)
            break
    excluded = set(skipped)
    return [t for t in records if t.task.key not in excluded], skipped, residual


def failure_pool(records, residual=None):
    """Count one error per failed world. Ignore obsolete plans before a disruptive event."""
    failed, counts = [], Counter()
    seen = set()
    for trace in records:
        t = trace.task
        require_task(t, "basic")
        if t.split != "train" or t.key in seen:
            raise ValueError("Duplicate or non-training feedback")
        seen.add(t.key)
        verdict = verify(trace.replay())
        if verdict.success:
            continue
        target = expert(t)
        pos = max((i + 1 for i, o in enumerate(trace.observations) if "event" in o), default=0)
        error = next((o["error"] for o in trace.observations[pos:] if o.get("error")), verdict.violations[0])
        context = None
        repair = recover(target, trace, after_reset=t.version == 4) if t.plan_first else None
        if repair:
            _, index = repair
            error = trace.observations[index]["error"]
            context = {
                "index": index,
                "failure": asdict(trace),
                "error": error,
                "after_reset": t.version == 4,
            }
        # A local cost failure may differ from the observed rejection.
        # Preserve the real rejection inside context. Only the mining label changes.
        if residual:
            error = residual.get(t.key, error)
        counts[error] += 1
        failed.append((target, error, context))
    return failed, counts


def stratum(trace, tokenizer):
    event = next((o["event"] for o in trace.observations if "event" in o), {})
    size = sum(len(tokenizer.encode(a, add_special_tokens=False)) + 1 for a in trace.actions)
    # Qwen digit lengths can cancel (e.g. a three-digit inventory and zero gap).
    # Do not silently replace a no-transfer request with a positive shortage.
    zero = Environment(trace.task).destination.shortage == 0
    return trace.task.version, zero, event.get("kind"), event.get("turn"), len(trace.actions), size


def match(native, feedback, tokenizer, seed, max_fraction=0.75, *, residual=None):
    """Preserve native slot order, stage, event kind/turn, trajectory length and supervision budget."""
    if not 0 < max_fraction < 1:
        raise ValueError("Keep a positive native replay share")
    rng = random.Random(seed)
    feedback = list(feedback)
    failed, counts = failure_pool(feedback, residual)
    if not failed:
        raise ValueError("No verified failures in bank")
    slots = defaultdict(list)
    seen = {r.task.key for r in feedback}
    for i, t in enumerate(native):
        if t.task.split != "train" or t.task.key in seen or t != expert(t.task):
            raise ValueError("Expected independent canonical native training demonstrations")
        require_task(t.task, "basic")
        seen.add(t.task.key)
        slots[stratum(t, tokenizer)].append(i)
    for indices in slots.values():
        rng.shuffle(indices)
    mixed = list(native)
    origins = ["native"] * len(native)
    limit = {v: int(n * max_fraction) for v, n in Counter(t.task.version for t in native).items()}
    contexts = {}

    def select(t, kind, context):
        v = t.task.version
        if limit.get(v) and (possible := slots.get(stratum(t, tokenizer))):
            i = possible.pop()
            mixed[i], origins[i] = t, kind
            limit[v] -= 1
            if context:
                contexts[t.task.key] = context

    rng.shuffle(failed)
    # Conserving RL edits cannot fix an incorrect total. Prefer those examples,
    # then re-playable recovery and uncommon errors over repeated easy negatives.
    failed.sort(
        key=lambda x: (
            x[1] != "inventory_calculation_mismatch",
            x[2] is None and x[1] != "efficiency",
            counts[x[1]],
        )
    )
    for row in failed:
        select(*row)
    arithmetic = Counter(
        arithmetic_features(Environment(t.task).destination)
        for t, error, _ in failed
        if error == "inventory_calculation_mismatch"
    )
    # Mine new numerical neighbours only from train. Retain at least 75% of the
    # native examples in the basic stages unless real failures already filled them.
    if arithmetic:
        for v in (1, 2):
            n = sum(t.task.version == v for t in native)
            left = min(
                limit.get(v, 0),
                max(
                    0,
                    n // 4
                    - sum(o != "native" and t.task.version == v for t, o in zip(mixed, origins, strict=True)),
                ),
            )
            pool = []
            for i in range(12 * n):
                task = scenario_task({}, "train", v, seed_for(seed, "arithmetic"), i)
                if task.key in seen:
                    continue
                features = arithmetic_features(Environment(task).destination)
                if arithmetic[features]:
                    pool.append((arithmetic[features], task))
            rng.shuffle(pool)
            for _, task in sorted(pool, key=lambda p: -p[0]):
                if not left:
                    break
                before = limit[v]
                select(expert(task), "arithmetic_neighbor", None)
                left -= before - limit[v]
    if not any(name not in ("native", "arithmetic_neighbor") for name in origins):
        raise ValueError("No failures matched the native budget")
    return mixed, contexts, origins, counts


def build(
    bank: Path,
    adapter: Path,
    output: Path,
    seed: int,
    per_skill: int,
    max_fraction: float,
    *,
    terminal_policy: Path | None = None,
):
    from transformers import AutoTokenizer

    if per_skill < 4:
        raise ValueError("At least four examples per stage required")
    adapter = adapter.resolve()
    stamp, feedback = read_bank(bank, adapter)
    model = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    if Path(stamp["model"]).resolve() != Path(model).resolve():
        raise ValueError("Model mismatch")
    screening = {}
    residual = {}
    if terminal_policy is not None:
        head = load_terminal(terminal_policy, adapter)
        feedback, skipped, residual = residual_feedback(feedback, head)
        screening = {
            "terminal_policy": digest(terminal_policy),
            "locally_resolved": skipped,
            "residual": residual,
        }
    tok = AutoTokenizer.from_pretrained(model)
    native = [
        expert(scenario_task({}, "train", v, seed_for(seed, "native"), i))
        for i in range(per_skill)
        for v in range(1, 5)
    ]
    mixed, contexts, origins, counts = match(native, feedback, tok, seed, max_fraction, residual=residual)
    if not contexts:
        raise ValueError("No eligible verified recovery contexts")
    output.mkdir(parents=True, exist_ok=False)
    summary = {
        "seed": seed,
        "per_skill": per_skill,
        "max_fraction": max_fraction,
        "errors": counts,
        "selected": Counter(origins),
        "bank": digest(bank / "bank.json"),
        "arms": {},
        **screening,
    }
    scout = {
        "adapter": str(adapter),
        "sha256": stamp["adapter"],
        "traces": stamp["traces"],
        "generated_tokens": stamp["tokens"],
    }
    budgets = []
    for arm, rows, errors in (("native", native, {}), ("targeted", mixed, contexts)):
        directory = output / arm
        directory.mkdir()
        inputs = 0
        lengths = []
        for t in rows:
            validate_expert(t, "basic")
            ids, labels = training_tokens(tok, t, errors.get(t.task.key), action_limit=96)
            inputs += len(ids)
            lengths.append(sum(x != -100 for x in labels))
        budgets.append(lengths)
        if budgets[0] != lengths:
            raise ValueError("Changed per-slot supervised token budget")
        write(directory / "experts.jsonl", map(asdict, rows))
        write(directory / "recovery_contexts.jsonl", errors.values())
        write(
            directory / "sources.jsonl",
            (
                {
                    "id": t.task.key,
                    "slot": i,
                    "comparison": native[i].task.key,
                    "origin": origins[i] if errors else "native",
                    "tokens": lengths[i],
                }
                for i, t in enumerate(rows)
            ),
        )
        files = {p.name: digest(p) for p in directory.glob("*.jsonl")}
        info = {
            "count": len(rows),
            "recoveries": len(errors),
            "action_tokens": sum(lengths),
            "input_tokens": inputs,
        }
        save(
            directory / "manifest.json",
            dict(
                protocol=PROTOCOL,
                prompt="basic",
                files=files,
                scout=scout,
                paired_order=True,
                **info,
                **(
                    {"terminal_policy": screening["terminal_policy"]}
                    if screening and arm == "targeted"
                    else {}
                ),
            ),
        )
        summary["arms"][arm] = dict(**info, manifest=digest(directory / "manifest.json"))
    save(output / "parent.json", {"accepted": {"adapter": str(adapter), "reward": asdict(Reward())}})
    save(output / "comparison.json", summary)
    return summary
