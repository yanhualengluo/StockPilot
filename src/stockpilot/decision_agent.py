"""Read-only StockPilot planning policy. Existing approvals and WMS writes stay in the graph."""

from copy import copy
from dataclasses import dataclass

from .rl.credit import seed_for
from .rl.dialogue import action_text, observation_ids, prompt_ids
from .rl.environment import Environment, Trace, parse
from .rl.rewards import cost


@dataclass(frozen=True)
class Recommendation:
    available: int | None
    shortage: int | None
    allocations: dict[str, int]
    submitted: bool


def needs_planning(task, original):
    """Escalate splits, disruptions and late routes. Never override a blocked approval."""
    if original is not None and not original.submitted:
        return False
    if task.version >= 3:
        return True
    if original is None:
        raise ValueError("The existing workflow must handle the inventory or single-source request first")
    if task.version == 1 or len(original.allocations) != 1:
        return False
    env = Environment(task)
    source = next(iter(original.allocations))
    return source in env.state.stocks and env.state.stocks[source].days > env.deadline


def decide(task, original, planner):
    """Return a proposal and, for escalated requests, the complete decision evidence."""
    if not needs_planning(task, original):
        return original, None
    trace = planner(task)
    if trace.task != task:
        raise ValueError("Policy answered a different task")
    env = trace.replay()
    answer = env.state.answer or {}
    submitted = env.state.answer is not None and env.feasible()
    return Recommendation(
        answer.get("available"), answer.get("shortage"), dict(env.state.plan) if submitted else {}, submitted
    ), trace


def can_compare(env, raw):
    s = env.state
    return (
        env.task.plan_first
        and s.queried
        and s.checked
        and not s.stale
        and s.proposal is None
        and not s.plan
        and parse(raw).get("tool") == "plan"
    )


def choose_plan(env, actions):
    """Select an intact policy sample using only the current quote and validation.

    Never step the real clock, inspect future events or synthesize a replacement.
    An entirely invalid slate leaves the first sample for normal tool feedback.
    """
    if not actions or not can_compare(env, actions[0]):
        raise ValueError("Expected a plan at a freshly checked decision")
    preview = copy(env)
    preview.events = ()
    best, price = 0, None
    for index, raw in enumerate(actions):
        action = parse(raw)
        if action.get("tool") != "plan":
            continue
        preview.state = env.snapshot()
        if not preview._execute(action).get("plan_accepted"):
            continue
        # The single-source contract requests feasibility only.
        current = cost(env, action["allocations"]) if "efficiency" in env.contract.rewards else 0
        if price is None or current < price:
            best, price = index, current
    return best


def run_policy(llm, adapter, tasks, params, *, plan_candidates=1, seed=0):
    if type(plan_candidates) is not int or plan_candidates < 1 or params.n != 1:
        raise ValueError("Use one primary action and a positive plan candidate count")
    tokenizer = llm.get_tokenizer()
    worlds = [Environment(t) for t in tasks]
    traces = [Trace(t, [], []) for t in tasks]
    contexts = [list(prompt_ids(tokenizer, env)) for env in worlds]
    generated = 0

    def decode(output):
        nonlocal generated
        items = []
        for sample in output.outputs:
            ids = list(sample.token_ids)
            if not ids:
                raise ValueError("Missing action tokens")
            generated += len(ids)
            items.append((action_text(tokenizer, ids), ids))
        return items

    while live := [i for i, env in enumerate(worlds) if not env.done]:
        outputs = llm.generate(
            [{"prompt_token_ids": contexts[i]} for i in live], params, lora_request=adapter, use_tqdm=False
        )

        proposals = {i: decode(output) for i, output in zip(live, outputs, strict=True)}
        if plan_candidates > 1:
            from vllm import SamplingParams

            indices = [i for i in live if can_compare(worlds[i], proposals[i][0][0])]
            if indices:
                samples = llm.generate(
                    [{"prompt_token_ids": contexts[i]} for i in indices],
                    [
                        SamplingParams(
                            n=plan_candidates - 1,
                            temperature=1.0,
                            top_p=1.0,
                            top_k=-1,
                            max_tokens=params.max_tokens,
                            seed=seed_for(seed, tasks[i].key, worlds[i].state.turn, "proposals"),
                        )
                        for i in indices
                    ],
                    lora_request=adapter,
                    use_tqdm=False,
                )
                for i, output in zip(indices, samples, strict=True):
                    proposals[i].extend(decode(output))
                    if len(proposals[i]) != plan_candidates:
                        raise ValueError("Incomplete plan sampling budget")
        for i in live:
            choices = proposals[i]
            selected = choose_plan(worlds[i], [s for s, _ in choices]) if len(choices) > 1 else 0
            raw, ids = choices[selected]
            observation = worlds[i].step(raw)
            traces[i].actions.append(raw)
            traces[i].observations.append(observation)
            if not worlds[i].done:
                contexts[i].extend(ids)
                contexts[i].extend(observation_ids(tokenizer, observation, ids[-1] == tokenizer.eos_token_id))
    return traces, generated
