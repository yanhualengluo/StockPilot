"""Single-proposal rollouts with exact-prefix sharing across policies and training branches."""

from dataclasses import dataclass, field

import torch

from .dialogue import action_text, observation_ids, prompt_ids
from .environment import Environment, Trace, encode
from .moves import options
from .routing import K


@dataclass
class Episode:
    trace: Trace
    tokens: int = 0
    edits: int = 0
    executed_tokens: int = 0
    decisions: list = field(default_factory=list)
    proposals: list = field(default_factory=list)


@torch.no_grad()
def run_ensemble(llm, adapter, tasks, params, policies, *, generators=None):
    """No voting. One model decode per live history, charged separately to every arm.

    Supplying per-policy training generators draws K independent on-policy rollouts.
    Only deterministic Qwen requests may be shared. Any edit changes the next prompt.
    """
    if params.n != 1 or params.temperature != 0 or not policies or not tasks:
        raise ValueError("Expected single deterministic proposals for nonempty tasks and policies")
    training = generators is not None
    if training and (set(generators) != set(policies) or any(t.split != "train" for t in tasks)):
        raise ValueError("Stochastic edits require train tasks and per-policy generators")
    if any(t.spec for t in tasks):
        raise ValueError("Unsupported observation contract")
    tok = llm.get_tokenizer()
    episodes = {
        name: [Episode(Trace(t, [], [])) for t in tasks for _ in range(K if training else 1)]
        for name in policies
    }
    live = []
    for name, rows in episodes.items():
        for row in rows:
            env = Environment(row.trace.task)
            live.append((name, row, env, tuple(prompt_ids(tok, env))))
    while live:
        prefixes = list(dict.fromkeys(context for _, _, _, context in live))
        outputs = llm.generate(
            [{"prompt_token_ids": list(context)} for context in prefixes],
            params,
            lora_request=adapter,
            use_tqdm=False,
        )
        table = {ctx: tuple(out.outputs[0].token_ids) for ctx, out in zip(prefixes, outputs, strict=True)}
        remaining = []
        choices, log_probs, feedback = {}, {}, {}
        for name, row, env, context in live:
            ids = table[context]
            if not ids or len(ids) > params.max_tokens:
                raise ValueError("Invalid proposal budget")
            row.tokens += len(ids)
            if context not in choices:
                raw = action_text(tok, ids)
                moves = options(row.trace, raw, env.target, env.deadline, env.contract.constraints)
                choices[context] = raw, moves
            raw, moves = choices[context]
            policy = policies[name]
            if moves is not None and policy is not None:
                key = (context, name)
                if key not in log_probs:
                    log_probs[key] = policy.log_probs(moves)
                lp = log_probs[key]
                if training:
                    choice = torch.multinomial(lp.exp(), 1, generator=generators[name]).item()
                    row.decisions.append((moves, choice, lp[choice].item()))
                else:
                    choice = lp.argmax().item()
                row.proposals.append((env.state.turn, raw, choice, len(lp)))
                if choice:
                    raw = moves.action(choice)
                    ids = tuple(tok.encode(raw, add_special_tokens=False)) + (tok.eos_token_id,)
                    if len(ids) > params.max_tokens:
                        raise ValueError("Edited action exceeds the same per-turn budget")
                    row.edits += 1
            row.executed_tokens += len(ids)
            obs = env.step(raw)
            row.trace.actions.append(raw)
            row.trace.observations.append(obs)
            if not env.done:
                # Observations may differ despite identical text histories (e.g. a disruption).
                key = (encode(obs), ids[-1] == tok.eos_token_id)
                if key not in feedback:
                    feedback[key] = tuple(observation_ids(tok, obs, key[1]))
                remaining.append((name, row, env, context + ids + feedback[key]))
        live = remaining
    return episodes
