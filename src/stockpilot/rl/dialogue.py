"""Shared Qwen chat serialization. All offsets are relative to the unpadded response."""

from dataclasses import dataclass, field

from .environment import Environment, encode


def prompt_ids(tokenizer, env):
    return tokenizer.apply_chat_template(
        env.messages(), tokenize=True, add_generation_prompt=True, enable_thinking=False
    )


def action_text(tokenizer, tokens):
    # Decoding omits EOS and PAD. Contexts retain the original token IDs.
    ended = tokens[-1] in (tokenizer.eos_token_id, tokenizer.pad_token_id)
    return tokenizer.decode(tokens[:-1] if ended else tokens, skip_special_tokens=False)


def observation_ids(tokenizer, observation, ended):
    suffix = "\n" if ended else tokenizer.eos_token + "\n"
    suffix += tokenizer.apply_chat_template(
        [{"role": "tool", "content": encode(observation)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer.encode(suffix, add_special_tokens=False)


def trim_padding(ids, stop_ids):
    end = next((i for i, token in enumerate(ids) if token in stop_ids), len(ids))
    return ids[: end + 1]


def record_turn(tokenizer, env, trace, context, tokens):
    raw = action_text(tokenizer, tokens)
    obs = env.step(raw)
    trace.actions.append(raw)
    trace.observations.append(obs)
    if not env.done:
        context.extend(tokens)
        context.extend(observation_ids(tokenizer, obs, tokens[-1] == tokenizer.eos_token_id))


@dataclass
class Response:
    ids: list[int] = field(default_factory=list)
    mask: list[int] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)

    def append(self, tokens, observation=()):
        if not tokens:
            raise ValueError("Empty action")
        self.spans.append((len(self.ids), len(self.ids) + len(tokens)))
        self.ids.extend(tokens)
        self.mask.extend([1] * len(tokens))
        self.ids.extend(observation)
        self.mask.extend([0] * len(observation))


def decision_prefix(tokenizer, trace, index):
    """Rebuild the deployed actor's non-thinking turn boundaries for a decision."""
    if not 0 <= index <= len(trace.actions):
        raise ValueError("Invalid decision index")
    env = Environment(trace.task)
    ids = list(prompt_ids(tokenizer, env))
    for action, obs in zip(trace.actions[:index], trace.observations[:index], strict=True):
        if encode(env.step(action)) != encode(obs) or env.done:
            raise ValueError("Invalid decision history")
        ids.extend(tokenizer.encode(action, add_special_tokens=False))
        ids.append(tokenizer.eos_token_id)
        ids.extend(observation_ids(tokenizer, obs, True))
    return ids


def supervised(tokenizer, trace, *, context_only=()):
    env = Environment(trace.task)
    prompt = list(prompt_ids(tokenizer, env))
    response = Response()
    trace.replay()
    for action, obs in zip(trace.actions, trace.observations, strict=True):
        tokens = tokenizer.encode(action, add_special_tokens=False) + [tokenizer.eos_token_id]
        env.step(action)
        response.append(tokens, () if env.done else observation_ids(tokenizer, obs, True))
    for index in context_only:
        start, stop = response.spans[index]
        response.mask[start:stop] = [0] * (stop - start)
    return (
        prompt + response.ids,
        [-100] * len(prompt) + [t if m else -100 for t, m in zip(response.ids, response.mask, strict=True)],
    )
