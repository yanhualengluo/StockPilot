"""Single-device multi-turn sampling for the optional Qwen LoRA experiments."""

import asyncio

import torch
from transformers import GenerationConfig

from .credit import branch, decision_nodes, seed_for
from .dialogue import Response, action_text, observation_ids, prompt_ids
from .environment import Environment, Trace
from .routing import K


class StockLoop:
    def __init__(self, model, tokenizer, cfg):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        eos = model.generation_config.eos_token_id
        self.stop = {eos} if isinstance(eos, int) else set(eos)
        self.options = GenerationConfig(
            do_sample=True,
            top_p=1.0,
            top_k=0,
            temperature=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos,
            max_new_tokens=cfg["action_tokens"],
            use_cache=True,
        )

    @torch.no_grad()
    def sample(self, contexts, *, measure=True):
        encoded = self.tokenizer.pad({"input_ids": contexts}, padding=True, return_tensors="pt")
        inputs = encoded.to(self.model.device)
        entropies = []

        def entropy(ids, scores):
            probs = scores.float().softmax(-1)
            entropies.append(-torch.special.xlogy(probs, probs).sum(-1))
            return scores

        generated = self.model.generate(
            **inputs,
            generation_config=self.options,
            use_model_defaults=False,
            logits_processor=[entropy] if measure else None,
        )
        samples = generated[:, inputs.input_ids.shape[1] :].tolist()
        values = torch.stack(entropies, dim=1).tolist() if measure else [[] for _ in samples]
        result = []
        for ids, h in zip(samples, values, strict=True):
            stop = next((j + 1 for j, token in enumerate(ids) if token in self.stop), len(ids))
            result.append((ids[:stop], h[:stop]))
        return result

    def observe(self, obs, tokens):
        return observation_ids(self.tokenizer, obs, tokens[-1] == self.tokenizer.eos_token_id)

    def group(self, task, seed):
        torch.manual_seed(seed)
        self.model.eval()
        envs = [Environment(task) for _ in range(K)]
        prompt = list(prompt_ids(self.tokenizer, envs[0]))
        rows = [
            {
                "prompt": prompt,
                "trace": Trace(task, [], []),
                "response": Response(),
                "steps": [],
                "entropy": [],
            }
            for _ in envs
        ]
        while active := [i for i, env in enumerate(envs) if not env.done]:
            outputs = self.sample([prompt + rows[i]["response"].ids for i in active])
            for i, (tokens, h) in zip(active, outputs, strict=True):
                env, row = envs[i], rows[i]
                state = env.snapshot()
                raw = action_text(self.tokenizer, tokens)
                obs = env.step(raw)
                response, trace = row["response"], row["trace"]
                suffix = [] if env.done else self.observe(obs, tokens)
                response.append(tokens, suffix)
                row["entropy"].extend(h + [0.0] * len(suffix))
                trace.entropy.extend(h)
                trace.actions.append(raw)
                trace.observations.append(obs)
                row["steps"].append(
                    {"state": state, "raw": raw, "tokens": tokens, "span": response.spans[-1]}
                )
        return rows

    def forks(self, row, rule, seed):
        opts = self.cfg["cf"]
        used = 0

        async def draw(context, draw_seed):
            nonlocal used
            torch.manual_seed(draw_seed)
            ((tokens, _),) = self.sample([context], measure=False)
            used += len(tokens)
            return action_text(self.tokenizer, tokens), tokens

        credit = []
        for i in decision_nodes(row["steps"], row["entropy"], opts):
            step = row["steps"][i]
            first, end = step["span"]
            delta = asyncio.run(
                branch(
                    row["trace"].task,
                    step,
                    row["prompt"] + row["response"].ids[:first],
                    draw,
                    self.observe,
                    rule,
                    opts,
                    seed_for(seed, i),
                    governed=self.cfg["evolution"] == "governed",
                )
            )
            if delta is not None:
                credit.append((first, end, delta))
        return credit, used
