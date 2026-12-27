"""Export greedy actions for the finite, customer-confirmed after-sales state space."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from stockpilot.care.simulation import ACTIONS, LIMIT, Episode, Task

if __package__:
    from .care_grpo import Adapter, Features, batch
else:
    from care_grpo import Adapter, Features, batch


@torch.no_grad()
def export(base, checkpoint, output, cache):
    model = Features(base)
    policy = Adapter(model.weights)
    policy.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    policy.eval()
    # Only observable facts enter a key. No order, label or expert action is used.
    fields = product((False, True), (1, 2), (1, 2, 4), (0, 1, 2), (False, True), (0, 1, 2), ("柜体", "书桌"))
    episodes = [Episode(Task(False, *args)) for args in fields]
    choices = {}
    for _ in range(LIMIT):
        active = [e for e in episodes if not e.done]
        if not active:
            break
        states = {e.observe(): e for e in active}
        x, mask = batch(model, list(states.values()))
        decisions = policy(x, mask).argmax(-1).tolist()
        choices.update(zip(states, decisions, strict=True))
        for e in active:
            e.step(choices[e.observe()])
    if not all(e.done for e in episodes):
        raise RuntimeError("未完成策略导出")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    ordered = sorted(choices)
    x = model(ordered)
    # Never publish this file. The public package only carries action names.
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        sha256=digest,
        states=ordered,
        hidden=x.numpy(),
        base=(x @ policy.base.T).numpy(),
        a=policy.a.weight.numpy(),
        b=policy.b.weight.numpy(),
    )
    output.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint.stem,
                "sha256": digest,
                "actions": {key: ACTIONS[choices[key]] for key in ordered},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print(checkpoint.stem, len(ordered), "observable states")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=".runtime/qwen-base")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=".runtime/care-rl.npz")
    parser.add_argument("--output", type=Path, default="src/stockpilot/care/care_actions.json")
    export(**vars(parser.parse_args()))
