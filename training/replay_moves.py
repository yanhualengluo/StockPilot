"""Reproduce the feedback and supervised heads on CPU from a frozen Qwen proposal log."""

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import Trace
from stockpilot.rl.move_rollout import Episode
from stockpilot.rl.move_train import correction_targets, terminal_step, update
from stockpilot.rl.moves import AllocationPolicy, MovePolicy, ValuePolicy, options
from stockpilot.rl.routing import K
from stockpilot.synthesis.export import digest
from training.learn_moves import prepare_value


def replay_batch(records, model, generator):
    """Resample in the rollout engine's turn-major order, including constant-reward groups."""
    rows, draws = [], []
    for rec in records:
        trace = Trace.load(rec["trace"])
        env = trace.replay()
        if trace.task.split != "train" or trace.task.spec:
            raise ValueError("Unexpected task in terminal log")
        row = Episode(trace, proposals=rec["proposals"])
        rows.append(row)
        previous = -1
        for (turn, raw, index, count), logged in zip(row.proposals, rec["logp"], strict=True):
            if not previous < turn < len(trace.actions):
                raise ValueError("Invalid proposal order")
            previous = turn
            prefix = Trace(trace.task, trace.actions[:turn], trace.observations[:turn])
            m = options(prefix, raw, env.target, env.deadline, env.contract.constraints)
            if m is None or len(m.quantities) != count or m.action(index) != trace.actions[turn]:
                raise ValueError("Wrong policy action")
            row.decisions.append((m, index, logged))
            draws.append((turn, m, index, logged))
    with torch.no_grad():
        for _, m, index, logged in sorted(draws, key=lambda x: x[0]):
            lp = model.log_probs(m)
            sampled = torch.multinomial(lp.exp(), 1, generator=generator).item()
            if sampled != index or lp[index].item() != logged:
                raise ValueError("Sampling or likelihood drift")
    return rows


def compare_weights(root, tag, model):
    expected = torch.load(root / f"{tag}.pt", weights_only=True, map_location="cpu")
    actual = model.state_dict()
    if actual.keys() != expected.keys() or any(not torch.equal(v, expected[k]) for k, v in actual.items()):
        raise ValueError(f"Different parameters for {root.name}/{tag}")


def prepare_heads(args, seed, terminal):
    root = args.run / str(seed)
    if terminal:
        initial = AllocationPolicy()
        compare_weights(root, "keep", initial)
        return {"rl": initial, "bc": AllocationPolicy()}
    with TemporaryDirectory() as temp:
        args.output = Path(temp)
        prepare_value(args, seed)
        work = args.output / str(seed)
        for file in ("local.jsonl", "uniform.jsonl", "pretraining.json"):
            if digest(work / file) != digest(root / file):
                raise ValueError(f"Different feedback or training statistics in {file}")
        models = {}
        for name in ("local", "bc", "continued", "keep", "uniform"):
            head = MovePolicy() if name == "continued" else ValuePolicy()
            head.load_state_dict(torch.load(work / f"{name}.pt", map_location="cpu", weights_only=True))
            if name in ("local", "uniform", "keep"):
                compare_weights(root, name, head)
            if name in ("local", "bc", "continued"):
                models["rl" if name == "local" else name] = head
    return models


def reproduce(args, setup, seed):
    terminal = setup["method"] == "terminal"
    root = args.run / str(seed)
    models = prepare_heads(args, seed, terminal)
    ref = copy.deepcopy(models["rl"]).requires_grad_(False)
    opts = {
        k: torch.optim.AdamW(m.parameters(), lr=setup["terminal_lr"], weight_decay=0 if terminal else 0.01)
        for k, m in models.items()
    }
    generator = torch.Generator().manual_seed(seed_for(seed, "sample-edits"))
    records = [json.loads(line) for line in (root / "train.jsonl").read_text().splitlines()]
    if [r["trace"]["task"] for r in records] != [task for task in setup["tasks"] for _ in range(K)]:
        raise ValueError("Missing or reordered terminal tasks")
    batch = setup["terminal_batch"] * K
    for i in range(0, len(records), batch):
        episodes = replay_batch(records[i : i + batch], models["rl"], generator)
        terminal_step(
            models["rl"], ref, opts["rl"], episodes, beta=setup.get("kl", 0.01), outcome_only=terminal
        )
        targets = correction_targets(episodes)
        for name in models.keys() - {"rl"}:
            update(opts[name], [-models[name].log_probs(m)[j] for m, j in targets])
    for name, head in models.items():
        compare_weights(root, name, head)
    print(f"{seed} verified {len(records)} terminal rollouts and all policy weights", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seed", type=int, help="Replay only this training seed")
    args = parser.parse_args()
    torch.set_num_threads(1)
    setup = json.loads((args.run / "setup.json").read_text())
    if setup["method"] not in ("terminal", "value") or setup["group_size"] != K:
        parser.error("Expected a terminal or feedback-policy run")
    if setup["method"] == "value":
        if not args.bank or not args.adapter:
            parser.error("Feedback policies require --bank and --adapter")
        if json.loads((args.bank / "bank.json").read_text()) != setup["bank"]:
            parser.error("Incompatible proposal bank")
    args.model = Path(setup["bank"]["model"])
    receipt = json.loads((args.run / "complete.json").read_text())
    for filename, fingerprint in receipt.items():
        if digest(args.run / filename) != fingerprint:
            raise ValueError(f"Modified artifact {filename}")
    for seed in setup["seeds"] if args.seed is None else [args.seed]:
        if seed not in setup["seeds"]:
            parser.error("Unknown training seed")
        reproduce(args, setup, seed)


if __name__ == "__main__":
    main()
