"""Single-GPU P0. Frozen SFT agent with one trainable allocation policy."""

import argparse
import copy
import os
import sys
from dataclasses import asdict
from pathlib import Path

import torch

from stockpilot.rl.continual import check_adapter, save
from stockpilot.rl.credit import seed_for
from stockpilot.rl.environment import encode
from stockpilot.rl.move_rollout import run_ensemble
from stockpilot.rl.move_train import correction_targets, terminal_step, update
from stockpilot.rl.moves import AllocationPolicy
from stockpilot.rl.routing import K
from stockpilot.synthesis.export import digest
from training.learn_moves import engine, requests


def runtime_stats():
    # Both vLLM and verl may import Ray. Only starting a runtime implies scheduling workers.
    ray = sys.modules.get("ray")
    return {
        "ray_initialized": bool(ray and ray.is_initialized()),
        "visible_devices": torch.cuda.device_count(),
        "executor": "uni",
        "world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
    }


def serialize(ep):
    return {
        "trace": asdict(ep.trace),
        "proposals": ep.proposals,
        "logp": [lp for _, _, lp in ep.decisions],
        "tokens": ep.tokens,
        "executed_tokens": ep.executed_tokens,
    }


def train(args):
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU using GPU_ID and scripts/train_local.sh")
    check_adapter(args.adapter)
    tasks = requests(args.seed, args.count)
    if not tasks or len(tasks) % args.batch:
        raise ValueError("Use a whole number of batches of training tasks")
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve().parents[1]
    code = [source / "training" / f"{name}.py" for name in ("learn_moves", "train_terminal")]
    code.extend(
        source / "src/stockpilot/rl" / f"{name}.py"
        for name in ("moves", "move_train", "move_rollout", "environment", "rewards", "dialogue", "prompts")
    )
    setup = {
        "method": "terminal",
        "bank": {
            "model": str(args.model.resolve()),
            "adapter": digest(args.adapter / "adapter_model.safetensors"),
            "config": digest(args.adapter / "adapter_config.json"),
        },
        "seeds": args.seeds,
        "terminal_seed": args.seed,
        "terminal_batch": args.batch,
        "terminal_lr": args.lr,
        "kl": args.kl,
        "tasks": [asdict(t) for t in tasks],
        "group_size": K,
        "objective": "verify.success",
        "compare": ["baseline", "keep", "rl", "bc"],
        "source": {str(p): digest(p) for p in code},
        "budget": {"n": 1, "max_tokens": 96, "temperature": 0},
    }
    save(root / "setup.json", setup)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    llm, adapter, params = engine(args.model.resolve(), args.adapter.resolve(), args.seed)
    policies, controls, optimizers, generators, stats = {}, {}, {}, {}, {}
    initial = AllocationPolicy().requires_grad_(False)
    for seed in args.seeds:
        path = root / str(seed)
        path.mkdir()
        torch.save(initial.state_dict(), path / "keep.pt")
        policies[seed] = copy.deepcopy(initial).requires_grad_(True)
        controls[seed] = copy.deepcopy(initial).requires_grad_(True)
        optimizers[seed] = [
            torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
            for model in (policies[seed], controls[seed])
        ]
        generators[seed] = torch.Generator().manual_seed(seed_for(seed, "sample-edits"))
        stats[seed] = []

    for start in range(0, len(tasks), args.batch):
        batch = tasks[start : start + args.batch]
        rollouts = run_ensemble(llm, adapter, batch, params, policies, generators=generators)
        for seed, episodes in rollouts.items():
            if [ep.trace.task for ep in episodes] != [t for t in batch for _ in range(K)]:
                raise ValueError("Wrong task order or incomplete on-policy group")
            path = root / str(seed)
            with (path / "train.jsonl").open("a") as log:
                for ep in episodes:
                    log.write(encode(serialize(ep)) + "\n")
            policy = policies[seed]
            opt, bc_opt = optimizers[seed]
            result = terminal_step(policy, initial, opt, episodes, beta=args.kl, outcome_only=True)
            # Independent label-rich control. No demonstrations in the policy update.
            targets = correction_targets(episodes)
            bc_loss = update(bc_opt, [-controls[seed].log_probs(m)[j] for m, j in targets])
            result.update(
                targets=len(targets),
                bc=bc_loss,
                tokens=sum(ep.tokens for ep in episodes),
                calls=sum(len(ep.trace.actions) for ep in episodes),
                proposals=sum(len(ep.decisions) for ep in episodes),
                edits=sum(ep.edits for ep in episodes),
                weights=policy.weights.detach().tolist(),
            )
            stats[seed].append(result)
            print("P0", start + args.batch, seed, encode(result), flush=True)
    runtime = runtime_stats()
    if runtime["ray_initialized"] or runtime["world_size"] != 1:
        raise RuntimeError("Unexpected distributed runtime")
    for seed in args.seeds:
        path = root / str(seed)
        torch.save(policies[seed].state_dict(), path / "rl.pt")
        torch.save(controls[seed].state_dict(), path / "bc.pt")
        save(path / "metrics.json", {"terminal": stats[seed], "runtime": runtime})
    if any(digest(Path(p)) != sha for p, sha in setup["source"].items()):
        raise RuntimeError("Training source changed during the run")
    save(
        root / "complete.json", {str(p.relative_to(root)): digest(p) for p in root.glob("*/*") if p.is_file()}
    )
    print("Completed", root, runtime, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path(".runtime/initial-rl-attribution/lora_adapter"))
    parser.add_argument("--model", type=Path, default=Path(".runtime/Qwen3-4B"))
    parser.add_argument("--output", type=Path, default=Path(".runtime/focus/p0"))
    parser.add_argument("--seed", type=int, default=61439, help="Frozen training task bank and Qwen seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[16843], help="Policy sampling seeds")
    parser.add_argument("--count", type=int, default=32, help="Tasks per skill that has plan actions")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--kl", type=float, default=0.01)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.count, args.batch, args.lr) <= 0 or args.kl < 0:
        parser.error("Expected distinct seeds, positive sample and optimizer budgets, and nonnegative KL")
    train(args)


if __name__ == "__main__":
    main()
