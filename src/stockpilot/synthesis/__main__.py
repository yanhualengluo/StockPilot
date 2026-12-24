import argparse
import asyncio
import tomllib
from pathlib import Path

from ..rl.environment import encode
from .config import Config
from .pipeline import produce


def main():
    parser = argparse.ArgumentParser(description="StockPilot upstream data production")
    actions = parser.add_subparsers(required=True, dest="command")
    build = actions.add_parser("generate")
    build.add_argument("--config", type=Path, default=Path("training/synthesis.toml"))
    build.add_argument("--protocol", choices=["planner", "extended"])
    build.add_argument(
        "--solver-embedding",
        type=Path,
        help="Offline verified solver baseline using a local BGE-M3 checkpoint",
    )
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--version", help="Release label and training seed namespace")
    build.add_argument("--policy-model", help="Current policy served at the configured endpoint")
    build.add_argument("--pilot", action="store_true", help="64 candidates before filtering")
    build.add_argument("--feedback", type=Path, action="append", default=[])
    build.add_argument("--previous", type=Path)
    build.add_argument("--failures", type=Path, action="append", default=[])
    build.add_argument("--failure-policy")
    build.add_argument("--ablation", choices=["unguided", "raw", "success-only", "random"])
    augment = actions.add_parser("augment", help="Matched planner SFT from a native rollout bank")
    augment.add_argument("--bank", type=Path, required=True)
    augment.add_argument("--adapter", type=Path, required=True)
    augment.add_argument("--output", type=Path, required=True)
    augment.add_argument("--terminal-policy", type=Path, help="Prioritize plan errors unresolved by rl.pt")
    augment.add_argument("--seed", type=int, default=1729)
    augment.add_argument("--per-skill", type=int, default=32)
    augment.add_argument("--max-fraction", type=float, default=0.75)
    train = actions.add_parser("experiment")
    train.add_argument("--runs", type=Path, nargs="+", required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--seed", type=int, default=1729)
    train.add_argument("--sft-tokens", type=int, required=True)
    train.add_argument("--dpo-tokens", type=int, default=0)
    train.add_argument("--shared-dpo", type=Path)
    train.add_argument("--beta", type=float, default=0.1)
    train.add_argument("--action-tokens", type=int, default=96)
    args = parser.parse_args()
    if args.command == "augment":
        from .augment import build

        print(
            encode(
                build(
                    args.bank,
                    args.adapter,
                    args.output,
                    args.seed,
                    args.per_skill,
                    args.max_fraction,
                    terminal_policy=args.terminal_policy,
                )
            )
        )
        return
    if args.command == "experiment":
        from .experiment import experiment

        experiment(args)
        return
    params = tomllib.loads(args.config.read_text())
    if args.protocol:
        params["protocol"] = args.protocol
    if args.version:
        params["version"] = args.version
    if args.policy_model:
        params["endpoints"]["policy"][1] = args.policy_model
    if args.ablation:
        key = {"unguided": "guided", "raw": "filtering", "success-only": "repair", "random": "adaptive"}
        params[key[args.ablation]] = False
    if args.pilot and params.get("protocol", "planner") == "planner":
        params.update(families=64)
    elif args.pilot:
        params.update(
            families=16, bundle_variants=True, variants=["direct", "progressive", "ambiguous", "recovery"]
        )
    result = asyncio.run(
        produce(
            Config.model_validate(params),
            args.output,
            args.feedback,
            args.previous,
            args.failures,
            args.failure_policy,
            solver_embedding=args.solver_embedding,
        )
    )
    print(encode(result))


if __name__ == "__main__":
    main()
