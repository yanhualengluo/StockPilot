import argparse
import importlib
import json
import sys
import tomllib
from pathlib import Path

from .continual import run, save
from .prompts import STYLES


def load_config(path):
    config = tomllib.loads(path.read_text())
    if base := config.pop("base", None):
        defaults = tomllib.loads((path.parent / base).read_text())
        for name, value in config.items():
            if isinstance(value, dict):
                config[name] = {**defaults[name], **value}
        return {**defaults, **config}
    return config


def main():
    commands = {
        "--staged": "staged",
        "--replay": "replay_moves",
        "--compare": "compare_moves",
        "--decision": "fit_decision",
        "--moves": "learn_moves",
    }
    if sys.argv[1:3] == ["--moves", "--compare"]:
        del sys.argv[1]
    if sys.argv[1:2] and sys.argv[1] in commands:
        name = commands[sys.argv.pop(1)]
        return importlib.import_module("training." + name).main()
    legacy = {
        "--job",
        "--legacy",
        "--config",
        "--prepare-teacher",
        "--data",
        "--method",
        "--routing",
        "--evolution",
        "--credit",
        "--prompt",
    }
    if not any(a.split("=")[0] in legacy for a in sys.argv[1:]):
        return importlib.import_module("training.train_terminal").main()
    parser = argparse.ArgumentParser(description="StockPilot continual Agentic RL")
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("training/agent.toml"))
    parser.add_argument("--output", type=Path, default=Path(".runtime/continual"))
    parser.add_argument("--data", type=Path, help="Versioned stockpilot.synthesis output")
    parser.add_argument("--legacy-tools", action="store_true", help="Explicitly use pre-planner releases")
    parser.add_argument(
        "--prepare-teacher", action="store_true", help="Generate verified training candidates"
    )
    for axis in ("method", "routing", "evolution", "credit"):
        parser.add_argument("--" + axis)
    parser.add_argument("--prompt", choices=STYLES)
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.job:
        spec = json.loads((args.job / "job.json").read_text())
        if spec["mode"] == "distill":
            from .teacher import prepare

            prepare(spec["config"], args.job)
        elif spec["mode"] == "sft":
            from .sft import train

            save(args.job / "metrics.json", train(spec, args.job))
        elif spec["mode"] in ("eval", "monitor", "scout"):
            from .evaluation import batched_rollout

            for name in ("eval_batch", "scout_batch"):
                spec["config"][name] = spec["config"].get(name) or spec["config"]["batch"]
            save(args.job / "metrics.json", batched_rollout(spec, args.job))
        elif spec["mode"] == "teacher":
            from dataclasses import asdict

            from .environment import Task, encode
            from .teacher import generate

            tasks = [Task(**row) for row in spec["rows"]]
            generated = 0
            with (args.job / "traces.jsonl").open("x") as stream:
                for trace, count in generate(spec["config"], tasks):
                    stream.write(encode(asdict(trace)) + "\n")
                    generated += count
            save(args.job / "metrics.json", {"generated": generated})
        else:
            from .worker import launch

            launch(spec, args.job)
        return
    cfg = load_config(args.config)
    if args.prompt:
        if args.data:
            parser.error("Exported datasets have frozen prompts")
        cfg["prompt"] = args.prompt
    if args.prepare_teacher:
        from .continual import resolve_model, validate
        from .teacher import prepare

        validate(cfg)
        if not cfg["teacher"] or args.data:
            parser.error("--prepare-teacher requires a teacher and built-in tasks")
        cfg["teacher"] = resolve_model(cfg["teacher"])
        prepare(cfg, args.output / "teacher")
        return
    if args.legacy_tools and not args.data:
        parser.error("--legacy-tools requires --data")
    if args.data:
        from ..synthesis.planner import bind_release

        bind_release(cfg, args.data, legacy=args.legacy_tools)
    for axis in ("method", "routing", "evolution", "credit"):
        if value := getattr(args, axis):
            cfg[axis] = value
    run(cfg, args.output)


if __name__ == "__main__":
    try:
        main()
    finally:
        # vLLM also initializes a singleton NCCL group in its single-device executor.
        state = sys.modules.get("vllm.distributed.parallel_state")
        if state is not None:
            import torch

            if torch.distributed.is_initialized():
                state.cleanup_dist_env_and_memory()
