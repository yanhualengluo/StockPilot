"""Batched assistant-only LoRA. Project logits only for action tokens."""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

from ..rl.dialogue import supervised
from ..rl.environment import Trace, encode
from ..rl.sft import MODULES
from ..synthesis.export import digest, lines


def checkpoint(path, run, params, optimizer, stats):
    """Commit optimizer state and its exact metrics prefix as a single local checkpoint."""
    import torch

    tmp = path.with_suffix(".part")
    torch.save(
        {
            "config": run,
            "params": [p.detach() for p in params],
            "optimizer": optimizer.state_dict(),
            "last": stats,
            "log": (path.parent / "metrics.jsonl").read_text(),
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if params[0].is_cuda else None,
        },
        tmp,
    )
    tmp.replace(path)


def restore(path, run, params, optimizer):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if run != state["config"]:
        raise ValueError("Training setup changed since checkpoint")
    with torch.no_grad():
        for target, saved in zip(params, state["params"], strict=True):
            target.copy_(saved)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    (path.parent / "metrics.jsonl").write_text(state["log"])
    return state["last"]


def train(args):
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    if args.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    set_seed(args.seed)
    rng = random.Random(args.seed)
    plan = json.loads((args.study / "design.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    examples = []
    for file in ("train.jsonl", "upstream.jsonl"):
        if digest(args.study / file) != plan["files"][file]:
            raise ValueError("Study manifest mismatch")
        for i, data in enumerate(lines(args.study / file)):
            if file == "train.jsonl" and i >= args.limit:
                break
            t = Trace.load(data)
            if t.task.split != "train":
                raise ValueError("Split mismatch")
            if args.codec != "plain":
                from .codec import serialize

                example = serialize(tokenizer, t, args.codec)
            else:
                example = supervised(tokenizer, t)
            examples.append((len(encode(data)), example))
    print(len(examples), "examples, tokens", sum(len(x) for _, (x, _) in examples), flush=True)
    args.output.mkdir(exist_ok=args.resume, parents=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = get_peft_model(
        model, LoraConfig(r=16, lora_alpha=32, target_modules=MODULES, task_type="CAUSAL_LM")
    )
    model.config.use_cache = False
    model.train()
    backbone = model.get_base_model()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, fused=True)
    total = math.ceil(len(examples) / args.batch) * args.epochs
    steps = tokens = 0
    start = time.monotonic()
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run.pop("resume")
    run["design"] = digest(args.study / "design.json")
    state_path = args.output / "progress.pt"
    if args.resume:
        last = restore(state_path, run, params, optim)
        steps, tokens = last["step"], last["action_tokens"]
        start -= last["seconds"]
    (args.output / "train.json").write_text(encode(run))
    # The local shuffle RNG always starts at the run seed. Reconstruct batch order
    # before skipping completed updates, including in multi-epoch runs.
    resumed = steps
    index = 0
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        batches = []
        for k in range(0, len(examples), args.batch * 32):
            bucket = [pair for _, pair in sorted(examples[k : k + args.batch * 32], key=lambda item: item[0])]
            batches.extend(bucket[j : j + args.batch] for j in range(0, len(bucket), args.batch))
        rng.shuffle(batches)
        for group in batches:
            index += 1
            if index <= resumed:
                continue
            size = max(len(x) for x, _ in group)
            # Right padding is beyond all supervised positions in causal attention.
            x = torch.tensor(
                [x + [tokenizer.pad_token_id] * (size - len(x)) for x, _ in group], device="cuda"
            )
            y = torch.tensor([y + [-100] * (size - len(y)) for _, y in group], device="cuda")[:, 1:]
            keep = y != -100
            targets = y[keep]
            optim.zero_grad(set_to_none=True)
            loss = 0.0
            # Bound peak activation memory without changing the loss or the update budget.
            chunk = max(1, args.micro_tokens // size)
            for off in range(0, len(group), chunk):
                ix = slice(off, off + chunk)
                mask = keep[ix]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    hidden = backbone.model(input_ids=x[ix], use_cache=False).last_hidden_state
                    logits = backbone.lm_head(hidden[:, :-1][mask])
                    partial = (
                        torch.nn.functional.cross_entropy(logits, y[ix][mask], reduction="sum")
                        / targets.numel()
                    )
                partial.backward()
                loss = loss + partial.detach()
                del hidden, logits, partial
            grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            steps += 1
            rate = args.lr * min(1, steps / 15) * (0.25 + 0.75 * (1 + math.cos(math.pi * steps / total)) / 2)
            optim.param_groups[0]["lr"] = rate
            optim.step()
            tokens += targets.numel()
            stats = {
                "epoch": epoch + 1,
                "step": steps,
                "loss": loss.item(),
                "grad": grad,
                "action_tokens": tokens,
                "lr": rate,
                "seconds": time.monotonic() - start,
            }
            with (args.output / "metrics.jsonl").open("a") as out:
                out.write(encode(stats) + "\n")
            if steps % 50 == 0 or steps == total:
                checkpoint(state_path, run, params, optim, stats)
            if steps == 1 or steps % 25 == 0 or steps == total:
                print(
                    f"{steps}/{total} loss={loss.item():.4f} grad={grad:.3f} tokens={tokens} seconds={stats['seconds']:.1f} memory={torch.cuda.max_memory_allocated() / 1e9:.2f}",
                    flush=True,
                )
            del loss
        if index >= resumed:
            model.save_pretrained(args.output / f"epoch{epoch + 1}", safe_serialization=True)
    state_path.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--codec", choices=["expr", "plain"], default="plain")
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--micro-tokens", type=int, default=3600, help="Limit padded tokens per forward pass")
    p.add_argument("--limit", type=int, default=3072)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Deterministic kernels for same-device checkpoint comparisons",
    )
    p.add_argument("--resume", action="store_true", help="Restore the last completed 50-step checkpoint")
    train(p.parse_args())
