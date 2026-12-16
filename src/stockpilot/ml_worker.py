"""Separate process for the PyTorch runtime. Only JSON crosses the boundary."""

import json
import os
import sys
import traceback
from functools import lru_cache
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(int(os.getenv("ML_THREADS", "2")))
root = Path(os.getenv("MODEL_HOME", ".runtime"))
device = os.getenv("ML_DEVICE", "cpu")


@lru_cache
def encoder(rank):
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    path = root / ("bge-reranker-v2-m3" if rank else "bge-m3")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (AutoModelForSequenceClassification if rank else AutoModel).from_pretrained(
        path, local_files_only=True
    )
    if device.startswith("cuda"):
        model.half()
    return tokenizer, model.to(device).eval()


@torch.inference_mode()
def embed(texts, query=None):
    rank = query is not None
    tokenizer, model = encoder(rank)
    results = []
    for i in range(0, len(texts), 32):
        batch = texts[i : i + 32]
        args = ([query] * len(batch), batch) if rank else (batch,)
        enc = tokenizer(*args, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        out = model(**enc)
        if rank:
            results.extend(out.logits[:, 0].tolist())
            continue
        hidden = out.last_hidden_state
        dense = torch.nn.functional.normalize(hidden[:, 0], dim=-1)
        results.extend(dense.tolist())
    return results


if __name__ == "__main__":
    for line in sys.stdin:
        try:
            request = json.loads(line)
            fn = {"embed": embed}[request.pop("action")]
            print(json.dumps({"value": fn(**request)}, allow_nan=False), flush=True)
        except Exception as exc:  # noqa: BLE001 - isolate a failed tool or model call
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({"error": str(exc)}), flush=True)
