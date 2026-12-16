"""Download pinned HF snapshots and verify model weights before use."""

import concurrent.futures
import hashlib
import json
import pathlib
import subprocess
import sys


def fetch(repo):
    folder = pathlib.Path(".runtime") / repo.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "manifest.json"
    if not manifest.exists() or not manifest.stat().st_size:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                f"https://huggingface.co/api/models/{repo}?blobs=true",
                "-o",
                str(manifest),
            ],
            check=True,
        )
    info = json.loads(manifest.read_text())
    for entry in sorted(info["siblings"], key=lambda e: e["size"]):
        name = entry["rfilename"]
        if "/" in name or not (
            name.endswith((".safetensors", ".json", ".model"))
            or name in {"pytorch_model.bin", "sparse_linear.pt", "merges.txt"}
        ):
            continue
        url = "https://huggingface.co/" + info["id"] + "/resolve/" + info["sha"] + "/" + name
        path = folder / name
        print(repo, name, entry["size"], flush=True)
        if not path.exists() or path.stat().st_size != entry["size"]:
            args = ["curl", "-fsSL", "--retry", "3", "--max-time", "1600", "-o", str(path)]
            if subprocess.call(args + ["-C", "-", url]):
                subprocess.run(args + [url + "?download=true"], check=True)
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Incomplete {path}")
        if "lfs" in entry:
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["lfs"]["sha256"]:
                    raise ValueError(f"Checksum mismatch: {path}")
    print(repo, "OK", flush=True)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, sys.argv[1:] or ["BAAI/bge-m3", "BAAI/bge-reranker-v2-m3"]))
