"""Check an upstream inventory study and package native tasks for stockpilot.rl --data."""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from stockpilot.rl.continual import save
from stockpilot.rl.environment import Task, Trace
from stockpilot.synthesis.export import digest, lines, release_tasks, task_data, verl_row, write
from stockpilot.synthesis.graph import synthesize
from stockpilot.synthesis.quality import check


def prepare(source, output):
    import pyarrow as pa
    import pyarrow.parquet as pq

    if output.exists():
        raise FileExistsError(output)
    design = json.loads((source / "design.json").read_text())
    output.parent.mkdir(exist_ok=True, parents=True)
    products, families = {}, set()
    counts = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp)
        for split, name in (("train", "grpo"), ("dev", "dev"), ("eval", "evaluation")):
            path = source / f"{split}.jsonl"
            if digest(path) != design["files"][path.name]:
                raise ValueError(f"Upstream file changed: {path}")
            cases, prompts = [], []
            for item in lines(path):
                t = Task(**item["task"])
                if t.split != split or not t.spec or t.plan_first:
                    raise ValueError(f"Unexpected protocol or split: {t.key}")
                if split == "train":
                    row = task_data(synthesize(t, guided=False))
                    if not check(row, Trace.load(item))["hard_pass"]:
                        raise ValueError(f"Rejected demonstration: {t.key}")
                else:
                    row = task_data(item)
                if row["family"] in families or products.setdefault(row["sku"], split) != split:
                    raise ValueError(f"Duplicate family or cross-split product: {t.key}")
                families.add(row["family"])
                prompts.append(verl_row(row, len(cases)))
                cases.append(t)
            if len(cases) != design[split] or {t.version for t in cases} != {1, 2, 3, 4}:
                raise ValueError(f"Incomplete study: {split}")
            counts[split] = dict(Counter(t.version for t in cases))
            pq.write_table(pa.Table.from_pylist(prompts), root / f"{name}.parquet")
            if split == "train":
                # upstream.jsonl is a separate release's expert set, never append it twice.
                write(root / "experts.jsonl", lines(path))
        save(
            root / "manifest.json",
            {
                "version": "inventory-study",
                "source": digest(source / "design.json"),
                "files": {p.name: digest(p) for p in root.iterdir()},
                "metrics": {"counts": counts},
            },
        )
        for split in counts:
            tasks = release_tasks(root, split, [1, 2, 3, 4])
            original = [Task(**row["task"]) for row in lines(source / f"{split}.jsonl")]
            if tasks != original:
                raise ValueError(f"Changed tasks in {split}")
        root.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.study, args.output))
