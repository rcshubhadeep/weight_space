"""Test a fixed contrast rule on the previously evaluated SST-2 validation set."""
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from examples.sst2_benchmark import load_child


def experiment():
    root = Path(__file__).resolve().parents[1] / "artifacts/sst2"
    score = load_child(root / "benchmark")
    dataset = root / "data/validation-00000-of-00001.parquet"
    counts = dict(total=0, applicable=0, baseline_correct=0, composed_correct=0,
                  applicable_baseline_correct=0, fixed=0, broken=0)
    examples = {}
    for batch in pq.ParquetFile(dataset).iter_batches(batch_size=64):
        for row in batch.to_pylist():
            text, label = row["sentence"], row["label"]
            whole = score(text)
            clauses = re.split(r"\bbut\b", text, flags=re.IGNORECASE)
            applies = len(clauses) > 1 and re.search(r"\w", clauses[-1]) is not None
            combined = whole
            if applies:
                ending = score(clauses[-1])
                combined = (whole + ending) / 2
            before, after = (whole > 0) == label, (combined > 0) == label
            counts["total"] += 1
            counts["applicable"] += applies
            counts["baseline_correct"] += before
            counts["composed_correct"] += after
            counts["applicable_baseline_correct"] += applies and before
            if before != after:
                kind = "fixed" if after else "broken"
                counts[kind] += 1
                examples.setdefault(kind, dict(idx=row["idx"], text=text, label=label,
                                               whole=whole, ending=ending, combined=combined))
    assert counts["composed_correct"] - counts["baseline_correct"] == counts["fixed"] - counts["broken"]
    return {"counts": counts, "first_changed_examples": examples}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
