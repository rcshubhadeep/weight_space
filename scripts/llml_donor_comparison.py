"""Paired ticket bootstrap for the two frozen donor replication reports."""
import json
from pathlib import Path

import numpy as np


def macro_f1(labels, predictions):
    counts = np.bincount(8 * labels + predictions, minlength=64).reshape(8, 8)
    return (2 * counts.diagonal() / np.maximum(1, counts.sum(0) + counts.sum(1))).mean()


def main():
    folder = Path("results/triage_children")
    reports = [json.loads((folder / f"transfer_replication_{name}.json").read_text())
               for name in ("qwen", "smollm2")]
    qwen, smol = reports
    assert qwen["row_ids"] == smol["row_ids"] and qwen["gold"] == smol["gold"]
    labels = np.array(qwen["gold"][-qwen["test"]:])
    assert len(np.unique(labels)) == 8
    predictions = {(r["donor"], arm): np.array(result["predictions"])
                   for r in reports for arm, result in r["arms"].items()}
    for control in ("liquid", "self"):
        assert np.array_equal(predictions["qwen", control], predictions["smollm2", control])
    contrasts = [(("qwen", "bridge"), ("smollm2", "bridge"))]
    contrasts.extend(((r["donor"], "bridge"), (r["donor"], arm))
                     for r in reports for arm in ("blend", "score_bridge", "self", "shuffled", r["donor"]))
    rng = np.random.default_rng(422)
    samples = rng.integers(len(labels), size=(2000, len(labels)))
    summary = {}
    for first, second in contrasts:
        a, b = predictions[first], predictions[second]
        delta = [macro_f1(labels[i], a[i]) - macro_f1(labels[i], b[i]) for i in samples]
        summary[f"{first[0]}/{first[1]} minus {second[0]}/{second[1]}"] = {
            "difference": macro_f1(labels, a) - macro_f1(labels, b),
            "interval_95": np.quantile(delta, [.025, .975]).tolist(),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
