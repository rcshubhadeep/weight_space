"""Chronological comparison with the unmodified Experiment 02 neural classifier."""

import json
from time import perf_counter

import torch

from examples.policy_data import CACHE, CONTEXTS, ACTIONS, stream, fingerprint
from weight_space.memory import ActionMemory, features


def main():
    torch.set_num_threads(4)
    rows = stream()
    x, y, predictions = [], [], []
    start = perf_counter()
    for i, row in enumerate(rows):
        v = features(row["text"], CONTEXTS[row["context"]])
        if i >= 96:
            model = ActionMemory.compile(ACTIONS, torch.stack(x), torch.stack(y))
            predictions.append(int(model(v).argmax()))
        x.append(v)
        y.append(torch.eye(len(ACTIONS))[row["label"]])
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE/"hashed.json").write_text(json.dumps(dict(digest=fingerprint(rows),
                predictions=predictions, seconds=perf_counter()-start)))


if __name__ == "__main__":
    main()
