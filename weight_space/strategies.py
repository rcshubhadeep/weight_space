"""Small-data text classification, direct weight authorship, and strategy selection."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Record:
    text: str
    label: str


def read_jsonl(path, label_name="label"):
    """Yield labeled records without loading a file into memory."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                text, label = obj["text"], obj[label_name]
                if not isinstance(text, str) or not isinstance(label, str):
                    raise ValueError
                yield Record(text, label)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid text or label at {path}, line {number}"
                ) from exc


def ridge_weights(features, targets, prior, penalty=2.0):
    """Fit a ridge correction around explicit prior weights in the dual space."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be positive and finite")
    x, y, w = (np.asarray(v, dtype=np.float64) for v in (features, targets, prior))
    if (
        not len(x)
        or x.ndim != 2
        or y.ndim != 2
        or x.shape[0] != y.shape[0]
        or w.shape != (x.shape[1], y.shape[1])
    ):
        raise ValueError("Incompatible fitting arrays")
    gram = x @ x.T
    gram.flat[:: len(x) + 1] += penalty
    return (w + x.T @ np.linalg.solve(gram, y - x @ w)).astype(np.float32)


def logistic_weights(features, targets, prior, penalty=2.0):
    """Multiclass softmax fit with L2 shrinkage toward the supplied weights."""
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("penalty must be positive and finite")
    x, y, w0 = (np.asarray(v, dtype=np.float64) for v in (features, targets, prior))
    w = w0.copy()
    step = 1 / (0.5 * np.linalg.norm(x, ord=2) ** 2 + penalty)
    for _ in range(200):
        logits = x @ w
        prob = np.exp(logits - logits.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        delta = step * (x.T @ (prob - y) + penalty * (w - w0))
        w -= delta
        if np.max(np.abs(delta)) < 1e-7:
            break
    return w.astype(np.float32)


class WrittenChild:
    """A standalone CPU classifier with named substring features and a bias row."""

    def __init__(self, labels, features, weights, origin):
        self.labels, self.features = tuple(labels), tuple(features)
        for names in (self.labels, self.features):
            if (
                not names
                or any(not isinstance(s, str) or not s.strip() for s in names)
                or len(set(names)) != len(names)
            ):
                raise ValueError("Names must be unique, nonempty strings")
        if len(self.labels) < 2:
            raise ValueError("At least two labels required")
        self.weights = np.array(weights, dtype=np.float32, copy=True)
        if (
            self.weights.shape != (len(self.features) + 1, len(self.labels))
            or not np.isfinite(self.weights).all()
        ):
            raise ValueError(
                "Expected a finite feature-by-label matrix with a final bias row"
            )
        self.origin = str(origin)

    @classmethod
    def from_writer(cls, task, labels, writer, *, origin, examples=()):
        """writer(prompt) returns JSON text or a dict containing features and numeric weights."""
        labels = tuple(labels)
        prompt = json.dumps(
            {
                "task": task,
                "labels": list(labels),
                "instruction": "Author a small classifier directly. Return JSON with features (unique lowercase substrings) and weights (one numeric row per feature, then a bias row; columns follow labels). Scores add for matching features. Return JSON only.",
                "examples": [vars(row) for row in examples],
            },
            ensure_ascii=False,
        )
        obj = writer(prompt)
        if isinstance(obj, str):
            obj = json.loads(obj)
        return cls(labels, obj["features"], obj["weights"], origin)

    def encode(self, text):
        normalized = " ".join(text.lower().split())
        return np.array(
            [f.lower() in normalized for f in self.features] + [True], dtype=np.float32
        )

    def predict(self, text):
        return self.labels[(self.encode(text) @ self.weights).argmax()]

    def explain(self, text):
        x = self.encode(text)
        names = (*self.features, "(bias)")
        return {
            names[i]: dict(zip(self.labels, self.weights[i].tolist()))
            for i in np.flatnonzero(x)
        }

    def fit(self, rows, *, use_prior=True, penalty=2.0, solver=ridge_weights):
        rows = list(rows)
        if not rows:
            raise ValueError("Empty fitting split")
        x = np.stack([self.encode(r.text) for r in rows])
        y = np.eye(len(self.labels))[[self.labels.index(r.label) for r in rows]]
        start = self.weights if use_prior else np.zeros_like(self.weights)
        weights = solver(x, y, start.copy(), penalty)
        return WrittenChild(
            self.labels,
            self.features,
            weights,
            f"{self.origin if use_prior else 'zero'} + {solver.__name__}({penalty})",
        )

    def save(self, path):
        Path(path).write_text(
            json.dumps(
                {
                    "labels": self.labels,
                    "features": self.features,
                    "weights": self.weights.tolist(),
                    "origin": self.origin,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def evaluate_labels(gold, predicted, labels):
    """Macro F1 over the declared classes and row indices for error inspection."""
    gold, predicted, labels = list(gold), list(predicted), tuple(labels)
    if not gold or len(gold) != len(predicted):
        raise ValueError("Expected matching, nonempty decisions")
    counts = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(gold, predicted):
        counts[labels.index(a), labels.index(b)] += 1
    f1 = 2 * counts.diagonal() / np.maximum(1, counts.sum(0) + counts.sum(1))
    return {
        "macro_f1": float(f1.mean()),
        "correct": int(counts.trace()),
        "n": len(gold),
        "confusion": counts.tolist(),
        "errors": [i for i, (a, b) in enumerate(zip(gold, predicted)) if a != b],
    }


def select_strategy(gold, predictions, labels):
    """Select using development predictions only. Earlier entries win exact ties."""
    gold = list(gold)
    scores = {name: evaluate_labels(gold, p, labels) for name, p in predictions.items()}
    if not scores:
        raise ValueError("Supply at least one candidate")
    return max(scores, key=lambda name: scores[name]["macro_f1"]), scores
