"""Chronological single-action routing over previously observed, possibly multi-label outcomes."""

from collections.abc import Iterable
from dataclasses import dataclass
from time import perf_counter

import torch

from .memory import ActionMemory, features
from .routing import literal_route

CONTROLS = ("frequency", "literal", "fallback", "retrieval", "knn", "ridge")


@dataclass(frozen=True)
class Ranking:
    actions: tuple[str, ...]
    choices: dict[str, list[str]]
    seconds: dict[str, float]


class DecisionMemory:
    """Remember observed outcomes. Fit only on past feedback at prediction time.

    Forks share immutable examples. No caller-provided vocabulary or future labels.
    """

    def __init__(self):
        self._history = []

    def observe(self, text: str, labels: Iterable[str]):
        outcomes = frozenset([labels] if isinstance(labels, str) else labels)
        if not outcomes or any(not isinstance(x, str) or not x for x in outcomes):
            raise ValueError("Missing outcome")
        self._history.append((features(text, ""), outcomes))

    def fork(self):
        other = DecisionMemory()
        other._history = self._history.copy()
        return other

    def _arrays(self):
        if not self._history:
            raise ValueError("No observed outcomes")
        actions = tuple(sorted(set().union(*(labels for _, labels in self._history))))
        x = torch.stack([v for v, _ in self._history])
        y = torch.tensor([[float(a in labels) for a in actions] for _, labels in self._history])
        return actions, x, y

    def compile(self):
        return ActionMemory.compile(*self._arrays(), seed=41)

    def rank(self, text: str, limit: int = 3) -> Ranking:
        if limit < 1:
            raise ValueError("Expected positive limit")
        start = perf_counter()
        actions, x, y = self._arrays()
        q = features(text, "")
        seconds = {"prepare": perf_counter() - start}
        choices = {}

        def record(name, score):
            start = perf_counter()
            ids = score().argsort(descending=True, stable=True)[:limit].tolist()
            choices[name] = [actions[i] for i in ids]
            seconds[name] = perf_counter() - start

        record("frequency", lambda: y.sum(0))
        start = perf_counter()
        match = literal_route(text, actions)
        choices["literal"] = [match] if match else []
        choices["fallback"] = list(dict.fromkeys(choices["literal"] + choices["frequency"]))[:limit]
        seconds["literal"] = perf_counter() - start
        seconds["fallback"] = seconds["literal"] + seconds["frequency"]

        def nearest(k):
            ids = (x @ q).argsort(descending=True, stable=True)[:k]
            return y[ids].sum(0)

        def ridge():
            # Dual ridge with unit penalty. Solve just for this query.
            gram = x @ x.T
            gram.diagonal().add_(1)
            return torch.linalg.solve(gram, x @ q) @ y

        record("retrieval", lambda: nearest(1))
        record("knn", lambda: nearest(4))
        record("ridge", ridge)
        record("memlet", lambda: ActionMemory.compile(actions, x, y, seed=41)(q))
        return Ranking(actions, choices, seconds)


def paired(rows, challenger, reference):
    """Paired top-one changes. An abstention counts as a miss."""
    counts = dict(total=0, correct=0, reference=0, fixed=0, broke=0)
    for row in rows:
        a = row[challenger] in row["gold"]
        b = row[reference] in row["gold"]
        counts["total"] += 1
        counts["correct"] += a
        counts["reference"] += b
        counts["fixed"] += a and not b
        counts["broke"] += b and not a
    return counts
