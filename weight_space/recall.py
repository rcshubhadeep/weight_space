"""A scoped, reversible preference between two already-authorized memory sources."""
from dataclasses import dataclass
import json

import torch
from safetensors import safe_open

from .edit_io import save_tensors
from .memory import features


@dataclass(frozen=True)
class RecallCorrection:
    scope: tuple[str, str, str]
    preferred: str
    previous: str
    direction: torch.Tensor
    threshold: float

    @classmethod
    def learn(cls, scope, preferred, previous, example, protected, threshold=0.2):
        """Fit a linear contrast using one correction and one protected counterexample."""
        if len(scope) != 3 or not all(scope) or preferred == previous:
            raise ValueError("Need workspace, rep, deal and two distinct source keys")
        pos, neg = features(example, ""), features(protected, "")
        direction = pos - neg
        margin = float(direction @ pos)
        if margin < 1e-5 or not 0 < threshold < 1:
            raise ValueError("Need distinct examples and a threshold between zero and one")
        return cls(tuple(scope), preferred, previous, direction / margin, threshold)

    def choose(self, scope, message, available):
        """Return a single key or abstain. The caller owns authorization and fallback."""
        if tuple(scope) != self.scope or not {self.preferred, self.previous}.issubset(available):
            return None
        score = float(self.direction @ features(message, ""))
        if abs(score) < self.threshold:
            return None
        return self.preferred if score > 0 else self.previous

    def save(self, path):
        save_tensors(path, {"direction": self.direction}, {
            "format": "recall-correction-v1", "scope": json.dumps(self.scope),
            "preferred": self.preferred, "previous": self.previous,
            "threshold": str(self.threshold),
        })

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "recall-correction-v1":
                raise ValueError("Expected a recall correction")
            return cls(tuple(json.loads(meta["scope"])), meta["preferred"], meta["previous"],
                       f.get_tensor("direction"), float(meta["threshold"]))
