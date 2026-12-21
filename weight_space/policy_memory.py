"""Small gated readout for frozen semantic vectors, with guarded local corrections."""

from dataclasses import dataclass, replace
import json
import math

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .edit_io import save_tensors


@dataclass(frozen=True)
class PolicyMemlet:
    actions: tuple[str, ...]
    contexts: tuple[str, ...]
    detectors: torch.Tensor
    weights: torch.Tensor
    threshold: float = 0.0

    @classmethod
    def compile(cls, actions, contexts, vectors, groups, labels, phrases=None):
        """One detector per context and action, with a residual about the identity prior.

        phrases holds normalized embeddings in context-major, action-minor order.
        Vectors and examples are CPU inputs. No examples are retained for inference.
        """
        actions, contexts = tuple(actions), tuple(contexts)
        k, m = len(actions), len(contexts)
        if k < 2 or not m or len(set(actions)) != k or len(set(contexts)) != m:
            raise ValueError("Invalid vocabulary")
        x = torch.as_tensor(vectors, dtype=torch.float32).detach()
        g, y = torch.as_tensor(groups), torch.as_tensor(labels)
        if x.ndim != 2 or g.shape != (len(x),) or y.shape != g.shape or not torch.isfinite(x).all():
            raise ValueError("Invalid observations")
        if not ((g >= 0) & (g < m) & (y >= 0) & (y < k)).all():
            raise ValueError("Unknown group or label")
        means = []
        for group in range(m):
            for label in range(k):
                subset = x[(g == group) & (y == label)]
                if not len(subset):
                    raise ValueError("Need history for every context and action")
                means.append(subset.mean(0))
        directions = F.normalize(torch.stack(means))
        if phrases is not None:
            if phrases.shape != directions.shape or not torch.isfinite(phrases).all():
                raise ValueError("Invalid phrase vectors")
            directions = F.normalize(directions + F.normalize(phrases.detach().float()))
        # Context gates activate only their own detectors and residual inputs.
        width = x.shape[1] + k
        prior = torch.zeros(m, width, k)
        prior[:, :k] = torch.eye(k)
        program = cls(actions, contexts, directions.reshape(m, k, -1), prior.flatten(0, 1))
        h = torch.stack([program.hidden(v, int(c)) for v, c in zip(x, g)])
        error = F.one_hot(y.long(), k).float() - h @ program.weights
        residual = h.T @ torch.linalg.solve(h @ h.T + torch.eye(len(h)), error)
        return replace(program, weights=program.weights + residual)

    def hidden(self, vector, context):
        if not 0 <= context < len(self.contexts):
            raise ValueError("Unknown context")
        if vector.shape != (self.detectors.shape[-1],) or not torch.isfinite(vector).all():
            raise ValueError("Invalid vector")
        x = vector.detach().float()
        gates = torch.relu(self.detectors[context] @ x)
        block = torch.cat((gates, x))
        return F.pad(block, (context * len(block), (len(self.contexts)-context-1)*len(block)))

    def scores(self, vector, context):
        return self.hidden(vector, context) @ self.weights

    def advise(self, vector, context):
        """Return one optional recommendation. The caller retains all permitted options."""
        scores, ids = self.scores(vector, context).topk(2)
        return self.actions[int(ids[0])] if float(scores[0]-scores[1]) > self.threshold else None

    def correct(self, row, target, anchors=(), validation=()):
        """Return a new program and status. Arguments use hidden rows from this encoder."""
        if not 0 <= target < len(self.actions):
            raise ValueError("Invalid action")
        scores = row @ self.weights
        if int(scores.argmax()) == target:
            return self, "already_correct"
        direction = row.double()
        if anchors:
            a = torch.stack(list(anchors)).double()
            direction = direction - torch.linalg.pinv(a) @ (a @ direction)
        gain = float(direction @ row.double())
        if gain <= 1e-6:
            return self, "blocked"
        change = torch.zeros_like(scores)
        change[target] = scores.max() - scores[target] + 0.1
        delta = torch.outer(direction.float()/gain, change)
        if not torch.isfinite(delta).all() or delta.norm() > 2:
            return self, "too_large"
        candidate = self.weights + delta
        for v, label in validation:
            if int((v @ self.weights).argmax()) == label and int((v @ candidate).argmax()) != label:
                return self, "validation"
        return replace(self, weights=candidate), "accepted"

    def save(self, path):
        save_tensors(path, dict(detectors=self.detectors.contiguous(), weights=self.weights.contiguous()),
                     dict(format="policy-memlet-v1", actions=json.dumps(self.actions),
                          contexts=json.dumps(self.contexts), threshold=str(self.threshold)))

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "policy-memlet-v1":
                raise ValueError("Not a policy Memlet")
            obj = cls(tuple(json.loads(meta["actions"])), tuple(json.loads(meta["contexts"])),
                      f.get_tensor("detectors"), f.get_tensor("weights"), float(meta["threshold"]))
            m, k, d = obj.detectors.shape
            if (m != len(obj.contexts) or k != len(obj.actions) or obj.weights.shape != (m*(k+d), k)
                    or not math.isfinite(obj.threshold) or obj.threshold < 0):
                raise ValueError("Invalid policy dimensions or threshold")
            return obj
