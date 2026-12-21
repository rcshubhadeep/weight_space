"""Two-speed procedural memory: compact ReLU-cone program + fast surprise buffer.

Combines:
1. A compact sufficient-statistic cortical network over `[x, 1, scale * relu(D @ x - b_low),
   scale * relu(D @ x - b_high)]`:
   - the linear path matches incremental Ridge on linear preferences;
   - `b_low` captures broad semantic clusters;
   - `b_high` acts as a sharp `AND` conjunction gate to separate non-linear / XOR
     in-text conditional exceptions without an external context flag.
2. A bounded fast Surprise & Recent-Neighborhood Buffer that:
   - immediately suppresses confident stale advice in a local cone on the first surprise;
   - holds isolated 1-off exceptions out of cortical weights so outliers don't corrupt rules;
   - distinguishes coexisting boundary noise from a true regime shift by requiring the last
     `confirm_k` observations in a tight semantic cone to agree unanimously on the new
     action before firing an oblique PSD subspace downdate (with zero intercept leakage).
"""

from collections import deque
from dataclasses import dataclass, replace
import json
import math

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .edit_io import save_tensors


def _unit(x: torch.Tensor) -> torch.Tensor:
    norm = float(x.norm())
    return x / norm if norm > 1e-12 else torch.zeros_like(x)


def _subcluster_cones(
    vectors: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    per_class: int = 3,
    max_sim: float = 0.85,
) -> torch.Tensor:
    """Deterministic medoid + farthest-point spherical prototypes per class."""
    cones = []
    for k in range(num_classes):
        subset = vectors[labels == k]
        if not len(subset):
            continue
        normed = F.normalize(subset, dim=1)
        sim = normed @ normed.T
        first_idx = int(sim.mean(dim=1).argmax())
        chosen = [normed[first_idx]]
        for _ in range(1, per_class):
            if len(normed) <= len(chosen):
                break
            stacked = torch.stack(chosen)
            max_cos, _ = (normed @ stacked.T).max(dim=1)
            cand_idx = int(max_cos.argmin())
            if float(max_cos[cand_idx]) >= max_sim:
                break
            chosen.append(normed[cand_idx])

        if len(chosen) > 1:
            centers = torch.stack(chosen)
            for _ in range(3):
                owners = (normed @ centers.T).argmax(dim=1)
                next_centers = []
                for m in range(len(centers)):
                    mask = owners == m
                    if mask.any():
                        next_centers.append(_unit(normed[mask].mean(0)))
                    else:
                        next_centers.append(centers[m])
                centers = torch.stack(next_centers)
            cones.extend(list(centers))
        else:
            cones.append(_unit(normed.mean(0)))
    if not cones:
        raise ValueError("Need at least one labeled observation to build detectors")
    return torch.stack(cones)


@dataclass(frozen=True)
class TwoSpeedProgram:
    """Standalone portable neural program saved to `.safetensors` (no raw history)."""

    actions: tuple[str, ...]
    detectors: torch.Tensor
    biases: torch.Tensor
    weights: torch.Tensor
    gate_scale: float = 2.5
    threshold: float = 0.0
    version: int = 1

    def hidden(self, vector: torch.Tensor) -> torch.Tensor:
        x = torch.as_tensor(vector, dtype=torch.float32).detach()
        if x.shape != (self.detectors.shape[1],) or not torch.isfinite(x).all():
            raise ValueError("Invalid input vector")
        gates = self.gate_scale * torch.relu(self.detectors @ x - self.biases)
        return torch.cat((x, torch.ones(1, dtype=torch.float32), gates))

    def scores(self, vector: torch.Tensor) -> torch.Tensor:
        return self.hidden(vector) @ self.weights

    def predict(self, vector: torch.Tensor) -> str:
        return self.actions[int(self.scores(vector).argmax())]

    def advise(self, vector: torch.Tensor) -> str | None:
        top_vals, top_ids = self.scores(vector).topk(2)
        if float(top_vals[0] - top_vals[1]) > self.threshold:
            return self.actions[int(top_ids[0])]
        return None

    def explain(self, vector: torch.Tensor) -> dict:
        x = torch.as_tensor(vector, dtype=torch.float32).detach()
        h = self.hidden(x)
        logits = h @ self.weights
        top_vals, top_ids = logits.topk(2)
        winner = int(top_ids[0])
        d = self.detectors.shape[1]
        linear_part = float(h[: d + 1] @ self.weights[: d + 1, winner])
        gate_contribs = (h[d + 1 :] * self.weights[d + 1 :, winner]).tolist()
        return {
            "action": self.actions[winner],
            "margin": float(top_vals[0] - top_vals[1]),
            "linear_contribution": linear_part,
            "gate_contributions": gate_contribs,
            "version": self.version,
        }

    def save(self, path) -> None:
        save_tensors(
            path,
            {
                "detectors": self.detectors.contiguous(),
                "biases": self.biases.contiguous(),
                "weights": self.weights.contiguous(),
            },
            {
                "format": "two-speed-memlet-v1",
                "actions": json.dumps(self.actions),
                "gate_scale": str(self.gate_scale),
                "threshold": str(self.threshold),
                "version": str(self.version),
            },
        )

    @classmethod
    def load(cls, path) -> "TwoSpeedProgram":
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != "two-speed-memlet-v1":
                raise ValueError("Not a TwoSpeedProgram file")
            actions = tuple(json.loads(meta["actions"]))
            detectors = f.get_tensor("detectors")
            biases = f.get_tensor("biases")
            weights = f.get_tensor("weights")
            scale = float(meta["gate_scale"])
            threshold = float(meta["threshold"])
            version = int(meta["version"])
        if (
            len(actions) < 2
            or detectors.ndim != 2
            or biases.shape != (detectors.shape[0],)
            or weights.shape != (detectors.shape[1] + 1 + detectors.shape[0], len(actions))
            or not math.isfinite(threshold)
            or threshold < 0
        ):
            raise ValueError("Invalid TwoSpeedProgram dimensions or metadata")
        return cls(actions, detectors, biases, weights, scale, threshold, version)


@dataclass
class SurpriseEntry:
    raw: torch.Tensor
    unit: torch.Tensor
    old_pred: int
    target: int
    step: int
    active: bool = True


@dataclass(frozen=True)
class RecentItem:
    raw: torch.Tensor
    unit: torch.Tensor
    label: int
    step: int


class TwoSpeedMemory:
    """Online two-speed learner maintaining cortical statistics + fast surprise buffer."""

    def __init__(
        self,
        program: TwoSpeedProgram,
        cov: torch.Tensor,
        rhs: torch.Tensor,
        *,
        penalty: float = 1.0,
        confirm_k: int = 3,
        cone_cos: float = 0.45,
        suppress_cos: float = 0.45,
        downdate_rho: float = 0.95,
        cone_biases: tuple[float, ...] = (0.22, 0.48),
        max_detectors: int = 36,
        buffer_size: int = 64,
    ):
        if penalty <= 0 or confirm_k < 2 or not (0.0 <= downdate_rho <= 1.0):
            raise ValueError("Invalid TwoSpeedMemory hyperparameters")
        self.program = program
        self._cov = cov.double()
        self._rhs = rhs.double()
        self.penalty = float(penalty)
        self.confirm_k = int(confirm_k)
        self.cone_cos = float(cone_cos)
        self.suppress_cos = float(suppress_cos)
        self.downdate_rho = float(downdate_rho)
        self.cone_biases = tuple(float(b) for b in cone_biases)
        self.max_detectors = int(max_detectors)
        self.surprises: deque[SurpriseEntry] = deque(maxlen=buffer_size)
        self.recent: deque[RecentItem] = deque(maxlen=buffer_size)
        self.supersessions: list[dict] = []
        self._step = 0

    @property
    def actions(self) -> tuple[str, ...]:
        return self.program.actions

    @classmethod
    def from_warmup(
        cls,
        actions,
        vectors,
        labels,
        *,
        per_class_cones: int = 3,
        penalty: float = 1.0,
        cone_biases: tuple[float, ...] = (0.22, 0.48),
        gate_scale: float = 2.5,
        threshold: float = 0.0,
        confirm_k: int = 3,
        cone_cos: float = 0.45,
        suppress_cos: float = 0.45,
        downdate_rho: float = 0.95,
        max_detectors: int = 36,
        buffer_size: int = 64,
    ) -> "TwoSpeedMemory":
        actions = tuple(actions)
        k = len(actions)
        if k < 2 or len(set(actions)) != k:
            raise ValueError("Expected at least two unique actions")
        x = torch.as_tensor(vectors, dtype=torch.float32).detach()
        y = torch.as_tensor(labels, dtype=torch.long).detach()
        if x.ndim != 2 or y.shape != (len(x),) or not len(x) or not torch.isfinite(x).all():
            raise ValueError("Invalid warmup arrays")
        if not ((y >= 0) & (y < k)).all():
            raise ValueError("Label out of range")

        base_dirs = _subcluster_cones(x, y, k, per_class=per_class_cones)
        det_rows, bias_vals = [], []
        for b in cone_biases:
            for row in base_dirs:
                if len(det_rows) < max_detectors:
                    det_rows.append(row)
                    bias_vals.append(float(b))
        detectors = torch.stack(det_rows)
        biases = torch.tensor(bias_vals, dtype=torch.float32)

        p = x.shape[1] + 1 + detectors.shape[0]
        dummy = TwoSpeedProgram(
            actions=actions,
            detectors=detectors,
            biases=biases,
            weights=torch.zeros(p, k, dtype=torch.float32),
            gate_scale=gate_scale,
            threshold=threshold,
            version=1,
        )
        h = torch.stack([dummy.hidden(v) for v in x]).double()
        onehot = F.one_hot(y, k).double()
        cov = h.T @ h
        rhs = h.T @ onehot
        weights = cls._solve_weights(cov, rhs, penalty)
        program = replace(dummy, weights=weights)
        mem = cls(
            program,
            cov,
            rhs,
            penalty=penalty,
            confirm_k=confirm_k,
            cone_cos=cone_cos,
            suppress_cos=suppress_cos,
            downdate_rho=downdate_rho,
            cone_biases=cone_biases,
            max_detectors=max_detectors,
            buffer_size=buffer_size,
        )
        for v, lbl in zip(x[-min(len(x), buffer_size) :], y[-min(len(y), buffer_size) :]):
            mem._step += 1
            mem.recent.append(RecentItem(raw=v.clone(), unit=_unit(v), label=int(lbl), step=mem._step))
        return mem

    @staticmethod
    def _solve_weights(cov: torch.Tensor, rhs: torch.Tensor, penalty: float) -> torch.Tensor:
        reg = cov + penalty * torch.eye(cov.shape[0], dtype=torch.float64)
        return torch.linalg.solve(reg, rhs).float()

    def set_threshold(self, threshold: float) -> None:
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Threshold must be non-negative and finite")
        self.program = replace(self.program, threshold=float(threshold))

    def compile(self) -> TwoSpeedProgram:
        return self.program

    def scores(self, vector: torch.Tensor) -> torch.Tensor:
        return self.program.scores(vector)

    def predict_index(self, vector: torch.Tensor) -> int:
        return int(self.scores(vector).argmax())

    def predict(self, vector: torch.Tensor) -> str:
        return self.actions[self.predict_index(vector)]

    def is_suppressed(self, vector: torch.Tensor, candidate_idx: int) -> bool:
        """True if an active surprise recently contradicted `candidate_idx` in this cone."""
        u = _unit(torch.as_tensor(vector, dtype=torch.float32).detach())
        for s in self.surprises:
            if s.active and s.old_pred == candidate_idx:
                if float(u @ s.unit) >= self.suppress_cos:
                    return True
        return False

    def advise_index(self, vector: torch.Tensor) -> int | None:
        top_vals, top_ids = self.scores(vector).topk(2)
        winner = int(top_ids[0])
        if float(top_vals[0] - top_vals[1]) <= self.program.threshold:
            return None
        if self.is_suppressed(vector, winner):
            return None
        return winner

    def advise(self, vector: torch.Tensor) -> str | None:
        idx = self.advise_index(vector)
        return None if idx is None else self.actions[idx]

    def _grow_detector(self, direction: torch.Tensor, bias_val: float) -> None:
        if self.program.detectors.shape[0] >= self.max_detectors:
            return
        detectors = torch.cat((self.program.detectors, direction.unsqueeze(0)), dim=0)
        biases = torch.cat((self.program.biases, torch.tensor([bias_val], dtype=torch.float32)), dim=0)
        p_old, k = self._rhs.shape
        cov_new = torch.zeros((p_old + 1, p_old + 1), dtype=torch.float64)
        cov_new[:p_old, :p_old] = self._cov
        rhs_new = torch.zeros((p_old + 1, k), dtype=torch.float64)
        rhs_new[:p_old] = self._rhs
        weights_new = torch.zeros((p_old + 1, k), dtype=torch.float32)
        weights_new[:p_old] = self.program.weights
        self._cov = cov_new
        self._rhs = rhs_new
        self.program = replace(self.program, detectors=detectors, biases=biases, weights=weights_new)

    def _downdate_direction(self, probe_hidden: torch.Tensor) -> None:
        """Oblique PSD downdate of historical covariance along `probe_hidden`."""
        d = self.program.detectors.shape[1]
        v = probe_hidden.double().clone()
        v[d] = 0.0
        av = self._cov @ v
        denom = float(v @ av)
        if denom <= 1e-9:
            return
        rho = self.downdate_rho
        self._cov = self._cov - rho * torch.outer(av, av) / denom
        self._cov = 0.5 * (self._cov + self._cov.T)
        self._rhs = self._rhs - rho * torch.outer(av, v @ self._rhs) / denom

    def observe(self, vector: torch.Tensor, label: int | str) -> str:
        """Observe ground-truth feedback for `vector` and return update status."""
        self._step += 1
        target = self.actions.index(label) if isinstance(label, str) else int(label)
        if not 0 <= target < len(self.actions):
            raise ValueError("Invalid target action")
        x = torch.as_tensor(vector, dtype=torch.float32).detach()
        u = _unit(x)
        pred = self.predict_index(x)
        self.recent.append(RecentItem(raw=x.clone(), unit=u, label=target, step=self._step))

        if pred == target:
            h = self.program.hidden(x).double()
            self._cov += torch.outer(h, h)
            self._rhs[:, target] += h
            weights = self._solve_weights(self._cov, self._rhs, self.penalty)
            self.program = replace(self.program, weights=weights)
            for s in self.surprises:
                if s.active and s.old_pred == target and float(u @ s.unit) >= self.cone_cos:
                    s.active = False
            return "confirmed"

        # Prediction error -> record in fast Surprise Buffer (mutes stale advice immediately).
        self.surprises.append(
            SurpriseEntry(raw=x.clone(), unit=u, old_pred=pred, target=target, step=self._step)
        )

        cone_history = [item for item in self.recent if float(u @ item.unit) >= self.cone_cos]
        tail = cone_history[-self.confirm_k :]

        prior_same_target = sum(1 for item in cone_history[:-1] if item.label == target)
        if prior_same_target == 0:
            return "buffered_surprise"

        if len(tail) >= self.confirm_k and all(item.label == target for item in tail):
            cone_dir = _unit(torch.stack([item.raw for item in tail]).mean(0))
            if self.program.gate_scale > 0.0 and float((self.program.detectors @ cone_dir).max()) < 0.85:
                for b_val in self.cone_biases:
                    self._grow_detector(cone_dir, b_val)

            hidden_rows = torch.stack([self.program.hidden(item.raw) for item in tail])
            self._downdate_direction(hidden_rows.mean(0))
            self._downdate_direction(self.program.hidden(cone_dir))

            weight = 2.0
            for h_row in hidden_rows.double():
                self._cov += weight * torch.outer(h_row, h_row)
                self._rhs[:, target] += weight * h_row

            new_version = self.program.version + 1
            weights = self._solve_weights(self._cov, self._rhs, self.penalty)
            self.program = replace(self.program, weights=weights, version=new_version)

            for s in self.surprises:
                if s.active and float(cone_dir @ s.unit) >= self.cone_cos:
                    s.active = False

            self.supersessions.append(
                {
                    "step": self._step,
                    "from_action": self.actions[pred],
                    "to_action": self.actions[target],
                    "support": len(tail),
                    "version": new_version,
                    "num_detectors": int(self.program.detectors.shape[0]),
                }
            )
            return "superseded"

        matching_target = [item.raw for item in cone_history if item.label == target][-3:]
        sub_dir = _unit(torch.stack(matching_target).mean(0))
        if (
            len(matching_target) >= 2
            and self.program.gate_scale > 0.0
            and float((self.program.detectors @ sub_dir).max()) < 0.88
        ):
            self._grow_detector(sub_dir, max(self.cone_biases))

        h = self.program.hidden(x).double()
        self._cov += torch.outer(h, h)
        self._rhs[:, target] += h
        weights = self._solve_weights(self._cov, self._rhs, self.penalty)
        self.program = replace(self.program, weights=weights)
        return "refined_boundary"
