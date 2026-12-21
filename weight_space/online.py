"""Single-owner streaming evaluation. Proposal generation can run off the serving path."""

from dataclasses import dataclass

from .strategies import Record, WrittenChild


@dataclass(frozen=True)
class Request:
    version: int
    examples: tuple[Record, ...]


class OnlineAdapter:
    """Score before learning. Compare proposed programs on the next fresh labeled block.

    Call predict(key, text) once per event and feedback(key, label) when labeled.
    Handle a returned Request in a worker, then stage its output on the owner
    thread. Pass {} on failure or timeout. Treat submitted programs as immutable.
    """

    def __init__(self, initial: WrittenChild, *, window=16, errors=6, margin=2,
                 max_pending=4096):
        if not (1 <= errors <= window and 1 <= margin <= window and max_pending > 0):
            raise ValueError("Invalid block, threshold, margin or pending limit")
        self.active = initial
        self.previous = None
        self.window, self.errors, self.margin = window, errors, margin
        self.max_pending = max_pending
        self.version = 0
        self.pending = {}
        self.history = []
        self._reset()

    def _reset(self):
        self._block = []
        self._scores = {}
        self._programs = {"active": self.active}
        self._request = None

    def predict(self, key, text):
        if key in self.pending:
            raise ValueError("Duplicate pending event")
        if len(self.pending) >= self.max_pending:
            raise BufferError("Provide feedback or expire old events")
        preds = {k: p.predict(text) for k, p in self._programs.items()}
        self.pending[key] = (self._programs, text, preds)
        return preds["active"]

    def expire(self, key):
        del self.pending[key]

    def feedback(self, key, label):
        if label not in self.active.labels:
            raise ValueError("Unknown label")
        cohort, text, preds = self.pending.pop(key)
        # Exclude late answers from earlier versions and pre-proposal predictions.
        if cohort is not self._programs or self._request is not None:
            return None
        self._block.append(Record(text, label))
        for name, pred in preds.items():
            self._scores[name] = self._scores.get(name, 0) + int(pred == label)
        if len(self._block) < self.window:
            return None
        if len(self._programs) == 1:
            if self.window - self._scores["active"] >= self.errors:
                self._request = Request(self.version, tuple(self._block))
                return self._request
            # Other in-flight predictions still belong to this same policy.
            self._block = []
            self._scores = {}
            return None
        else:
            winner = max(self._scores, key=self._scores.get)
            if self._scores[winner] - self._scores["active"] < self.margin:
                winner = "active"
            if winner != "active":
                self.previous, self.active = self.active, self._programs[winner]
                self.version += 1
            self.history.append(dict(version=self.version, chosen=winner, correct=self._scores))
        self._reset()
        return None

    def stage(self, request, programs):
        """Order breaks challenger ties. An empty mapping abandons the request."""
        if request is None or request is not self._request:
            raise ValueError("Stale request")
        if "active" in programs or any(p.labels != self.active.labels for p in programs.values()):
            raise ValueError("Use distinct names and the same ordered labels")
        self._reset()
        self._programs.update(programs)

    def rollback(self):
        if self.previous is None:
            raise ValueError("No earlier program")
        self.active, self.previous = self.previous, None
        self.version += 1
        self.history.append(dict(version=self.version, chosen="rollback"))
        self._reset()
