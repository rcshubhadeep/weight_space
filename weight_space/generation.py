"""A reversible affine rank-one edit of a language model's vocabulary scores."""

import json
import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from safetensors import safe_open
from torch import nn

from .edit_io import save_tensors


class RankOneReadout(nn.Module):
    def __init__(self, head, direction, key, strength):
        super().__init__()
        self.head = head
        self.register_buffer("direction", direction)
        self.register_buffer("key", key)
        self.strength = strength

    def forward(self, h):
        gain = 1.0 if self.key is None else (1.0 + h.float() @ self.key).unsqueeze(-1)
        return self.head(h).float() + self.strength * gain * self.direction


@dataclass
class GenerationEdit:
    direction: torch.Tensor
    key: torch.Tensor
    checkpoint: str
    strength: float
    instruction: str

    def __post_init__(self):
        if not self.checkpoint or not self.instruction or not math.isfinite(self.strength):
            raise ValueError("Supply a checkpoint, instruction and finite strength")
        for vector in (self.direction, self.key):
            if vector.ndim != 1 or not vector.numel() or not vector.isfinite().all():
                raise ValueError("Expected finite nonempty rank-one factors")

    @contextmanager
    def installed(self, model, *, checkpoint):
        head = model.get_output_embeddings()
        if (checkpoint != self.checkpoint or not isinstance(head, nn.Linear)
                or head.weight.shape != (self.direction.numel(), self.key.numel())):
            raise ValueError("Generation edit and target head are incompatible")
        if self.strength == 0:
            yield model
            return
        device = head.weight.device
        replacement = RankOneReadout(head, self.direction.to(device, torch.float32),
                                     self.key.to(device, torch.float32), self.strength)
        model.set_output_embeddings(replacement.train(head.training))
        try:
            yield model
        finally:
            model.set_output_embeddings(head)

    def save(self, path):
        tensors = {name: getattr(self, name).detach().cpu().contiguous() for name in ("direction", "key")}
        save_tensors(path, tensors, metadata={
            "format": "generation-edit-v1", "checkpoint": self.checkpoint,
            "strength": json.dumps(self.strength), "instruction": self.instruction,
        })

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            return cls._from_file(f)

    @classmethod
    def _from_file(cls, f):
        meta = f.metadata() or {}
        if meta.get("format") != "generation-edit-v1":
            raise ValueError("Unsupported generation edit format")
        return cls(f.get_tensor("direction"), f.get_tensor("key"), meta["checkpoint"],
                   json.loads(meta["strength"]), meta["instruction"])
