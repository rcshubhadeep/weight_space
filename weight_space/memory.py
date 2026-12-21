"""Portable CPU memory for ranking actions from text and structured context."""

import hashlib
import json
import re

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .edit_io import save_tensors


def features(text, context, width=4096):
    """Hash text and context into separate halves of a fixed feature vector."""
    vector = torch.zeros(width)
    for channel, value in enumerate((text, context)):
        words = re.findall(r"[a-z][a-z0-9_]+", value.lower())
        terms = set(words) | {a + " " + b for a, b in zip(words, words[1:])}
        for term in terms:
            digest = hashlib.blake2s(term.encode(), digest_size=4).digest()
            slot = int.from_bytes(digest, "little") % (width // 2)
            vector[channel * (width // 2) + slot] = 1
    return F.normalize(vector.reshape(2, -1), dim=1).flatten()


class ActionMemory(nn.Module):
    """Compile completed examples into an independent multilabel action ranker."""

    def __init__(self, actions):
        super().__init__()
        self.actions = tuple(actions)
        if (not self.actions or len(set(self.actions)) != len(self.actions)
                or any(not isinstance(a, str) or not a for a in self.actions)):
            raise ValueError("Expected unique actions")
        self.network = nn.Sequential(nn.Linear(4096, 96), nn.ReLU(), nn.Linear(96, len(self.actions)))

    def forward(self, vectors):
        return self.network(vectors)

    @classmethod
    def from_history(cls, records, seed=41):
        """Compile (text, context, successful actions) triples from completed cases."""
        examples = []
        for text, context, outcomes in records:
            if isinstance(outcomes, str):
                outcomes = [outcomes]
            outcomes = set(outcomes)
            if not outcomes:
                raise ValueError("Each completed example needs a successful action")
            examples.append((features(text, context), outcomes))
        if not examples:
            raise ValueError("Empty action history")
        actions = sorted(set().union(*(outcomes for _, outcomes in examples)))
        vectors = torch.stack([v for v, _ in examples])
        targets = torch.tensor([[float(a in outcomes) for a in actions] for _, outcomes in examples])
        return cls.compile(actions, vectors, targets, seed)

    @classmethod
    def compile(cls, actions, vectors, targets, seed=41):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = cls(actions)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
            for _ in range(60):
                optimizer.zero_grad()
                loss = F.cross_entropy(model(vectors), F.normalize(targets, p=1, dim=1))
                loss.backward()
                optimizer.step()
        return model.eval().requires_grad_(False)

    @torch.inference_mode()
    def recall(self, text, context="", limit=3):
        if limit < 1:
            raise ValueError("Expected a positive shortlist size")
        scores = self(features(text, context))
        return [self.actions[i] for i in scores.argsort(descending=True)[:limit].tolist()]

    def save(self, path):
        save_tensors(path, self.state_dict(), {"format": "action-memory-v1",
                                              "actions": json.dumps(self.actions)})

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as file:
            meta = file.metadata() or {}
            if meta.get("format") != "action-memory-v1":
                raise ValueError("Expected an action memory")
            model = cls(json.loads(meta["actions"]))
            model.load_state_dict({key: file.get_tensor(key) for key in file.keys()})
        return model.eval().requires_grad_(False)
