"""Fit, serialize and reversibly write classification answer rows in a language model."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass, replace

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from .strategies import ridge_weights
from .edit_io import save_tensors


def classification_prompt(tokenizer, labels, text):
    """Render the prompt used by the small-data comparison and its exported edits."""
    if not 2 <= len(labels) <= 26:
        raise ValueError("Supply between 2 and 26 labels")
    menu = ", ".join(f"{chr(65 + i)} = {label}" for i, label in enumerate(labels))
    excerpt = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:384])
    msg = f"Classify the text. {menu}. Answer with one letter.\nText: {excerpt}"
    return (
        tokenizer.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        + "Answer:"
    )


def answer_tokens(tokenizer, answers):
    ids = [tokenizer.encode(a, add_special_tokens=False) for a in answers]
    if (
        len(ids) < 2
        or any(len(a) != 1 for a in ids)
        or len({a[0] for a in ids}) != len(ids)
    ):
        raise ValueError("Each answer must identify a distinct single token")
    return tuple(a[0] for a in ids)


@torch.inference_mode()
def capture_choices(model, tokenizer, prompts, token_ids, batch_size=8):
    """Capture input to a linear LM head and its actual logits on final prompt tokens."""
    if model.training or tokenizer.padding_side != "left" or batch_size < 1:
        raise ValueError(
            "Use an eval-mode model, left padding and a positive batch size"
        )
    head = model.get_output_embeddings()
    if not isinstance(head, nn.Linear):
        raise TypeError("A dense linear output head is required")
    from itertools import islice

    prompts = iter(prompts)
    hidden, logits = [], []

    def capture(module, args):
        hidden.append(args[0][:, -1].detach().float().cpu().numpy())

    handle = head.register_forward_pre_hook(capture)
    try:
        while batch := list(islice(prompts, batch_size)):
            enc = tokenizer(
                batch, padding=True, return_tensors="pt", add_special_tokens=False
            )
            out = model(
                **enc.to(model.get_input_embeddings().weight.device),
                use_cache=False,
                logits_to_keep=1,
            )
            logits.append(out.logits[:, -1, list(token_ids)].float().cpu().numpy())
    finally:
        handle.remove()
    if not logits or len(hidden) != len(logits):
        raise ValueError("Expected one head invocation per nonempty input batch")
    return np.concatenate(hidden), np.concatenate(logits)


def row_digest(weight, ids):
    raw = weight.detach()[list(ids)].contiguous().cpu().view(torch.uint8).numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


@dataclass
class AnswerEdit:
    token_ids: tuple
    delta: torch.Tensor
    source_digest: str
    checkpoint: str
    labels: tuple = ()
    strength: float = 1.0
    answer_sequences: tuple = ()

    def __post_init__(self):
        if not np.isfinite(self.strength):
            raise ValueError("Edit strength must be finite")
        if self.answer_sequences and (
            len(self.answer_sequences) != len(self.labels)
            or any(not seq for seq in self.answer_sequences)
            or len(set(self.answer_sequences)) != len(self.answer_sequences)
            or set(self.token_ids) != {t for seq in self.answer_sequences for t in seq}
        ):
            raise ValueError("Invalid literal answer sequences")
        if self.labels and (
            len(self.labels) != len(self.answer_sequences or self.token_ids)
            or any(not isinstance(label, str) or not label for label in self.labels)
            or len(set(self.labels)) != len(self.labels)
        ):
            raise ValueError("Supply one distinct label per answer")

    def selected(self, labels, strength):
        """Bind a fitted correction to an ordered task and deployment strength."""
        if not labels:
            raise ValueError("Supply the task's ordered labels")
        if self.answer_sequences and tuple(labels) != self.labels:
            raise ValueError("Keep the label order used to fit the literal answers")
        return replace(self, labels=tuple(labels), strength=float(strength))

    @classmethod
    def fit(
        cls,
        model,
        token_ids,
        hidden,
        logits,
        targets,
        *,
        checkpoint,
        penalty=0.1,
        solver=ridge_weights,
    ):
        """targets are integer class indices in token_ids order."""
        ids = tuple(token_ids)
        weight = model.get_output_embeddings().weight
        hidden, logits = np.asarray(hidden), np.asarray(logits)
        targets = np.asarray(targets)
        if (
            len(set(ids)) != len(ids)
            or len(ids) < 2
            or min(ids) < 0
            or max(ids) >= len(weight)
            or hidden.shape != (len(targets), weight.shape[1])
            or logits.shape != (len(targets), len(ids))
            or targets.ndim != 1
            or targets.dtype.kind not in "iu"
            or not len(targets)
            or targets.min() < 0
            or targets.max() >= len(ids)
        ):
            raise ValueError("Invalid answer rows, class indices or activation shapes")
        desired = 3 * (np.eye(len(ids))[targets] - 1 / len(ids))
        residual = desired - (logits - logits.mean(1, keepdims=True))
        scale = max(float(np.sqrt(np.mean(np.sum(hidden**2, axis=1)))), 1e-8)
        delta = (
            solver(
                hidden / scale, residual, np.zeros((hidden.shape[1], len(ids))), penalty
            ).T
            / scale
        )
        return cls(
            ids,
            torch.tensor(delta, dtype=torch.float32),
            row_digest(weight, ids),
            checkpoint,
        )

    def scores(self, hidden, logits, strength=None):
        strength = self.strength if strength is None else strength
        return logits + strength * (hidden @ self.delta.cpu().numpy().T)

    def explain(self, hidden, logits, strength=None):
        """Show predicted changes to each answer logit for one captured prompt."""
        hidden, logits = np.asarray(hidden), np.asarray(logits)
        if hidden.shape != (self.delta.shape[1],) or logits.shape != (
            len(self.token_ids),
        ):
            raise ValueError("Supply one hidden state and its ordered answer logits")
        after = self.scores(hidden, logits, strength)
        return [
            {
                "token_id": t,
                "before": float(a),
                "change": float(b - a),
                "after": float(b),
            }
            for t, a, b in zip(self.token_ids, logits, after)
        ]

    @contextmanager
    def installed(self, model, *, checkpoint, strength=None):
        """Install an independent decoding head, including when input/output weights are tied."""
        head = model.get_output_embeddings()
        strength = self.strength if strength is None else strength
        ids = list(self.token_ids)
        if (
            checkpoint != self.checkpoint
            or not isinstance(head, nn.Linear)
            or self.delta.shape != (len(ids), head.in_features)
            or not self.delta.isfinite().all()
            or not np.isfinite(strength)
            or row_digest(head.weight, ids) != self.source_digest
        ):
            raise ValueError("Edit and target head are incompatible")
        if strength == 0:
            yield model
            return
        replacement = nn.Linear(
            head.in_features,
            head.out_features,
            bias=head.bias is not None,
            device="meta",
        )
        w = head.weight.detach().clone()
        w[ids] = (w[ids].float() + strength * self.delta.to(w.device)).to(w.dtype)
        replacement.weight = nn.Parameter(w, requires_grad=False)
        replacement.bias = head.bias
        replacement.train(head.training)
        model.set_output_embeddings(replacement)
        try:
            yield model
        finally:
            model.set_output_embeddings(head)

    def save(self, path):
        save_tensors(
            path,
            {"delta": self.delta.cpu().contiguous()},
            metadata={
                "format": "literal-answer-edit-v1" if self.answer_sequences else "answer-edit-v1",
                "answer_sequences": json.dumps(self.answer_sequences),
                "labels": json.dumps(self.labels),
                "strength": json.dumps(self.strength),
                "token_ids": json.dumps(self.token_ids),
                "source_digest": self.source_digest,
                "checkpoint": self.checkpoint,
            },
        )

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            return cls._from_file(f)

    @classmethod
    def _from_file(cls, f):
        m = f.metadata() or {}
        if m.get("format") not in (None, "answer-edit-v1", "literal-answer-edit-v1") or "token_ids" not in m:
            raise ValueError("Unsupported answer edit format")
        return cls(
            tuple(json.loads(m["token_ids"])), f.get_tensor("delta"),
            m["source_digest"], m["checkpoint"],
            tuple(json.loads(m["labels"])) if "format" in m else (),
            json.loads(m["strength"]) if "format" in m else 1.0,
            tuple(map(tuple, json.loads(m["answer_sequences"]))) if m.get("format") == "literal-answer-edit-v1" else (),
        )
