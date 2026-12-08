"""Fit, serialize and reversibly write classification answer rows in a language model."""

import hashlib
import json
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .strategies import ridge_weights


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

    def scores(self, hidden, logits, strength=1.0):
        return logits + strength * (hidden @ self.delta.cpu().numpy().T)

    def explain(self, hidden, logits, strength=1.0):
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
    def installed(self, model, *, checkpoint, strength=1.0):
        """Install an independent decoding head, including when input/output weights are tied."""
        head = model.get_output_embeddings()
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
        save_file(
            {"delta": self.delta.cpu().contiguous()},
            str(path),
            metadata={
                "token_ids": json.dumps(self.token_ids),
                "source_digest": self.source_digest,
                "checkpoint": self.checkpoint,
            },
        )

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            m = f.metadata()
            return cls(
                tuple(json.loads(m["token_ids"])),
                f.get_tensor("delta"),
                m["source_digest"],
                m["checkpoint"],
            )
