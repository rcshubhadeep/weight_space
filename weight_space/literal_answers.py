"""Fit answer rows at every token of a literal class name and score complete answers."""

from dataclasses import replace

import numpy as np
import torch
from torch import nn

from .language import AnswerEdit
from .strategies import ridge_weights


def _sequences(tokenizer, labels):
    eos = tokenizer.eos_token_id
    if eos is None or len(labels) < 2 or any(not isinstance(s, str) or not s for s in labels):
        raise ValueError("Supply at least two nonempty label names and a tokenizer with EOS")
    names = [tuple(tokenizer.encode(" " + s, add_special_tokens=False)) for s in labels]
    if any(not name or eos in name for name in names) or len(set(names)) != len(names):
        raise ValueError("Literal names must have distinct, nonempty token sequences without EOS")
    return tuple(name + (eos,) for name in names)


def label_prompt_ids(tokenizer, labels, text, demonstrations=()):
    """Render the literal-label task with optional labeled Record demonstrations."""
    excerpt = tokenizer.decode(tokenizer.encode(text, add_special_tokens=False)[:384])
    menu = ", ".join(labels)
    instruction = f"Classify the text. Choose from: {menu}. Answer with the exact class name."
    parts = [instruction]
    for example in demonstrations:
        if example.label not in labels:
            raise ValueError(f"Unknown demonstration label: {example.label!r}")
        snippet = tokenizer.decode(tokenizer.encode(example.text, add_special_tokens=False)[:64])
        parts.append(f"Example text: {snippet}\nAnswer: {example.label}")
    parts.append(f"Text: {excerpt}")
    content = "\n".join(parts)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    ) + "Answer:"
    return tokenizer.encode(prompt, add_special_tokens=False)


@torch.inference_mode()
def fit_label_edit(model, tokenizer, labels, records, *, checkpoint, penalty=0.1, solver=ridge_weights):
    """Teacher-force each gold literal answer, then use the existing answer-row solver."""
    head = model.get_output_embeddings()
    if model.training or not isinstance(head, nn.Linear):
        raise ValueError("Use an eval-mode model with a linear output head")
    labels = tuple(labels)
    sequences = _sequences(tokenizer, labels)
    by_label = dict(zip(labels, sequences))
    ids = tuple(dict.fromkeys(token for seq in sequences for token in seq))
    row_index = {token: i for i, token in enumerate(ids)}
    device = model.get_input_embeddings().weight.device
    hidden, logits, targets = [], [], []
    for record in records:
        if record.label not in by_label:
            raise ValueError(f"Unknown training label: {record.label!r}")
        answer = by_label[record.label]
        tokens = label_prompt_ids(tokenizer, labels, record.text) + list(answer[:-1])

        def capture(module, args):
            hidden.append(args[0][0, -len(answer):].float().cpu().numpy())

        handle = head.register_forward_pre_hook(capture)
        try:
            out = model(input_ids=torch.tensor([tokens], device=device),
                        use_cache=False, logits_to_keep=len(answer))
        finally:
            handle.remove()
        logits.append(out.logits[0][:, list(ids)].float().cpu().numpy())
        targets.extend(row_index[t] for t in answer)
    if not targets:
        raise ValueError("Supply labeled fitting records")
    fitted = AnswerEdit.fit(model, ids, np.concatenate(hidden), np.concatenate(logits),
                            targets, checkpoint=checkpoint, penalty=penalty, solver=solver)
    return replace(fitted, labels=labels, answer_sequences=sequences)


@torch.inference_mode()
def score_labels(model, tokenizer, edit, texts, *, demonstrations=()):
    """Return summed full-vocabulary log probabilities, including EOS, in saved label order.

    The caller chooses the active head. Each text is encoded once. Its KV cache is
    shared as the starting point for one batched forward over the candidate suffixes.
    """
    if model.training or _sequences(tokenizer, edit.labels) != edit.answer_sequences:
        raise ValueError("Use eval mode and the tokenizer used to fit this literal edit")
    device = model.get_input_embeddings().weight.device
    answers = edit.answer_sequences
    lengths = torch.tensor([len(seq) for seq in answers], device=device)
    width = max(map(len, answers))
    tokens = torch.tensor([seq + (tokenizer.eos_token_id,) * (width - len(seq))
                           for seq in answers], device=device)
    mask = torch.arange(1, width, device=device) < lengths[:, None]
    scores = []
    demonstrations = tuple(demonstrations)
    for text in texts:
        prefix = torch.tensor([label_prompt_ids(tokenizer, edit.labels, text, demonstrations)], device=device)
        out = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        first = out.logits[0, -1].float().log_softmax(-1)[tokens[:, 0]]
        cache = out.past_key_values
        cache.batch_repeat_interleave(len(answers))
        suffix = model(input_ids=tokens[:, :-1], past_key_values=cache, use_cache=True)
        # Right padding follows the answer and cannot affect a scored causal position.
        logp = suffix.logits.float().log_softmax(-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)
        scores.append((first + logp.masked_fill(~mask, 0).sum(-1)).cpu().numpy())
        del suffix, out, cache
    return np.array(scores, dtype=np.float32).reshape(-1, len(answers))
