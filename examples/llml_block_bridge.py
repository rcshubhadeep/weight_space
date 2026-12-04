"""Replace LFM3 blocks 10..13 and evaluate next-token prediction on BoolQ passages."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from examples.family import Teacher


class Bridge(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        self.weights = weights

    def forward(self, x, **kwargs):
        if self.weights is None:
            return x
        center, bias, encoder, decoder = self.weights
        return (x.float() + bias + ((x.float() - center) @ encoder) @ decoder).to(x.dtype)


@contextmanager
def replace(layers, bridge, start=10, stop=14):
    original = list(layers[start:stop])
    try:
        for i in range(start, stop):
            layers[i] = bridge if i == start else Bridge()
        yield
    finally:
        for i, layer in enumerate(original, start):
            layers[i] = layer


def sample(texts, tokenizer, excluded):
    unique = sorted(set(texts) - excluded)
    random.Random(317).shuffle(unique)
    rows = []
    for text in unique:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) >= 65:
            rows.append(tokens[:65])
        if len(rows) == 64:
            return torch.tensor(rows, device="cuda")
    raise ValueError("Too few passages")


@torch.no_grad()
def fit_bridge(model, train, start=10, stop=14):
    layers = model.model.layers
    inputs, outputs = [], []
    hooks = [layers[start].register_forward_pre_hook(lambda m, a: inputs.append(a[0].detach())),
             layers[stop-1].register_forward_hook(lambda m, a, out: outputs.append(out.detach()))]
    try:
        for batch in train.split(4):
            model.model(batch[:, :-1], use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    x = torch.cat(inputs).flatten(0, 1).float()
    delta = torch.cat(outputs).flatten(0, 1).float() - x
    center, bias = x.mean(0), delta.mean(0)
    x -= center
    delta -= bias
    # Learn 32 dominant residual directions and predict their coefficients from x.
    _, _, basis = torch.pca_lowrank(delta, q=40, center=False, niter=4)
    basis = basis[:, :32]
    gram = x.T @ x
    penalty = 0.1 * gram.diag().mean()
    gram.diagonal().add_(penalty)
    encoder = torch.linalg.solve(gram, x.T @ (delta @ basis))
    return center, bias, encoder, basis.T


@torch.inference_mode()
def run(model_path):
    torch.manual_seed(317)
    teacher = Teacher(model_path, "cuda")
    model = teacher.model
    layers = model.model.layers
    def passages(split):
        path = Path("artifacts/boolq/data") / f"{split}-00000-of-00001.parquet"
        return pq.read_table(path, columns=["passage"]).column(0).to_pylist()
    validation = passages("validation")
    train = sample(passages("train"), teacher.tokenizer, set(validation))
    test = sample(validation, teacher.tokenizer, set())
    weights = fit_bridge(model, train)
    results = {}
    for name in ("intact", "skip", "bridge"):
        def evaluate():
            losses, predictions = [], []
            for batch in test.split(2):
                logits = model(batch[:, :-1], use_cache=False).logits.float()
                losses.append(F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1),
                                               reduction="none").reshape(-1, 64).cpu())
                predictions.append(logits.argmax(-1).cpu())
            return torch.cat(losses), torch.cat(predictions)
        if name == "intact":
            losses, original = evaluate()
            pred = original
        else:
            with replace(layers, Bridge(weights if name == "bridge" else None)):
                losses, pred = evaluate()
        if name == "skip":
            skip_loss = losses
        results[name] = dict(nll=losses.mean().item(), perplexity=losses.mean().exp().item(),
                             correct=int((pred == test[:, 1:].cpu()).sum()),
                             agrees_with_intact=int((pred == original).sum()))
        if name == "bridge":
            results[name]["passages_better_than_skip"] = int((losses.mean(1) < skip_loss.mean(1)).sum())
    return dict(checkpoint=model_path.name, fit_passages=64, test_passages=64,
                positions=4096, removed_blocks=[10, 11, 12, 13], rank=32, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.model), indent=2))
