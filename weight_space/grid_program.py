"""Composable grid networks whose architecture and weights a writer model supplies.

A program is a list of steps applied to a [channels, height, width] tensor. The input
is the one-hot encoding of an ARC grid (10 color channels). Parameter-free steps move,
tile or summarize the tensor; ``conv`` steps carry every learned number. The final
tensor must have 10 channels and its per-cell argmax is the predicted color. Because
the whole program is differentiable in its conv weights, the same architecture can be
used with written weights, random weights trained by gradient descent, or written
weights refined by gradient descent.
"""

import copy
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

COLORS = 10
MAX_OUTPUT_SIDE = 30
MAX_CELLS = 12_000
MAX_PARAMETERS = 250_000
KERNELS = (1, 3, 5, 7)

GEOMETRIC = {
    "identity": "unchanged",
    "rot90": "rotate 90 degrees counterclockwise; [H,W] -> [W,H]",
    "rot180": "rotate 180 degrees",
    "rot270": "rotate 90 degrees clockwise; [H,W] -> [W,H]",
    "flip_h": "mirror left-right (column j -> W-1-j)",
    "flip_v": "mirror top-bottom (row i -> H-1-i)",
    "transpose": "out[i][j] = in[j][i]; [H,W] -> [W,H]",
    "anti_transpose": "out[i][j] = in[H-1-j][W-1-i]; [H,W] -> [W,H]",
}

# Features that append one channel per existing channel, in the existing channel order.
CHANNEL_FEATURES = {
    "global_mean": "mean of the channel over the whole grid, broadcast to every cell",
    "global_max": "max of the channel over the whole grid, broadcast",
    "row_mean": "mean of the channel over the cell's row, broadcast along the row",
    "row_max": "max of the channel over the cell's row",
    "col_mean": "mean of the channel over the cell's column",
    "col_max": "max of the channel over the cell's column",
    "cummax_down": "max over this cell and every cell above it in the column (values extend downward)",
    "cummax_up": "max over this cell and every cell below it (values extend upward)",
    "cummax_right": "max over this cell and every cell to its left (values extend rightward)",
    "cummax_left": "max over this cell and every cell to its right (values extend leftward)",
    "flip_h": "the channel mirrored left-right",
    "flip_v": "the channel mirrored top-bottom",
    "rot180": "the channel rotated 180 degrees",
    "transpose": "the channel transposed (square tensors only)",
}

# Features that append exactly one channel.
SCALAR_FEATURES = {
    "row_index": "row number i (0 at top)",
    "col_index": "column number j (0 at left)",
    "row_from_bottom": "H-1-i",
    "col_from_right": "W-1-j",
    "height": "H at every cell",
    "width": "W at every cell",
    "row_parity": "i mod 2",
    "col_parity": "j mod 2",
    "border": "1 on the outermost ring of cells, else 0",
    "ones": "1 everywhere",
    "channel_max": "max over all current channels at the cell",
    "channel_sum": "sum over all current channels at the cell",
}


def _geometric(x, kind):
    if kind == "identity":
        return x
    if kind == "rot90":
        return torch.rot90(x, 1, (1, 2))
    if kind == "rot180":
        return torch.rot90(x, 2, (1, 2))
    if kind == "rot270":
        return torch.rot90(x, 3, (1, 2))
    if kind == "flip_h":
        return x.flip(2)
    if kind == "flip_v":
        return x.flip(1)
    if kind == "transpose":
        return x.transpose(1, 2)
    if kind == "anti_transpose":
        return torch.rot90(x, 2, (1, 2)).transpose(1, 2)
    raise ValueError(f"Unknown geometric kind {kind!r}")


def _channel_feature(x, name):
    if name == "global_mean":
        return x.mean((1, 2), keepdim=True).expand_as(x)
    if name == "global_max":
        return x.amax((1, 2), keepdim=True).expand_as(x)
    if name == "row_mean":
        return x.mean(2, keepdim=True).expand_as(x)
    if name == "row_max":
        return x.amax(2, keepdim=True).expand_as(x)
    if name == "col_mean":
        return x.mean(1, keepdim=True).expand_as(x)
    if name == "col_max":
        return x.amax(1, keepdim=True).expand_as(x)
    if name == "cummax_down":
        return torch.cummax(x, 1).values
    if name == "cummax_up":
        return torch.cummax(x.flip(1), 1).values.flip(1)
    if name == "cummax_right":
        return torch.cummax(x, 2).values
    if name == "cummax_left":
        return torch.cummax(x.flip(2), 2).values.flip(2)
    if name in ("flip_h", "flip_v", "rot180"):
        return _geometric(x, name)
    if name == "transpose":
        if x.shape[1] != x.shape[2]:
            raise ValueError("Feature 'transpose' needs a square tensor")
        return x.transpose(1, 2)
    raise ValueError(f"Unknown feature {name!r}")


def _scalar_feature(x, name):
    _, h, w = x.shape
    rows = torch.arange(h, dtype=x.dtype, device=x.device)[:, None].expand(h, w)
    cols = torch.arange(w, dtype=x.dtype, device=x.device)[None, :].expand(h, w)
    if name == "row_index":
        out = rows
    elif name == "col_index":
        out = cols
    elif name == "row_from_bottom":
        out = h - 1 - rows
    elif name == "col_from_right":
        out = w - 1 - cols
    elif name == "height":
        out = torch.full_like(rows, h)
    elif name == "width":
        out = torch.full_like(rows, w)
    elif name == "row_parity":
        out = rows % 2
    elif name == "col_parity":
        out = cols % 2
    elif name == "border":
        out = ((rows == 0) | (cols == 0) | (rows == h - 1) | (cols == w - 1)).to(x.dtype)
    elif name == "ones":
        out = torch.ones_like(rows)
    elif name == "channel_max":
        out = x.amax(0)
    elif name == "channel_sum":
        out = x.sum(0)
    else:
        raise ValueError(f"Unknown feature {name!r}")
    return out[None]


def _int(step, key, low, high, default=None):
    value = step.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"Step {step.get('op')!r}: {key} must be an integer in [{low}, {high}]")
    return value


def _steps(spec):
    if isinstance(spec, str):
        spec = json.loads(spec)
    steps = spec.get("program") if isinstance(spec, dict) else spec
    if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
        raise ValueError("Expected a JSON object with a 'program' list of step objects")
    return steps


@torch.no_grad()
def _load_sparse(param, entries, label):
    param.zero_()
    if entries is None:
        return
    if not isinstance(entries, list):
        raise ValueError(f"{label} must be a list of [indices..., value] entries")
    seen = set()
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != param.ndim + 1:
            raise ValueError(f"{label}: each entry needs {param.ndim} indices and a value, got {entry!r}")
        index, value = tuple(entry[:-1]), entry[-1]
        if any(type(i) is not int or not 0 <= i < n for i, n in zip(index, param.shape)):
            raise ValueError(f"{label}: index {list(index)} outside shape {list(param.shape)}")
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{label}: value {value!r} is not a finite number")
        if index in seen:
            raise ValueError(f"{label}: duplicate index {list(index)}")
        seen.add(index)
        param[index] = value


def _sparse(param):
    data = param.detach().cpu()
    return [[*map(int, idx), float(data[tuple(idx)])] for idx in torch.nonzero(data).tolist()]


class GridProgram(nn.Module):
    """Build a grid network from a program spec.

    ``weights='spec'`` loads the sparse conv entries in the spec (omitted entries are
    zero). ``weights='random'`` ignores them and keeps PyTorch's default initialization,
    which gives the same architecture for a gradient-descent comparison.
    """

    def __init__(self, spec, weights="spec"):
        super().__init__()
        if weights not in ("spec", "random"):
            raise ValueError("weights must be 'spec' or 'random'")
        self.steps = copy.deepcopy(_steps(spec))
        self.convs = nn.ModuleDict()
        self.activations = {}
        channels = COLORS
        for index, step in enumerate(self.steps):
            op = step.get("op")
            if op == "geometric":
                if step.get("kind") not in GEOMETRIC:
                    raise ValueError(f"Step {index}: geometric kind must be one of {list(GEOMETRIC)}")
            elif op == "tile":
                rows = _int(step, "rows", 1, 30)
                cols = _int(step, "cols", 1, 30)
                kinds = step.get("kinds")
                if kinds is not None:
                    if (not isinstance(kinds, list) or len(kinds) != rows
                            or any(not isinstance(r, list) or len(r) != cols for r in kinds)
                            or any(k not in GEOMETRIC for r in kinds for k in r)):
                        raise ValueError(f"Step {index}: tile kinds must be a {rows}x{cols} list of geometric kinds")
            elif op in ("upscale", "block_pool"):
                _int(step, "rows", 1, 30)
                _int(step, "cols", 1, 30)
                if op == "block_pool" and step.get("mode", "mean") not in ("mean", "max"):
                    raise ValueError(f"Step {index}: block_pool mode must be 'mean' or 'max'")
            elif op == "features":
                names = step.get("names")
                if not isinstance(names, list) or not names:
                    raise ValueError(f"Step {index}: features needs a nonempty 'names' list")
                added = 0
                for name in names:
                    if name in CHANNEL_FEATURES:
                        added += channels
                    elif name in SCALAR_FEATURES:
                        added += 1
                    else:
                        raise ValueError(f"Step {index}: unknown feature {name!r}")
                channels += added
            elif op == "multiply":
                pairs = step.get("pairs")
                if (not isinstance(pairs, list) or not pairs
                        or any(not isinstance(p, list) or len(p) != 2 for p in pairs)
                        or any(type(i) is not int or not 0 <= i < channels for p in pairs for i in p)):
                    raise ValueError(f"Step {index}: multiply needs 'pairs' of channel indices below {channels}")
                channels += len(pairs)
            elif op == "select":
                keep = step.get("channels")
                if (not isinstance(keep, list) or not keep
                        or any(type(i) is not int or not 0 <= i < channels for i in keep)):
                    raise ValueError(f"Step {index}: select needs 'channels' indices below {channels}")
                channels = len(keep)
            elif op == "conv":
                out = _int(step, "out", 1, 512)
                kernel = step.get("kernel", 1)
                if kernel not in KERNELS:
                    raise ValueError(f"Step {index}: kernel must be one of {KERNELS}")
                activation = step.get("activation", "none")
                if activation not in ("relu", "none"):
                    raise ValueError(f"Step {index}: activation must be 'relu' or 'none'")
                conv = nn.Conv2d(channels, out, kernel, padding=kernel // 2)
                if weights == "spec":
                    _load_sparse(conv.weight, step.get("weight"), f"step {index} weight [out,in,dy,dx]")
                    _load_sparse(conv.bias, step.get("bias"), f"step {index} bias [out]")
                self.convs[str(index)] = conv
                self.activations[str(index)] = activation
                channels = out
            else:
                raise ValueError(f"Step {index}: unknown op {op!r}")
        if channels != COLORS:
            raise ValueError(f"The program ends with {channels} channels; it must end with {COLORS}")
        if self.parameter_count() > MAX_PARAMETERS:
            raise ValueError(f"{self.parameter_count()} parameters exceeds the limit {MAX_PARAMETERS}")

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, grid):
        device = next(self.parameters(), torch.empty(0)).device
        grid = torch.as_tensor(grid, dtype=torch.long, device=device)
        if grid.ndim != 2 or not grid.numel() or grid.min() < 0 or grid.max() >= COLORS:
            raise ValueError("Expected a nonempty rectangular grid of colors 0..9")
        x = F.one_hot(grid, COLORS).permute(2, 0, 1).float()
        for index, step in enumerate(self.steps):
            op = step["op"]
            if op == "geometric":
                x = _geometric(x, step["kind"])
            elif op == "tile":
                kinds = step.get("kinds") or [["identity"] * step["cols"] for _ in range(step["rows"])]
                tiles = [[_geometric(x, k) for k in row] for row in kinds]
                shapes = {t.shape for row in tiles for t in row}
                if len(shapes) != 1:
                    raise ValueError(f"Step {index}: tile kinds give tiles of different shapes")
                x = torch.cat([torch.cat(row, 2) for row in tiles], 1)
            elif op == "upscale":
                x = x.repeat_interleave(step["rows"], 1).repeat_interleave(step["cols"], 2)
            elif op == "block_pool":
                r, c = step["rows"], step["cols"]
                if x.shape[1] % r or x.shape[2] % c:
                    raise ValueError(f"Step {index}: tensor {list(x.shape[1:])} is not divisible into {r}x{c} blocks")
                pool = F.max_pool2d if step.get("mode", "mean") == "max" else F.avg_pool2d
                x = pool(x[None], (r, c))[0]
            elif op == "features":
                parts = [x]
                for name in step["names"]:
                    parts.append(_channel_feature(x, name) if name in CHANNEL_FEATURES else _scalar_feature(x, name))
                x = torch.cat(parts, 0)
            elif op == "multiply":
                x = torch.cat([x] + [(x[i] * x[j])[None] for i, j in step["pairs"]], 0)
            elif op == "select":
                x = x[step["channels"]]
            elif op == "conv":
                x = self.convs[str(index)](x[None])[0]
                if self.activations[str(index)] == "relu":
                    x = x.relu()
            if x.shape[1] * x.shape[2] > MAX_CELLS:
                raise ValueError(f"Step {index}: tensor {list(x.shape[1:])} is too large")
        if max(x.shape[1:]) > MAX_OUTPUT_SIDE:
            raise ValueError(f"Output {list(x.shape[1:])} exceeds {MAX_OUTPUT_SIDE} cells per side")
        return x

    @torch.inference_mode()
    def predict(self, grid):
        return self(grid).argmax(0).tolist()

    def to_spec(self, **extra):
        """The program with the current weights, in the same sparse format a writer uses."""
        steps = []
        for index, step in enumerate(self.steps):
            step = {k: v for k, v in step.items() if k not in ("weight", "bias")}
            if step["op"] == "conv":
                conv = self.convs[str(index)]
                step["weight"] = _sparse(conv.weight)
                step["bias"] = _sparse(conv.bias)
            steps.append(step)
        return {**extra, "program": steps}


def architecture(spec):
    """The spec with every numeric weight removed."""
    return {"program": [{k: v for k, v in s.items() if k not in ("weight", "bias")} for s in _steps(spec)]}


GENERIC_CONV = {
    "program": [
        {"op": "conv", "out": 32, "kernel": 3, "activation": "relu"},
        {"op": "conv", "out": 32, "kernel": 3, "activation": "relu"},
        {"op": "conv", "out": 10, "kernel": 1},
    ]
}


def score(program, pairs):
    """Exact pair count, matching cells and total cells over input/output pairs."""
    exact = cells = total = 0
    for pair in pairs:
        target = pair["output"]
        total += len(target) * len(target[0])
        try:
            predicted = program.predict(pair["input"])
        except ValueError:
            continue
        if len(predicted) == len(target) and len(predicted[0]) == len(target[0]):
            matched = sum(p == t for pr, tr in zip(predicted, target) for p, t in zip(pr, tr))
            cells += matched
            exact += matched == len(target) * len(target[0])
    return {"exact": exact, "pairs": len(pairs), "cells": cells, "total_cells": total}


def fit(program, pairs, *, steps=400, lr=0.01, seed=0):
    """Gradient descent on worked pairs. Stops as soon as every pair is exact.

    Returns a record of the fit, or one with ``trained: False`` when the program has no
    weights or its output shapes cannot match the targets.
    """
    torch.manual_seed(seed)
    params = [p for p in program.parameters() if p.requires_grad]
    if not params:
        return {"trained": False, "reason": "no parameters", "steps": 0}
    targets = [torch.tensor(p["output"]) for p in pairs]
    try:
        with torch.no_grad():
            shapes = [tuple(program(p["input"]).shape[1:]) for p in pairs]
    except ValueError as error:
        return {"trained": False, "reason": str(error), "steps": 0}
    if any(s != tuple(t.shape) for s, t in zip(shapes, targets)):
        return {"trained": False, "reason": "output shape differs from target", "steps": 0}
    optimizer = torch.optim.Adam(params, lr=lr)
    step = 0
    for step in range(steps + 1):
        logits = [program(p["input"]) for p in pairs]
        if all(torch.equal(l.argmax(0), t) for l, t in zip(logits, targets)) or step == steps:
            break
        loss = sum(F.cross_entropy(l.reshape(COLORS, -1).T, t.flatten()) for l, t in zip(logits, targets)) / len(pairs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return {"trained": True, "steps": step, "lr": lr, "seed": seed}
