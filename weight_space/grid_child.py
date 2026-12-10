"""A fixed convolutional grid network whose entire task state is numeric weights."""

import json
import math

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from .edit_io import save_tensors


class GridChild(nn.Module):
    """Ten colors, one 3x3 convolution, ReLU, and a per-cell linear readout."""

    def __init__(self):
        super().__init__()
        self.local = nn.Conv2d(10, 10, 3, padding=1)
        self.readout = nn.Conv2d(10, 10, 1)

    def forward(self, grid):
        grid = torch.as_tensor(grid, device=self.local.weight.device)
        if grid.ndim != 2 or not grid.numel() or grid.dtype != torch.long:
            raise ValueError("Expected a nonempty rectangular grid of integer color IDs")
        colors = F.one_hot(grid, 10).permute(2, 0, 1).to(self.local.weight.dtype)
        return self.readout(self.local(colors).relu())

    @torch.inference_mode()
    def predict(self, grid):
        return self(grid).argmax(dim=0).tolist()

    @staticmethod
    def writer_prompt(examples):
        pairs = [{"input": row["input"], "output": row["output"]} for row in examples]
        return (
            "Write all weights of a fixed same-size grid predictor from these worked examples. "
            "Input is one-hot color channels 0..9. PyTorch cross-correlation with zero padding "
            "(off-grid channels are all zero), then ReLU, then a 1x1 convolution. "
            "Output is the argmax color at each cell; ties go to the lowest ID. "
            "Reply with one JSON object with exactly these keys and tensor shapes: "
            "local.weight [10,10,3,3], local.bias [10], readout.weight [10,10,1,1], "
            "readout.bias [10]. Each value is a list of nonzero entries, each entry "
            "[index0,...,indexN,value] in output-channel, input-channel, row, column order "
            "(bias uses just output-channel). All omitted coordinates equal zero. "
            "Only numeric coordinates and values. No code.\nExamples:\n" + json.dumps(pairs)
        )

    @classmethod
    @torch.no_grad()
    def from_weights(cls, payload):
        if isinstance(payload, str):
            payload = json.loads(payload)
        child = cls()
        params = dict(child.named_parameters())
        if not isinstance(payload, dict) or payload.keys() != params.keys():
            raise ValueError(f"Expected tensors {list(params)}")
        for name, param in params.items():
            param.zero_()
            seen = set()
            for entry in payload[name]:
                if not isinstance(entry, list) or len(entry) != param.ndim + 1:
                    raise ValueError(f"Invalid coordinate for {name}")
                indices, value = tuple(entry[:-1]), entry[-1]
                if any(type(i) is not int or not 0 <= i < n for i, n in zip(indices, param.shape)):
                    raise ValueError(f"Index outside {name}")
                if indices in seen or type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f"Invalid or duplicate weight for {name}")
                seen.add(indices)
                param[indices] = value
        return child.eval().requires_grad_(False)

    def save(self, path):
        save_tensors(path, {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
                     {"format": "grid-child-v1"})

    @classmethod
    def load(cls, path):
        with safe_open(str(path), framework="pt") as f:
            if (f.metadata() or {}).get("format") != "grid-child-v1":
                raise ValueError("Unsupported grid child")
            child = cls()
            child.load_state_dict({k: f.get_tensor(k) for k in f.keys()})
        return child.eval().requires_grad_(False)
