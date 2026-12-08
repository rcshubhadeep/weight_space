from contextlib import contextmanager

import torch
from torch import nn


class FittedMap(nn.Module):
    def __init__(self, center, bias, encoder, decoder):
        super().__init__()
        for name, value in (
            ("center", center),
            ("bias", bias),
            ("encoder", encoder),
            ("decoder", decoder),
        ):
            self.register_buffer(name, value.contiguous())

    def forward(self, x):
        return (
            self.bias + ((x.float() - self.center) @ self.encoder) @ self.decoder
        ).to(x.dtype)


class LowRankMap(FittedMap):
    def __init__(self, x, y, *, rank=32, penalty=0.1, seed=421):
        if (
            x.ndim != 2
            or y.ndim != 2
            or len(x) != len(y)
            or not 1 <= rank <= min(y.shape)
            or penalty <= 0
        ):
            raise ValueError(
                "Supply paired matrices, a feasible rank, and positive penalty"
            )
        x, y = x.float(), y.float()
        xm, ym = x.mean(0), y.mean(0)
        x, y = x - xm, y - ym
        with torch.random.fork_rng(devices=[x.device] if x.is_cuda else []):
            torch.random.default_generator.manual_seed(seed)
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    torch.cuda.manual_seed(seed)
            basis = torch.pca_lowrank(
                y, q=min(rank + 8, *y.shape), center=False, niter=4
            )[2][:, :rank]
        gram = x.T @ x
        gram.diagonal().add_(penalty * gram.diagonal().mean().clamp_min(1e-12))
        weights = torch.linalg.solve(gram, x.T @ (y @ basis))
        super().__init__(xm, ym, weights, basis.T)


@contextmanager
def replace_layers(layers, start, replacements):
    """Temporarily install a contiguous sequence and restore original layer objects."""
    replacements = list(replacements)
    if start < 0 or not replacements or start + len(replacements) > len(layers):
        raise ValueError("Invalid layer span")
    original = list(layers[start : start + len(replacements)])
    try:
        for index, layer in enumerate(replacements, start):
            layers[index] = layer
        yield
    finally:
        for index, layer in enumerate(original, start):
            layers[index] = layer
