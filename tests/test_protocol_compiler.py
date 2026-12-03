import unittest

import torch

from examples.protocol_compiler import interpolate


class ProtocolCompilerTests(unittest.TestCase):
    def test_minimum_norm_and_protected_prefix(self):
        h = torch.tensor([[1., 0., 1.], [0., 1., 0.]])
        d = torch.tensor([[4., -2.], [0., 0.]])
        w, _ = interpolate(h, d)
        torch.testing.assert_close(h @ w.T, d)
        # The third independent direction is unconstrained.
        null = torch.tensor([[1., 0., -1.], [0., 0., 0.]])
        torch.testing.assert_close(h @ (w + null).T, d)
        self.assertGreater(float((w + null).norm()), float(w.norm()))

    def test_conflicting_hidden_states(self):
        with self.assertRaises(ValueError):
            interpolate(torch.ones(2, 3), torch.tensor([[0.], [1.]]))
