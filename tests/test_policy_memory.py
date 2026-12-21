from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from weight_space import PolicyMemlet


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.eye(2)
        self.net = PolicyMemlet.compile(["A","B"], ["left","right"], self.x.repeat(2,1),
                                        [0,0,1,1], [0,1,1,0])

    def test_context_and_reload(self):
        self.assertEqual(self.net.advise(self.x[0], 0), "A")
        self.assertEqual(self.net.advise(self.x[0], 1), "B")
        self.assertIsNone(self.net.advise(torch.zeros(2), 0))
        with self.assertRaises(ValueError):
            self.net.advise(self.x[0], -1)
        with TemporaryDirectory() as directory:
            path = Path(directory)/"policy.safetensors"
            self.net.save(path)
            new = PolicyMemlet.load(path)
            self.assertTrue(torch.equal(new.weights, self.net.weights))
            self.assertEqual(new.advise(self.x[0], 0), "A")

    def test_guard_and_projection(self):
        h = self.net.hidden(self.x[0], 0)
        protected = self.net.hidden(torch.tensor([0.2, 0.8]), 0)
        updated, status = self.net.correct(h, 1, anchors=[protected])
        self.assertEqual(status, "accepted")
        self.assertEqual(updated.advise(self.x[0], 0), "B")
        self.assertEqual(self.net.advise(self.x[0], 0), "A")
        self.assertTrue(torch.allclose(protected @ updated.weights, protected @ self.net.weights))
        self.assertTrue(torch.equal(self.net.scores(self.x[0],1), updated.scores(self.x[0],1)))
        for option, reason in [({"anchors":[h]}, "blocked"), ({"validation":[(h,0)]}, "validation")]:
            rejected, status = self.net.correct(h, 1, **option)
            self.assertIs(rejected, self.net)
            self.assertEqual(status, reason)

    def test_missing_history(self):
        with self.assertRaises(ValueError):
            PolicyMemlet.compile(["A","B"], ["left","right"], self.x, [0,0], [0,1])
