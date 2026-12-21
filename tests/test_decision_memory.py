import unittest

import torch

from weight_space import DecisionMemory
from weight_space.decision_memory import paired


class DecisionTests(unittest.TestCase):
    def setUp(self):
        previous = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous)
        torch.set_num_threads(2)

    def test_past_feedback_only(self):
        m = DecisionMemory()
        with self.assertRaises(ValueError):
            m.rank("hello")
        with self.assertRaises(ValueError):
            m.observe("ignored", [])
        m.observe("broken imports", "lib/imports")
        branch = m.fork()
        branch.observe("vector scaling", ["lib/vector", "lib/math"])
        self.assertEqual(m.compile().actions, ("lib/imports",))
        result = branch.rank("vector scaling")
        self.assertEqual(result.actions, ("lib/imports", "lib/math", "lib/vector"))
        self.assertEqual(result.choices["literal"], ["lib/vector"])
        self.assertEqual(result.choices["retrieval"][0], "lib/math")
        self.assertEqual(result.choices["memlet"], branch.compile().recall("vector scaling"))
        self.assertEqual(branch.rank("unmentioned").choices["literal"], [])

    def test_paired_abstentions(self):
        rows = [dict(a="x", b=None, gold=["x", "y"]), dict(a="z", b="x", gold=["x"]),
                dict(a="z", b="y", gold=["x"])]
        self.assertEqual(paired(rows, "a", "b"),
                         dict(total=3, correct=1, reference=1, fixed=1, broke=1))
