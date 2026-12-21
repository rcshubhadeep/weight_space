from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch.nn import functional as F

from weight_space import TwoSpeedMemory, TwoSpeedProgram


class TwoSpeedMemoryTests(unittest.TestCase):
    def test_xor_in_text_conditional_exception(self):
        """Separates an in-vector XOR swap where no external context flag is supplied."""
        a_cons = F.normalize(torch.tensor([1.0, 0.0, 0.8, 0.0]), dim=0)
        a_ent = F.normalize(torch.tensor([1.0, 0.0, 0.0, 0.8]), dim=0)
        b_cons = F.normalize(torch.tensor([0.0, 1.0, 0.8, 0.0]), dim=0)
        b_ent = F.normalize(torch.tensor([0.0, 1.0, 0.0, 0.8]), dim=0)

        xs = torch.stack([a_cons, b_cons, a_ent, b_ent]).repeat(4, 1)
        ys = torch.tensor([0, 1, 1, 0] * 4)

        mem = TwoSpeedMemory.from_warmup(["Q0", "Q1"], xs, ys, per_class_cones=2)
        self.assertEqual(mem.predict(a_cons), "Q0")
        self.assertEqual(mem.predict(b_cons), "Q1")
        self.assertEqual(mem.predict(a_ent), "Q1")
        self.assertEqual(mem.predict(b_ent), "Q0")

    def test_one_off_exception_suppresses_then_recovers_without_corrupting(self):
        """A single outlier mutes advice immediately without flipping cortical prediction."""
        e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        xs = torch.stack([e0, e1]).repeat(10, 1)
        ys = torch.tensor([0, 1] * 10)

        mem = TwoSpeedMemory.from_warmup(["Q0", "Q1"], xs, ys, threshold=0.2, confirm_k=3)
        self.assertEqual(mem.advise(e0), "Q0")

        status = mem.observe(e0, "Q1")
        self.assertEqual(status, "buffered_surprise")
        self.assertEqual(mem.predict(e0), "Q0")
        self.assertIsNone(mem.advise(e0))

        status2 = mem.observe(e0, "Q0")
        self.assertEqual(status2, "confirmed")
        self.assertEqual(mem.advise(e0), "Q0")

    def test_mixed_boundary_refines_without_false_supersession_thrashing(self):
        """Alternating labels in an overlapping cone refine boundary rather than superseding."""
        e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        xs = torch.stack([e0, e1]).repeat(8, 1)
        ys = torch.tensor([0, 1] * 8)
        mem = TwoSpeedMemory.from_warmup(["Q0", "Q1"], xs, ys, confirm_k=3)

        # Alternating Q1, Q0, Q1 near e0 should NOT trigger unanimous supersession.
        mem.observe(F.normalize(torch.tensor([1.0, 0.1, 0.1, 0.0]), dim=0), "Q1")
        mem.observe(e0, "Q0")
        st = mem.observe(F.normalize(torch.tensor([1.0, 0.1, 0.2, 0.0]), dim=0), "Q1")
        self.assertEqual(st, "refined_boundary")
        self.assertEqual(len(mem.supersessions), 0)

    def test_policy_shift_supersedes_inertia_while_preserving_quiet_skill(self):
        """Overrides 60 old votes after 3 unanimous shift items while keeping a quiet topic intact."""
        t_shift = torch.tensor([1.0, 0.0, 0.0, 0.0])
        t_quiet = torch.tensor([0.0, 1.0, 0.0, 0.0])
        t_other = torch.tensor([0.0, 0.0, 1.0, 0.0])

        xs = torch.stack([t_shift] * 60 + [t_quiet] * 10 + [t_other] * 20)
        ys = torch.tensor([0] * 60 + [1] * 10 + [2] * 20)
        mem = TwoSpeedMemory.from_warmup(["Q0", "Q1", "Q2"], xs, ys, confirm_k=3)

        self.assertEqual(mem.predict(t_shift), "Q0")
        self.assertEqual(mem.predict(t_quiet), "Q1")

        s1 = mem.observe(F.normalize(torch.tensor([1.0, 0.05, 0.0, 0.0]), dim=0), "Q2")
        self.assertEqual(s1, "buffered_surprise")
        s2 = mem.observe(F.normalize(torch.tensor([1.0, -0.05, 0.0, 0.0]), dim=0), "Q2")
        self.assertIn(s2, ("refined_boundary", "buffered_surprise"))
        s3 = mem.observe(F.normalize(torch.tensor([1.0, 0.02, 0.0, 0.0]), dim=0), "Q2")
        self.assertEqual(s3, "superseded")

        self.assertEqual(mem.predict(t_shift), "Q2")
        self.assertEqual(mem.predict(t_quiet), "Q1")
        self.assertEqual(mem.predict(t_other), "Q2")
        self.assertEqual(len(mem.supersessions), 1)

    def test_save_load_and_explain(self):
        xs = torch.eye(4).repeat(3, 1)
        ys = torch.tensor([0, 1, 2, 0] * 3)
        mem = TwoSpeedMemory.from_warmup(["A", "B", "C"], xs, ys, threshold=0.1)
        prog = mem.compile()
        info = prog.explain(xs[1])
        self.assertEqual(info["action"], "B")
        self.assertGreater(info["margin"], 0.0)

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "memlet.safetensors"
            prog.save(path)
            reloaded = TwoSpeedProgram.load(path)
            self.assertEqual(reloaded.actions, prog.actions)
            self.assertTrue(torch.equal(reloaded.weights, prog.weights))
            self.assertTrue(torch.equal(reloaded.detectors, prog.detectors))
            self.assertEqual(reloaded.advise(xs[1]), prog.advise(xs[1]))


if __name__ == "__main__":
    unittest.main()
