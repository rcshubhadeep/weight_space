import tempfile
import unittest
from pathlib import Path

import torch

from weight_space import ActionMemory


class MemoryTests(unittest.TestCase):
    def test_replay_after_reload(self):
        records = [("render page", "views", ["web"]), ("persist", "db", "storage")]
        before = torch.get_rng_state()
        memory = ActionMemory.from_history(records)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "memory.safetensors"
            memory.save(path)
            restored = ActionMemory.load(path)
        self.assertEqual(restored.recall("render page", "views", 1), ["web"])
        self.assertEqual(restored.recall("persist", "db", 1), ["storage"])
        with self.assertRaises(ValueError):
            restored.recall("anything", limit=0)
