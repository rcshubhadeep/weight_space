import unittest

from examples.memlet_preflight import package_labels, required_users
from weight_space.routing import literal_route


class PreflightTests(unittest.TestCase):
    def test_labels_are_unique_and_only_from_test_files(self):
        paths = ["lib/a/tests/test_one.py", "lib/a/tests/test_two.py",
                 "lib/b/tests/helper.py", "lib/b/test_three.py", "lib/tests/test_x.py"]
        patch = "\n".join(f"diff --git a/{path} b/{path}" for path in paths)
        self.assertEqual(package_labels(patch), ("lib", "lib/a"))

    def test_rule_only_uses_supplied_actions_and_complete_tokens(self):
        known = ["lib/core", "lib/linear_model", "lib"]
        self.assertIsNone(literal_route("lib hardCORE metrics", known))
        self.assertEqual(literal_route("metrics failed", known + ["lib/metrics"]), "lib/metrics")
        self.assertEqual(literal_route("core and Linear Model", known), "lib/linear_model")
        self.assertEqual(literal_route("b then a", ["lib/a", "lib/b"]), "lib/b")
        self.assertEqual(literal_route("a", ["lib/z/a", "lib/y/a"]), "lib/y/a")

    def test_users(self):
        self.assertEqual([required_users(r) for r in (0.05, 0.10, 0.20)], [76, 113, 187])
        with self.assertRaises(ValueError):
            required_users(0.1, gain=0.3, discordance=0.2)
