import unittest

from examples.online_routing import parse_program, replay
from weight_space.online import OnlineAdapter
from weight_space.strategies import WrittenChild
from weight_space.strategies import Record


def constant(label):
    return WrittenChild(["a", "b"], ["x"], [[0, 0], [label == "a", label == "b"]], label)


class TestOnline(unittest.TestCase):
    def setUp(self):
        self.adapter = OnlineAdapter(constant("a"), window=2, errors=2, margin=1)

    def block(self, labels):
        for i, y in enumerate(labels):
            self.adapter.predict(i, "text")
            result = self.adapter.feedback(i, y)
        return result

    def test_promotion_on_fresh_feedback_only(self):
        a = self.adapter
        self.assertIsNone(self.block("ab"))
        request = self.block("bb")
        self.assertEqual([r.label for r in request.examples], ["b", "b"])
        self.assertEqual(a.predict("late", "x"), "a")
        self.assertIsNone(self.block("bb"))
        a.stage(request, {"numeric": constant("b"), "writer": constant("b")})
        a.feedback("late", "a")
        self.assertEqual(a.predict(1, "x"), "a")
        a.feedback(1, "b")
        self.assertEqual(a.predict(2, "x"), "a")
        a.feedback(2, "b")
        self.assertEqual(a.history[-1]["chosen"], "numeric")
        self.assertEqual(a.predict(3, "x"), "b")
        stale = self.block("aa")
        a.rollback()
        self.assertEqual(a.version, 2)
        self.assertEqual(a.predict(4, "x"), "a")
        with self.assertRaises(ValueError):
            a.stage(stale, {})

    def test_reject_and_retry(self):
        a = self.adapter
        a.stage(self.block("bb"), {"writer": constant("b")})
        self.block("ab")
        self.assertEqual(a.history[-1]["chosen"], "active")
        req = self.block("bb")
        with self.assertRaises(ValueError):
            a.stage(req, {"active": constant("b")})
        a.stage(req, {})
        self.assertIsNotNone(self.block("bb"))

    def test_pending(self):
        a = OnlineAdapter(constant("a"), max_pending=1)
        a.predict(1, "x")
        with self.assertRaises(ValueError):
            a.predict(1, "x")
        with self.assertRaises(BufferError):
            a.predict(2, "x")
        with self.assertRaises(ValueError):
            a.feedback(1, "typo")
        a.expire(1)
        self.assertEqual(a.predict(2, "x"), "a")

    def test_valid_predictions_can_cross_a_quiet_window(self):
        a = self.adapter
        a.predict("delayed", "x")
        self.block("aa")
        a.feedback("delayed", "b")
        self.assertIsNotNone(self.block("b"))

    def test_routing(self):
        with self.assertRaises(ValueError):
            parse_program("-1 billing: same\n+1 access: same")
        raw = "-1 billing: charge, refund, payment, price\n+1 access: login, verification, account, sign in"
        result = replay(lambda _: raw)
        self.assertEqual(result["contest"][0]["chosen"], "written")
        self.assertEqual(result["correct_per_16"]["contest"], [16, 8, 8, 16, 16, 16])
        self.assertEqual(result["correct_per_16"]["ridge"], [16, 8, 8, 12, 12, 12])

    def test_echo_requires_exact_match(self):
        rows = [Record("login", "access")]
        raw = "-1 billing: charge\n+1 access: login\n\nlogin -> access"
        self.assertEqual(parse_program(raw, rows).predict("login"), "access")
        with self.assertRaises(ValueError):
            parse_program(raw + " more", rows)
