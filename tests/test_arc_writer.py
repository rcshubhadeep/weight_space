import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from zipfile import ZipFile

from weight_space import ChatClient, GridProgram, LLMError, architecture, fit, parse_reply, score, write_program
from weight_space import arc

SWAP = {"transformation": "swap 1 and 2", "program": [{"op": "conv", "out": 10, "kernel": 1, "weight": [
    [0, 0, 0, 0, 1], [2, 1, 0, 0, 1], [1, 2, 0, 0, 1], *[[c, c, 0, 0, 1] for c in range(3, 10)]]}]}
SWAP_TASK = {
    "train": [{"input": [[1, 2], [0, 1]], "output": [[2, 1], [0, 2]]},
              {"input": [[2, 2, 1]], "output": [[1, 1, 2]]}],
    "test": [{"input": [[1], [2], [3]], "output": [[2], [1], [3]]}],
}


class GridProgramTests(unittest.TestCase):
    def test_geometric_semantics(self):
        grid = [[1, 2], [3, 4]]
        expected = {"rot90": [[2, 4], [1, 3]], "rot270": [[3, 1], [4, 2]], "transpose": [[1, 3], [2, 4]],
                    "anti_transpose": [[4, 2], [3, 1]], "flip_h": [[2, 1], [4, 3]], "flip_v": [[3, 4], [1, 2]]}
        for kind, out in expected.items():
            self.assertEqual(GridProgram({"program": [{"op": "geometric", "kind": kind}]}).predict(grid), out, kind)

    def test_written_weights_roundtrip(self):
        program = GridProgram(SWAP)
        self.assertEqual(program.predict([[1, 2, 5]]), [[2, 1, 5]])
        rebuilt = GridProgram(program.to_spec())
        self.assertEqual(rebuilt.predict([[1, 2, 5]]), [[2, 1, 5]])
        self.assertNotIn("weight", architecture(SWAP)["program"][0])

    def test_validation_messages(self):
        with self.assertRaisesRegex(ValueError, "must end with 10"):
            GridProgram({"program": [{"op": "features", "names": ["ones"]}]})
        with self.assertRaisesRegex(ValueError, "outside shape"):
            GridProgram({"program": [{"op": "conv", "out": 10, "weight": [[0, 10, 0, 0, 1]]}]})
        with self.assertRaisesRegex(ValueError, "unknown op"):
            GridProgram({"program": [{"op": "magic"}]})

    def test_features_extend_down(self):
        spec = {"program": [{"op": "features", "names": ["cummax_down"]},
                            {"op": "conv", "out": 10, "weight": [[0, 0, 0, 0, 1]] + [[c, 10 + c, 0, 0, 2] for c in range(1, 10)]}]}
        self.assertEqual(GridProgram(spec).predict([[0, 2], [7, 0], [0, 0]]), [[0, 2], [7, 2], [7, 2]])

    def test_gradient_fit_learns_a_color_map(self):
        program = GridProgram(architecture(SWAP), weights="random")
        record = fit(program, SWAP_TASK["train"], steps=400, lr=0.1)
        self.assertTrue(record["trained"])
        self.assertEqual(score(program, SWAP_TASK["train"])["exact"], 2)

    def test_fit_reports_shape_mismatch(self):
        program = GridProgram({"program": [{"op": "geometric", "kind": "transpose"},
                                           {"op": "conv", "out": 10}]}, weights="random")
        record = fit(program, [{"input": [[1, 2, 3]], "output": [[1, 2, 3]]}])
        self.assertFalse(record["trained"])


class WriterTests(unittest.TestCase):
    def test_parse_reply_prefers_fenced_json(self):
        self.assertEqual(parse_reply('Thinking {not json}\n```json\n{"a": 1}\n```'), {"a": 1})

    def test_revision_loop_keeps_best_and_stops_when_exact(self):
        replies = iter(["not json", json.dumps({"program": [{"op": "geometric", "kind": "identity"}]}),
                        json.dumps(SWAP), "never requested"])
        seen = []

        def writer(messages):
            seen.append(messages[-1]["content"])
            return next(replies)

        spec, info = write_program(SWAP_TASK["train"], writer, rounds=4)
        self.assertEqual(spec, SWAP)
        self.assertEqual(info["selected_round"], 2)
        self.assertEqual(info["rounds_used"], 3)
        self.assertIn("could not be used", seen[1])
        self.assertIn("cells wrong", seen[2])
        self.assertNotIn("[[1], [2], [3]]", "".join(seen))  # test input never shown

    def test_evaluate_task_runs_all_arms(self):
        report = arc.evaluate_task(SWAP_TASK, lambda m: json.dumps(SWAP), direct_writer=lambda m: '{"outputs": [[[2],[1],[3]]]}',
                                   seeds=(0,), fit_steps=50)
        arms = report["arms"]
        self.assertTrue(arms["written"]["solved"])
        self.assertTrue(arms["written_finetune"]["solved"])
        self.assertTrue(arms["direct"]["solved"])
        self.assertEqual(arms["same_architecture"]["seeds"], 1)
        self.assertIn("generic_conv", arms)
        summary = arc.summarize({"t": report})
        self.assertEqual(summary["written_given_direct"], {"solved": 1, "of": 1})


class TaskLoadingTests(unittest.TestCase):
    def test_zip_and_directory_with_split_and_selection(self):
        small = {"train": [{"input": [[1]], "output": [[1]]}], "test": [{"input": [[1]], "output": [[1]]}]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "data/training").mkdir(parents=True)
            (root / "data/evaluation").mkdir(parents=True)
            (root / "data/training/bbb.json").write_text(json.dumps(SWAP_TASK))
            (root / "data/training/aaa.json").write_text(json.dumps(small))
            (root / "data/evaluation/ccc.json").write_text(json.dumps(small))
            with ZipFile(root / "arc.zip", "w") as archive:
                for path in (root / "data").rglob("*.json"):
                    archive.write(path, "ARC-main/" + path.relative_to(root).as_posix())
            for source in (root / "data", root / "arc.zip"):
                tasks = arc.load_tasks(source, split="training")
                self.assertEqual(sorted(tasks), ["aaa", "bbb"])
                self.assertEqual(list(arc.select_tasks(tasks, rule="smallest", n=1)), ["aaa"])


class _Handler(BaseHTTPRequestHandler):
    calls = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append({"path": self.path, "auth": self.headers["Authorization"], "body": body})
        if len(type(self).calls) == 1:
            self.send_response(429)
            self.end_headers()
            self.wfile.write(b'{"error": "slow down"}')
            return
        payload = {"id": "gen-1", "model": body["model"], "usage": {"total_tokens": 7},
                   "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "hello"}}]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *args):
        pass


class ChatClientTests(unittest.TestCase):
    def test_posts_openai_compatible_request_and_retries(self):
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = ChatClient("test/model", api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}/v1",
                                reasoning_effort="low", retries=1)
            import weight_space.llm as llm
            original, llm.time.sleep = llm.time.sleep, lambda s: None
            try:
                reply = client([{"role": "user", "content": "hi"}])
            finally:
                llm.time.sleep = original
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(reply.text, "hello")
        self.assertEqual(reply.usage, {"total_tokens": 7})
        call = _Handler.calls[-1]
        self.assertEqual(call["path"], "/v1/chat/completions")
        self.assertEqual(call["auth"], "Bearer test-key")
        self.assertEqual(call["body"]["reasoning"], {"effort": "low"})
        self.assertEqual(len(_Handler.calls), 2)

    def test_missing_key_is_a_clear_error(self):
        import os
        saved = {k: os.environ.pop(k) for k in ("OPENROUTER_API_KEY", "WEIGHT_SPACE_LLM_API_KEY") if k in os.environ}
        try:
            with self.assertRaisesRegex(LLMError, "OPENROUTER_API_KEY"):
                ChatClient()
        finally:
            os.environ.update(saved)


if __name__ == "__main__":
    unittest.main()


class NovelSuiteAndBudgetTests(unittest.TestCase):
    def test_suite_is_deterministic_and_rules_hidden(self):
        from weight_space.novel_tasks import FAMILIES, write_suite
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            write_suite(a, seed=7, per_family=1)
            write_suite(b, seed=7, per_family=1)
            files = sorted(p.name for p in (Path(a) / "tasks").iterdir())
            self.assertEqual(len(files), len(FAMILIES))
            for name in files:
                self.assertEqual((Path(a) / "tasks" / name).read_bytes(), (Path(b) / "tasks" / name).read_bytes())
            tasks = arc.load_tasks(Path(a) / "tasks")
            for entry in tasks.values():
                task = entry["task"]
                self.assertEqual((len(task["train"]), len(task["test"])), (3, 6))
                self.assertGreater(max(len(p["input"]) for p in task["test"]), 8)
                self.assertTrue(all(p["input"] != p["output"] for p in task["train"]))

    def test_budget_stops_before_next_task(self):
        from weight_space.llm import Reply
        tasks = {f"t{k}": {"task": SWAP_TASK, "sha256": "x", "path": f"t{k}.json"} for k in range(4)}
        reply = Reply(text=json.dumps(SWAP), model="m", usage={"cost": 1.0})
        with tempfile.TemporaryDirectory() as folder:
            summary = arc.run_cohort(tasks, folder, lambda t: (lambda m: reply, None), budget_usd=1.5,
                                     seeds=(0,), fit_steps=5)
        self.assertEqual(summary["tasks"], 2)
        self.assertEqual(summary["cost_usd"], 2.0)
        self.assertEqual(summary["stopped_for_budget_before"], "t2")
