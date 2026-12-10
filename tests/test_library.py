import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn

from examples.triage_children import (
    COMPONENTS,
    DATA,
    FEATURES,
    dataset,
    encode,
    fit,
    labels,
    prior,
)
from weight_space import (
    AnswerEdit,
    GenerationEdit,
    load_edit,
    LowRankMap,
    WrittenChild,
    replace_layers,
    select_strategy,
)


class LibraryTests(unittest.TestCase):
    def test_writer_roundtrip_and_attribution(self):
        obj = {"features": ["ball", "shares"], "weights": [[2, 0], [0, 3], [0, 0]]}
        child = WrittenChild.from_writer(
            "route", ["sport", "business"], lambda prompt: obj, origin="test"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "child.json"
            child.save(path)
            loaded = WrittenChild.load(path)
            self.assertEqual(loaded.predict("SHARES rise"), "business")
            self.assertEqual(
                sum(v["business"] for v in loaded.explain("shares").values()), 3
            )
        with self.assertRaises(ValueError):
            WrittenChild(["a", "b"], ["x"], [[float("nan"), 0], [1, 0]], "bad")

    def test_tied_head_restored_even_on_error(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(6, 3)
                self.head = nn.Linear(3, 6, bias=False)
                self.head.weight = self.embedding.weight

            def get_output_embeddings(self):
                return self.head

            def set_output_embeddings(self, module):
                self.head = module

        model = Model()
        head = model.head
        x = torch.eye(3)
        ids = [1, 4]
        logits = head(x)[:, ids].detach().numpy()
        edit = AnswerEdit.fit(
            model, ids, x.numpy(), logits, [0, 0, 1], checkpoint="test"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edit.safetensors"
            save_file({"delta": edit.delta.contiguous()}, str(path), metadata={
                "token_ids": "[1,4]", "source_digest": edit.source_digest, "checkpoint": "test"
            })
            legacy = load_edit(path)
            self.assertEqual((legacy.labels, legacy.strength), ((), 1.0))
            edit.selected(["alpha", "beta"], 0.25).save(path)
            edit = load_edit(path)
            self.assertEqual((edit.labels, edit.strength), (("alpha", "beta"), 0.25))
            np.testing.assert_allclose(edit.scores(x.numpy(), logits), legacy.scores(x.numpy(), logits, 0.25))
            with edit.selected(edit.labels, 0).installed(model, checkpoint="test"):
                self.assertIs(model.head, head)
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with edit.installed(model, checkpoint="test"):
                    np.testing.assert_allclose(
                        model.head(x)[:, ids].detach().numpy(),
                        edit.scores(x.numpy(), logits),
                        atol=1e-5,
                    )
                    self.assertIsNot(model.head.weight, model.embedding.weight)
                    raise RuntimeError("abort")
        self.assertIs(model.head, head)
        self.assertIs(model.head.weight, model.embedding.weight)
        with self.assertRaises(ValueError):
            with edit.installed(model, checkpoint="other"):
                pass

        # The factorized readout must match a dense rank-one weight plus bias update.
        generation = GenerationEdit(torch.arange(6.0), torch.arange(3.0), "test", 0.5, "Summarize.")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "edit.safetensors"
            generation.save(path)
            restored = load_edit(path)
            self.assertEqual(restored.instruction, generation.instruction)
            with restored.installed(model, checkpoint="test"):
                expected = nn.functional.linear(
                    x, head.weight + 0.5 * torch.outer(generation.direction, generation.key),
                    0.5 * generation.direction,
                )
                torch.testing.assert_close(model.head(x), expected)
        self.assertIs(model.head, head)

    def test_layer_restoration_and_development_tie(self):
        modules = nn.ModuleList([nn.Identity(), nn.Identity()])
        old = modules[0]
        x = torch.eye(4)
        fitted = LowRankMap(x, x, rank=2)
        with replace_layers(modules, 0, [fitted]):
            self.assertEqual(modules[0](x).shape, x.shape)
        self.assertIs(modules[0], old)
        winner, _ = select_strategy(
            ["a", "b"], {"first": ["a", "b"], "later": ["a", "b"]}, ["a", "b"]
        )
        self.assertEqual(winner, "first")

    @unittest.skipUnless(DATA.is_file(), "local Firefox research cohort")
    def test_firefox_child_reproduces_existing_fit(self):
        from weight_space import Record

        train, test = dataset()
        rows = train[:64]
        old = fit(
            np.stack([encode(r["summary"], FEATURES) for r in rows]),
            labels(rows)[:, :8],
            prior()[:, :8],
        )
        child = WrittenChild(COMPONENTS, FEATURES, prior()[:, :8], "Firefox")
        fitted = child.fit([Record(r["summary"], r["component"]) for r in rows])
        np.testing.assert_allclose(fitted.weights, old, atol=1e-5)
        for row in test:
            self.assertEqual(
                fitted.predict(row["summary"]),
                COMPONENTS[(encode(row["summary"], FEATURES) @ old).argmax()],
            )
