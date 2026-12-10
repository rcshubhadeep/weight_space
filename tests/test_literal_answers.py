import tempfile
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from weight_space import Record, fit_label_edit, load_edit, score_labels
from weight_space.literal_answers import label_prompt_ids


class TinyTokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [3 + ord(c) % 29 for c in text]

    def decode(self, tokens):
        return "text"

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]


class LiteralAnswerTests(unittest.TestCase):
    @torch.inference_mode()
    def test_complete_shared_prefix_answers_match_independent_forwards(self):
        model = Qwen2ForCausalLM(Qwen2Config(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        )).eval()
        tokenizer = TinyTokenizer()
        labels = ("abc", "abcdef")
        rows = [Record("one", labels[0]), Record("two", labels[1])]
        edit = fit_label_edit(model, tokenizer, labels, rows, checkpoint="unit")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "edit.safetensors"
            edit.save(path)
            saved = load_edit(path)
        self.assertEqual(saved.labels, labels)
        self.assertEqual(saved.answer_sequences, edit.answer_sequences)
        for strength in (0, 1):
            with saved.installed(model, checkpoint="unit", strength=strength):
                actual = score_labels(model, tokenizer, saved, ["one"])[0]
                prefix = label_prompt_ids(tokenizer, labels, "one")
                for i, label in enumerate(labels):
                    answer = tokenizer.encode(" " + label) + [tokenizer.eos_token_id]
                    full = torch.tensor([prefix + answer[:-1]])
                    logits = model(input_ids=full).logits[0, len(prefix)-1:]
                    expected = logits.log_softmax(-1)[torch.arange(len(answer)), answer].sum()
                    self.assertAlmostEqual(float(actual[i]), expected.item(), places=4)
