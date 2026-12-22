"""Reproduce the two playground examples with python -m website.sms_probe."""
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_space.language import AnswerEdit, classification_prompt, capture_choices

source = Path("results/library_milestone/sms")
audit = json.loads((source / "report.json").read_text())["audit"]
edit = AnswerEdit.load(source / "edit.safetensors")
assert edit.strength == audit["strength"] and list(edit.token_ids) == audit["token_ids"]
root = Path("artifacts/qwen2.5-1.5b-instruct")
tok = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(
    root, local_files_only=True, dtype=torch.float16
).to("cuda").eval().requires_grad_(False)
messages = [
    "Collect your free gift today! It is waiting for you. Click the link below.",
    "Congratulations! You've won a free holiday. Call now to claim your prize!",
]
examples = []
for text in messages:
    prompt = classification_prompt(tok, edit.labels, text)
    def score():
        _, logits = capture_choices(model, tok, [prompt], edit.token_ids)
        return dict(logits=logits[0].tolist(), scores=torch.tensor(logits[0]).double().softmax(0).tolist())
    before = score()
    with edit.installed(model, checkpoint=audit["checkpoint"]):
        after = score()
    assert score() == before
    examples.append(dict(text=text, before=before, after=after))
result = dict(checkpoint=audit["checkpoint"], strength=edit.strength, labels=edit.labels, examples=examples)
print(json.dumps(result))
Path("website/src/probe.json").write_text(json.dumps(result, indent=2) + "\n")
