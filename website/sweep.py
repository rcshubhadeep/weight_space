"""Offline export of answer-row sweeps. Run python -m website.sweep."""
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_space.language import AnswerEdit, classification_prompt, capture_choices
from weight_space.strategies import read_jsonl

root = Path("artifacts/qwen2.5-1.5b-instruct")
tok = AutoTokenizer.from_pretrained(root, local_files_only=True, padding_side="left")
model = AutoModelForCausalLM.from_pretrained(root, local_files_only=True,
    dtype=torch.float16).to("cuda").eval().requires_grad_(False)
data = {}
for task in ["sms", "ag_news"]:
    source = Path("results/library_milestone") / task
    report = json.loads((source/"report.json").read_text())
    path = Path("artifacts/library_demo/splits") / task / "test.jsonl"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == report["splits"]["test"]
    labels = report["labels"]
    edit = AnswerEdit.load(source/"edit.safetensors")
    prompts = [classification_prompt(tok, labels, r.text) for r in read_jsonl(path)]
    h, _ = capture_choices(model, tok, prompts, edit.token_ids)
    weight = model.get_output_embeddings().weight[list(edit.token_ids)]
    states = torch.from_numpy(h).to(weight)
    runs = []
    for i in range(13):
        rows = (weight.float() + edit.delta.cuda() * (i/4)).half()
        pred = (states @ rows.T).argmax(1).tolist()
        runs.append(pred)
    for scale, name in [(0,"intact"),(edit.strength,report["audit"]["edit"])]:
        mismatches = sum(labels[p]!=y for p,y in zip(runs[int(scale*4)],report["test_predictions"][name]))
        print(task,name,"differences",mismatches,flush=True)
        assert mismatches <= 2
    data[task] = dict(labels=labels, gold=[labels.index(y) for y in report["test_gold"]],
                      runs=runs, chosen=int(edit.strength*4))
Path("website/src/sweep.json").write_text(json.dumps(data,separators=(",",":")))
