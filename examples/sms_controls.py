"""Post-hoc controls for the frozen SMS milestone. Run from the repository root.

Local FP16 Qwen only. No training data or base weights are overwritten.
Use python -m examples.sms_controls <new-output-directory>.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from weight_space.language import AnswerEdit, capture_choices, classification_prompt
from weight_space.strategies import evaluate_labels, read_jsonl


class LoRALinear(nn.Module):
    """Frozen projection plus alpha/rank * B(A(x)), with FP32 trainable factors."""

    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (self.b(self.a(x.float())) * self.scale).to(x.dtype)


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    path = Path("artifacts/library_demo/splits/sms")
    old = Path("results/library_milestone/sms")
    baseline = json.loads((old / "report.json").read_text())
    labels = baseline["labels"]
    rows = {}
    for split, digest in baseline["splits"].items():
        file = path / f"{split}.jsonl"
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest
        rows[split] = list(read_jsonl(file))
    assert [r.label for r in rows["test"]] == baseline["test_gold"]
    seed = 608
    torch.manual_seed(seed)
    model_path = "artifacts/qwen2.5-1.5b-instruct"
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float16
    ).to("cuda").eval().requires_grad_(False)
    edit = AnswerEdit.load(old / "edit.safetensors")
    ids = edit.token_ids
    assert list(ids) == baseline["audit"]["token_ids"]
    report = dict(splits=baseline["splits"], seed=seed, checkpoint=edit.checkpoint,
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  validation={}, test={}, predictions={})

    def save():
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def prompts(split, demos=()):
        prefix = ""
        for i in demos:
            r = rows["train"][i]
            prefix += f"Text: {r.text}\nAnswer: {'AB'[labels.index(r.label)]}\n\n"
        return [classification_prompt(tok, labels, r.text).replace(
            "one letter.\nText:", "one letter.\n" + prefix + "Text:", 1
        ) for r in rows[split]]

    def score(name, split, demos=()):
        messages = prompts(split, demos)
        _, scores = capture_choices(model, tok, messages, ids)
        pred = [labels[i] for i in scores.argmax(1)]
        result = evaluate_labels([r.label for r in rows[split]], pred, labels)
        result.pop("errors")
        result["mean_prompt_tokens"] = np.mean(
            [len(tok.encode(m, add_special_tokens=False)) for m in messages]
        ).item()
        report["validation" if split == "dev" else "test"][name] = result
        if split == "test":
            report["predictions"][name] = pred
        print(name, split, result, flush=True)
        save()
        return result["macro_f1"]

    h, logits = capture_choices(model, tok, prompts("train"), ids)
    y = [labels.index(r.label) for r in rows["train"]]
    refit = AnswerEdit.fit(model, ids, h, logits, y, checkpoint=edit.checkpoint)
    report["refit_max_abs_difference"] = (refit.delta - edit.delta).abs().max().item()
    report["delta_rank"] = int(torch.linalg.matrix_rank(edit.delta))
    score("zero", "test")
    with edit.installed(model, checkpoint=edit.checkpoint):
        score("edit", "test")
    # Three disjoint, balanced sets in original shuffled train order.
    used = set()
    sets = []
    for _ in range(3):
        demos = []
        for j, v in enumerate(y):
            if j not in used and sum(y[i] == v for i in demos) < 2:
                demos.append(j)
            if len(demos) == 4:
                break
        sets.append(demos)
        used.update(demos)
    report["demo_indices"] = sets
    best = max(range(len(sets)), key=lambda i: score(f"four_{i}", "dev", sets[i]))
    report["chosen_demos"] = best
    score("four_shot", "test", sets[best])

    # Supervised, two-logit Q/V LoRA. The same evaluation head and prompts as the edit.
    layers = model.model.layers
    for layer in layers:
        for name in ("q_proj", "v_proj"):
            setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name)))
    trainable = {k: v for k, v in model.named_parameters() if v.requires_grad}
    report["lora"] = dict(rank=8, alpha=16, layers=len(layers), targets=["q_proj", "v_proj"],
                          parameters=sum(p.numel() for p in trainable.values()),
                          optimizer="AdamW", lr=0.0002, weight_decay=0.01, batch_size=4,
                          epochs=3, loss="answer-pair cross-entropy")
    optim = torch.optim.AdamW(trainable.values(), lr=2e-4)
    head = model.get_output_embeddings().weight[list(ids)].detach()
    examples = prompts("train")
    best_score = -1
    for epoch in range(1, 4):
        model.train()
        for idx in torch.randperm(len(examples)).split(4):
            enc = tok([examples[i] for i in idx], padding=True, return_tensors="pt",
                      add_special_tokens=False).to("cuda")
            final = model.model(**enc, use_cache=False).last_hidden_state[:, -1]
            scores = nn.functional.linear(final, head).float()
            loss = nn.functional.cross_entropy(scores, torch.tensor(y, device="cuda")[idx])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(trainable.values(), 1.0, error_if_nonfinite=True)
            optim.step()
        model.eval()
        value = score(f"lora_epoch_{epoch}", "dev")
        if value > best_score:
            best_score = value
            report["chosen_epoch"] = epoch
            state = {k: v.detach().cpu().clone() for k, v in trainable.items()}
    with torch.no_grad():
        for k, v in trainable.items():
            v.copy_(state[k])
    score("lora", "test")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
