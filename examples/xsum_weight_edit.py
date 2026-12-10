"""Fit, select, save and replay a Qwen generation edit on XSum."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from examples.family import Teacher
from examples.xsum_rank_one import INSTRUCTION, METRICS, REVISION, fit, generate, measure, sample
from weight_space import GenerationEdit, load_edit


@torch.inference_mode()
def run(model, data, out):
    prior = json.loads(Path("results/xsum_rank_one/report.json").read_text())
    used_ids = {i for ids in prior["ids"].values() for i in ids}
    used_texts = set()
    splits = {}
    for split, n, seed in [("train", 32, 609), ("validation", 16, 610), ("test", 48, 611)]:
        path = next((data / "data").glob(split + "-*.parquet"))
        metadata = data / ".cache/huggingface/download/data" / (path.name + ".metadata")
        if metadata.read_text().splitlines()[0] != REVISION:
            raise ValueError("Unexpected XSum revision")
        rows = []
        # Draw extras for overlap removal. Shuffle before truncating since sample returns file order.
        pool = sample(path, n + 24, seed)
        for i in np.random.default_rng(seed).permutation(len(pool)):
            row = pool[i]
            text = " ".join(row["document"].casefold().split())
            if row["id"] in used_ids or text in used_texts:
                continue
            used_ids.add(row["id"])
            used_texts.add(text)
            rows.append(row)
            if len(rows) == n:
                break
        if len(rows) != n:
            raise ValueError(f"Too few fresh {split} articles")
        splits[split] = rows

    revision = (model / ".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()[0]
    checkpoint = f"Qwen/Qwen2.5-1.5B-Instruct@{revision}"
    teacher = Teacher(model, "cuda" if torch.cuda.is_available() else "cpu")
    net, tok = teacher.model, teacher.tokenizer
    net.requires_grad_(False)
    direction, key, positions = fit(net, tok, splits["train"])
    fitted = GenerationEdit(direction, key, checkpoint, 1.0, INSTRUCTION)

    def evaluate(edit, rows):
        with edit.installed(net, checkpoint=checkpoint):
            outputs = generate(net, tok, rows, edit.instruction)
        scores = measure(rows, outputs)
        return outputs, dict(zip(METRICS, scores.mean(axis=0).tolist()))

    validation = {}
    for strength in (0.0, 0.5, 1.0):
        _, validation[strength] = evaluate(replace(fitted, strength=strength), splits["validation"])
        print("dev", strength, validation[strength], flush=True)
    selected = max(validation, key=lambda s: validation[s]["rougeL"])
    positive = max((0.5, 1.0), key=lambda s: validation[s]["rougeL"])
    out.mkdir(parents=True, exist_ok=True)
    replace(fitted, strength=selected).save(out / "edit.safetensors")
    saved = load_edit(out / "edit.safetensors")
    outputs, scores = {}, {}
    for strength in dict.fromkeys((0.0, selected, positive)):
        candidate = saved if strength == selected else replace(fitted, strength=strength)
        outputs[strength], scores[strength] = evaluate(candidate, splits["test"])
        print("test", strength, scores[strength], flush=True)
    report = dict(checkpoint=checkpoint, data_revision=REVISION, fit_tokens=positions,
                  ids={k: [r["id"] for r in rows] for k, rows in splits.items()},
                  validation=validation, selected=selected, best_positive=positive,
                  test=scores, outputs=outputs,
                  references=[r["summary"] for r in splits["test"]])
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("artifacts/qwen2.5-1.5b-instruct"))
    parser.add_argument("--data", type=Path, default=Path("artifacts/xsum"))
    parser.add_argument("--out", type=Path, default=Path("results/xsum_weight_edit"))
    run(**vars(parser.parse_args()))
