"""Compare directly written children and fitted LLM edits on your own JSONL splits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .language import AnswerEdit, answer_tokens, capture_choices, classification_prompt
from .edit_io import load_edit
from .strategies import (
    WrittenChild,
    evaluate_labels,
    logistic_weights,
    read_jsonl,
    select_strategy,
)


def experiment(data, child_path, out, model_path=None, device="cpu", checkpoint=None):
    child = WrittenChild.load(child_path)
    labels = child.labels
    rows = {s: list(read_jsonl(data / f"{s}.jsonl")) for s in ("train", "dev", "test")}
    seen = set()
    for split, records in rows.items():
        keys = {" ".join(r.text.casefold().split()) for r in records}
        if not records or keys & seen or any(r.label not in labels for r in records):
            raise ValueError(f"Empty, overlapping or unknown-label records in {split}")
        seen.update(keys)
    out.mkdir(parents=True, exist_ok=True)
    kids = {"written": child}
    for prior in (False, True):
        for penalty in (0.5, 2.0):
            name = f"{'written' if prior else 'zero'}+ridge({penalty})"
            kids[name] = child.fit(rows["train"], use_prior=prior, penalty=penalty)
        name = f"{'written' if prior else 'zero'}+logistic"
        kids[name] = child.fit(rows["train"], use_prior=prior, solver=logistic_weights)

    def gold(s):
        return [r.label for r in rows[s]]

    def predict(kid, s):
        return [kid.predict(r.text) for r in rows[s]]

    dev = {name: predict(k, "dev") for name, k in kids.items()}
    best_child, _ = select_strategy(gold("dev"), dev, labels)
    kids[best_child].save(out / "child.json")
    test = {name: predict(k, "test") for name, k in kids.items()}
    families = {"child": best_child}
    audit = {}
    if model_path is not None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if len(labels) > 26:
            raise ValueError("The example prompt supports up to 26 labels")
        tok = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, padding_side="left"
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = (
            AutoModelForCausalLM.from_pretrained(
                model_path,
                local_files_only=True,
                dtype=torch.float16 if device == "cuda" else torch.float32,
            )
            .eval()
            .to(device)
        )
        checkpoint = checkpoint or str(model_path.resolve())
        letters = [chr(65 + i) for i in range(len(labels))]
        tokens = answer_tokens(tok, [" " + k for k in letters])

        def capture(split):
            return capture_choices(
                model,
                tok,
                (classification_prompt(tok, labels, r.text) for r in rows[split]),
                tokens,
            )

        x, base = capture("train")
        edit = AnswerEdit.fit(
            model,
            tokens,
            x,
            base,
            [labels.index(v) for v in gold("train")],
            checkpoint=checkpoint,
        )
        def choices(scores):
            return [labels[i] for i in scores.argmax(1)]

        _, db = capture("dev")
        strengths = {"intact": 0.0, "edit(0.25)": 0.25, "edit(1)": 1.0, "edit(2)": 2.0}
        model_dev = {"intact": choices(db)}
        for name, strength in list(strengths.items())[1:]:
            with edit.installed(model, checkpoint=checkpoint, strength=strength):
                _, live = capture("dev")
            model_dev[name] = choices(live)
        dev.update(model_dev)
        best, _ = select_strategy(gold("dev"), model_dev, labels)
        best_edit, _ = select_strategy(
            gold("dev"), {k: p for k, p in model_dev.items() if k != "intact"}, labels
        )
        families["llm"] = best
        edit.selected(labels, strengths[best]).save(out / "edit.safetensors")
        edit = load_edit(out / "edit.safetensors")
        tx, tb = capture("test")
        test["intact"] = choices(tb)
        with edit.installed(
            model, checkpoint=checkpoint, strength=strengths[best_edit]
        ):
            _, actual = capture("test")
        test[best_edit] = choices(actual)
        audit = {
            "edit": best_edit,
            "saved_strategy": best,
            "saved_strength": edit.strength,
            "strength": strengths[best_edit],
            "checkpoint": checkpoint,
            "token_ids": tokens,
            "live_replay_agreement": sum(
                a == b
                for a, b in zip(
                    test[best_edit], choices(edit.scores(tx, tb, strengths[best_edit]))
                )
            ),
        }
    selected, validation = select_strategy(gold("dev"), dev, labels)
    held = {k: evaluate_labels(gold("test"), p, labels) for k, p in test.items()}
    report = {
        "labels": labels,
        "selected": selected,
        "families": families,
        "validation": validation,
        "test": held,
        "audit": audit,
        "child_origin": child.origin,
        "splits": {
            s: hashlib.sha256((data / f"{s}.jsonl").read_bytes()).hexdigest()
            for s in rows
        },
        "test_gold": gold("test"),
        "test_predictions": test,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "child", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--model", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument(
        "--checkpoint",
        help="Stable checkpoint identifier used when reinstalling the edit",
    )
    a = p.parse_args()
    r = experiment(a.data, a.child, a.out, a.model, a.device, a.checkpoint)
    print(
        f"Development selected {r['selected']}. Test macro F1 = {r['test'][r['selected']]['macro_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
