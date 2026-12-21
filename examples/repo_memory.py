"""Replay test-package selection from historical Django fixes on SWE-bench."""

import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
import torch

from weight_space.memory import ActionMemory, features
from weight_space.strategies import ridge_weights

SOURCE = Path("artifacts/repo_memory/test.parquet")
OUT = Path("results/repo_memory")
MODEL = Path("artifacts/qwen2.5-1.5b-instruct")


def records():
    rows = [r for r in pq.read_table(SOURCE).to_pylist() if r["repo"] == "django/django"]
    rows.sort(key=lambda r: (r["created_at"], r["instance_id"]))
    history, future = [], []
    seen = set()
    for i, row in enumerate(rows):
        failed = json.loads(row["FAIL_TO_PASS"])
        gold = sorted({m[1] for t in failed if (m := re.search(r"\(([a-zA-Z_]\w*)\.\w+[^()]*\)$", t))})
        paths = re.findall(r"^diff --git a/\S+ b/(django/\S+)", row["patch"], re.M)
        issue = " ".join(row["problem_statement"].split())[:420]
        if not gold or not issue or issue.casefold() in seen:
            continue
        seen.add(issue.casefold())
        (history if i < 600 else future).append(dict(
            id=row["instance_id"], date=row["created_at"], issue=issue,
            paths=" ".join(paths[:6]), gold=gold))
    return history, future


def describe(row):
    return f"Files: {row['paths']}\nIssue: {row['issue']}"


@torch.inference_mode()
def ask(model, tokenizer, prompts):
    guesses, lengths, generated = [], [], []
    torch.cuda.synchronize()
    start = perf_counter()
    for offset in range(0, len(prompts), 6):
        batch = [tokenizer.apply_chat_template([dict(role="user",content=p)],
                 tokenize=False, add_generation_prompt=True) + "tests/" for p in prompts[offset:offset+6]]
        enc = tokenizer(batch, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        lengths.extend(enc.attention_mask.sum(1).tolist())
        ids = model.generate(**enc, do_sample=False, max_new_tokens=10, pad_token_id=tokenizer.pad_token_id)
        for suffix in ids[:, enc.input_ids.shape[1]:].tolist():
            size = suffix.index(tokenizer.eos_token_id)+1 if tokenizer.eos_token_id in suffix else len(suffix)
            generated.append(size)
            raw = tokenizer.decode(suffix[:size], skip_special_tokens=True).strip()
            match = re.match(r"(?:tests[./])?([a-zA-Z_]\w*)", raw)
            guesses.append(dict(raw=raw, choice=match[1] if match else ""))
    torch.cuda.synchronize()
    return guesses, dict(input_tokens=sum(lengths), output_tokens=sum(generated),
                         seconds=perf_counter()-start)


def main(controls_only=False):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    history, future = records()
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != "db4f70ef735b3162c74801ddcdf8d7bae8d704193788c6d844f898c20b571cbb":
        raise ValueError("Expected the pinned SWE-bench snapshot")
    actions = sorted({a for r in history for a in r["gold"]})
    x, z = [torch.stack([features(r["issue"],r["paths"]) for r in rows]) for rows in (history,future)]
    y = torch.tensor([[float(a in r["gold"]) for a in actions] for r in history])
    report = dict(sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  checkpoint=(MODEL / ".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()[0],
                  history=[r["id"] for r in history], hardware=torch.cuda.get_device_name(),
                  test=[dict(id=r["id"],gold=r["gold"]) for r in future], costs={}, metrics={})
    def record(name, preds):
        for row, pred in zip(report["test"], preds, strict=True):
            row[name] = pred
        report["metrics"][name] = {f"hit@{k}": sum(bool(set(p[:k]) & set(r["gold"]))
            for p,r in zip(preds,future)) for k in (1,3) if k<=len(preds[0])}
        print(name, report["metrics"][name], flush=True)
        (OUT/"report.json").write_text(json.dumps(report, indent=2)+"\n")

    def top(scores):
        return [[actions[i] for i in row] for row in scores.argsort(descending=True)[:, :3].tolist()]

    neighbours = (z @ x.T).argsort(descending=True)[:,:4].tolist()
    if controls_only:
        report = json.loads((OUT / "report.json").read_text())
        assert [r["id"] for r in report["test"]] == [r["id"] for r in future]
        assert "memory" in report["metrics"]
    else:
        record("frequency", top(y.sum(0).expand(len(z),-1)))
        record("retrieval", top(y[neighbours].sum(1)))
        weights = ridge_weights(x.numpy(), y.numpy(), np.zeros((x.size(1),len(actions))), 1.0)
        record("ridge", top(z @ torch.from_numpy(weights)))
    snapshots = () if controls_only else (200, len(history))
    for n in snapshots:
        start = perf_counter()
        memory = ActionMemory.compile(actions, x[:n], y[:n])
        artifact = OUT / f"memory_{n}.safetensors"
        memory.save(artifact)
        fit_time = perf_counter()-start
        saved = ActionMemory.load(artifact)
        start = perf_counter()
        shortlist = [saved.recall(r["issue"], r["paths"]) for r in future]
        elapsed = perf_counter()-start
        assert shortlist == top(memory(z))
        report["costs"][f"memory_{n}"] = dict(fit_seconds=fit_time, seconds=elapsed, bytes=artifact.stat().st_size)
        record(f"memory_{n}",shortlist)

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float16).eval().to("cuda")
    instruction = ("You select Django regression tests. Predict the single most relevant test package "
                   "under tests/ for this source change. Reply only with its directory name.\n")
    ask(model, tokenizer, [instruction+describe(history[0])])
    contexts = {}
    if not controls_only:
        contexts["plain"] = [""] * len(future)
        contexts["retrieved"] = ["Past fixes:\n" + "".join(
            describe(history[j]) + "\nTests: " + ", ".join(history[j]["gold"]) + "\n"
            for j in group) for group in neighbours]
    # Give other rankers precisely the same prompt and shortlist budget.
    for arm, source in [("memory", f"memory_{len(history)}"), ("ridge_hint", "ridge"),
                        ("retrieval_hint", "retrieval")]:
        if arm == "memory" and controls_only:
            continue
        contexts[arm] = ["Likely test packages in ranked order: " + ", ".join(r[source]) + "\n"
                         for r in report["test"]]
    contexts["catalog"] = ["Available packages: " + ", ".join(actions) + "\n"] * len(future)
    for arm, prefixes in contexts.items():
        prompts = [instruction+prefix+"Current change:\n"+describe(row) for prefix,row in zip(prefixes,future)]
        outputs, cost = ask(model, tokenizer, prompts)
        report["costs"][arm] = cost
        for row, out in zip(report["test"], outputs):
            row[arm+"_raw"] = out["raw"]
        record(arm, [[o["choice"]] for o in outputs])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    main(parser.parse_args().controls_only)
