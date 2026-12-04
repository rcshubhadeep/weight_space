"""Run the frozen shifted-distribution and mixed-origin experiment."""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

from examples.lfm_weight_edit import Cases, Experiment, general_cases


DATA = Path(__file__).with_name("llml_shift_cases.json")
BASIS = [" No", " Yes", " negative", " positive"]
COEFFICIENTS = [[0.5, -0.5, 0.5, -0.5], [-0.5, 0.5, -0.5, 0.5]]


def new_cases(data, source_format=False):
    prompts, labels, texts = [], [], []
    for task, scenarios in data.items():
        for row in scenarios:
            question = row[0] if task == "memos" else "How does the customer feel overall"
            for positive, text in zip((True, False), row[-2:], strict=True):
                texts.append(text)
                for reverse in (False, True):
                    options = ["No", "Yes"] if task == "memos" else ["negative", "positive"]
                    if reverse:
                        options.reverse()
                    if source_format and task == "memos":
                        prompt = ("Answer the yes/no question using the passage. Choose only A or B.\n"
                                  f"A = {options[0]}; B = {options[1]}.\n\nPassage: {text}\n\nQuestion: {question}?")
                    elif source_format:
                        prompt = ("What is the sentiment expressed in this movie review? "
                                  f"A = {options[0]}. B = {options[1]}. Choose only A or B.\n\n{text}")
                    else:
                        prompt = f"{text}\n\n{question}? A = {options[0]}. B = {options[1]}. Choose only A or B."
                    prompts.append(prompt)
                    labels.append(positive ^ reverse)
    return Cases(prompts, torch.tensor(labels)), texts


def check_overlap(texts):
    normalize = lambda t: " ".join(t.casefold().split())
    inputs = {normalize(t) for t in texts}
    assert len(inputs) == len(texts)
    checked = {}
    for task, field in (("boolq","passage"),("sst2","sentence")):
        for path in sorted(Path("artifacts",task,"data").glob("*.parquet")):
            corpus = pq.read_table(path, columns=[field]).column(0)
            if any(normalize(t) in inputs for t in corpus.to_pylist()):
                raise ValueError(f"Exact input overlap with {path}")
            checked[str(path)] = len(corpus)
    assert len(checked) == 4
    return checked


@contextmanager
def writer_edit(exp, basis_ids):
    original = exp.model.get_output_embeddings()
    # Keep input embeddings unchanged even if they share the original weight.
    head = torch.nn.Linear(original.in_features, original.out_features, bias=False,
                           device=original.weight.device, dtype=original.weight.dtype)
    with torch.no_grad():
        head.weight.copy_(original.weight)
        coeff = torch.tensor(COEFFICIENTS, device=head.weight.device)
        answer_ids = exp.teacher.answers
        head.weight[answer_ids] = (original.weight[answer_ids].float()
                                   + coeff @ original.weight[basis_ids].float()).to(head.weight.dtype)
    exp.model.set_output_embeddings(head)
    try:
        yield
    finally:
        exp.model.set_output_embeddings(original)


def run(model, source_format=False):
    data = json.loads(DATA.read_text())
    cases, texts = new_cases(data, source_format)
    checked = check_overlap(texts)
    exp = Experiment(model, "cuda")
    folder = Path("artifacts/boolq_sst2_composition")
    old = json.loads((folder/"report.json").read_text())
    patch = load_file(folder/"combined.safetensors", device="cuda:0")
    digest = exp.weight_digest()
    assert model.name == old["model_revision"] and digest == old["w2_sha256"]
    assert torch.equal(exp.value, patch["value"])
    encoded = [exp.teacher.tokenizer.encode(t, add_special_tokens=False) for t in BASIS]
    assert all(len(t)==1 for t in encoded), encoded
    ids = [t[0] for t in encoded]
    report = dict(checkpoint=model.name, data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
                  frozen_patch_sha256=hashlib.sha256((folder/"combined.safetensors").read_bytes()).hexdigest(),
                  exact_overlap_checked=checked, source_format=source_format, basis_ids=ids, coefficients=COEFFICIENTS, arms={})
    base_control = None
    for arm in ("base","fitted","writer","both"):
        with (exp.written(patch["key"],1.) if arm in ("fitted","both") else nullcontext()), (
            writer_edit(exp,ids) if arm in ("writer","both") else nullcontext()
        ):
            scores,_ = exp.forward(cases,batch_size=8)
            margin = exp.margins(scores)
            control,_ = exp.forward(general_cases(True),batch_size=5)
        if base_control is None:
            base_control = control
        result = {"greedy_changes":int((control.argmax(1)!=base_control.argmax(1)).sum()),
                  "margins":margin.tolist()}
        correct = ((margin>0)==cases.expected_b).reshape(-1,4)
        for task, part in zip(data,correct.split([len(v) for v in data.values()])):
            result[task] = dict(all_four=int(part.all(1).sum()),total_correct=int(part.sum()),
                                standard=int(part[:,::2].sum()),reverse=int(part[:,1::2].sum()),
                                scenario_pass=part.all(1).int().tolist())
        report["arms"][arm]=result
        print(arm,[(t,result[t]["all_four"],result[t]["total_correct"]) for t in data],flush=True)
    assert exp.weight_digest()==digest
    for task in data:
        comparisons = {}
        for after,before in (("fitted","base"),("writer","base"),("both","base"),("both","fitted"),("both","writer")):
            delta = np.array(report["arms"][after][task]["scenario_pass"])-report["arms"][before][task]["scenario_pass"]
            samples = np.random.default_rng(317).choice(delta,(10000,len(delta))).mean(1)
            comparisons[f"{after}-{before}"] = dict(fixed=int((delta>0).sum()),broken=int((delta<0).sum()),
                paired_bootstrap_95=np.quantile(samples,[.025,.975]).tolist())
        report.setdefault("comparisons",{})[task]=comparisons
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--source-format",action="store_true")
    args=p.parse_args()
    report=run(args.model,args.source_format)
    filename="llml_shift_source_format.json" if args.source_format else "llml_shift_study.json"
    (Path("results")/filename).write_text(json.dumps(report,indent=2)+"\n")
