"""Weights-only writer trial. Run --show-train before authoring the tensor file."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zlib

import numpy as np
import torch
from torch import nn

from examples.prepare_strategy_data import read_pool
from weight_space import WrittenChild, evaluate_labels, read_jsonl

ROOT = Path("artifacts/library_demo")
OUT = Path("results/weights_only_sms")
N_INPUT, N_HIDDEN = 8, 4
LABELS = ("ham", "spam")


def group(text):
    # Keep repetitions with changed amounts, phone numbers or whitespace together.
    return re.sub(r"\d+", "#", " ".join(text.casefold().split()))


def encode_bytes(text):
    raw = text.casefold().encode("utf-8")
    counts = np.zeros(1024, np.float32)
    for width in (1, 2, 3):
        for i in range(len(raw) - width + 1):
            counts[zlib.crc32(raw[i:i+width]) % len(counts)] += 1
    return np.sqrt(counts / max(1, counts.sum()))


def split():
    excluded = {group(r.text) for p in (ROOT/"splits/sms").glob("*.jsonl") for r in read_jsonl(p)}
    assert len(excluded)>0
    rows = []
    for row in read_pool("sms", "", ROOT, LABELS):
        key = group(row["text"])
        if key not in excluded:
            rows.append(row)
            excluded.add(key)
    rng = np.random.default_rng(962)
    rng.shuffle(rows)
    train, test, remainder = [], [], []
    counts = dict.fromkeys(LABELS, 0)
    for r in rows:
        n = counts[r["label"]]
        (train if n<12 else test if n<140 else remainder).append(r)
        counts[r["label"]]+=1
    assert len(train)==24 and len(test)==256 and len(remainder)>=1500
    return train, test, remainder[:1500]


def features(rows):
    return np.stack([encode_bytes(r["text"]) for r in rows])


def network():
    return nn.Sequential(nn.Linear(N_INPUT,N_HIDDEN), nn.ReLU(), nn.Linear(N_HIDDEN,2))


def written_network():
    writer=network()
    data=json.loads((OUT/"writer.json").read_text())
    assert set(data)==set(writer.state_dict())
    writer.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in data.items()})
    return writer.eval()


def predict(text):
    with np.load(OUT/"encoder.npz") as enc, torch.no_grad():
        x=(encode_bytes(text)-enc["center"]) @ enc["projection"]
        scores=written_network()(torch.from_numpy(x))
    return LABELS[int(scores.argmax())]


def metric(rows, preds):
    gold = [r["label"] for r in rows]
    return evaluate_labels(gold, [LABELS[i] for i in preds], LABELS)


def run(show_train):
    torch.set_num_threads(1)
    train, test, unlabeled = split()
    if show_train:
        OUT.mkdir(parents=True, exist_ok=True)
        x = features(unlabeled).astype(np.float64)
        center = x.mean(0)
        _, scale, axes = np.linalg.svd(x-center, full_matrices=False)
        axes = axes[:8]
        anchors = axes[np.arange(8), np.abs(axes).argmax(1)]
        projection = (axes * np.sign(anchors)[:, None]).T / (scale[:8] / np.sqrt(len(x)-1))
        np.savez_compressed(OUT/"encoder.npz",center=center.astype("f"),projection=projection.astype("f"))
    with np.load(OUT/"encoder.npz") as enc:
        def project(rows):
            return torch.from_numpy((features(rows)-enc["center"]) @ enc["projection"])
        x = project(train)
        if show_train:
            for row, coords in zip(train,x):
                print(LABELS.index(row["label"]), " ".join(f"{v:.2f}" for v in coords))
            return
        xt = project(test)
    # Numerical solvers see exactly the precision shown to the writer.
    x=torch.round(x,decimals=2)
    y = torch.tensor([LABELS.index(r["label"]) for r in train])
    path=OUT/"writer.json"
    writer=written_network()
    predictions={}
    def classify(model):
        with torch.no_grad():
            return model(xt).argmax(1).numpy()
    predictions["writer"]=classify(writer)
    for seed in range(10):
        torch.manual_seed(seed)
        model=network()
        predictions[f"random_{seed}"]=classify(model)
        optimizer=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.05)
        for _ in range(150):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x),y).backward()
            optimizer.step()
        predictions[f"fitted_{seed}"]=classify(model)
    linear=nn.Linear(8,2)
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.zero_()
    optimizer=torch.optim.LBFGS(linear.parameters(),max_iter=80,line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        loss=nn.functional.cross_entropy(linear(x),y)+.05*linear.weight.square().sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    predictions["logistic"]=classify(linear)
    old=WrittenChild.load("results/library_milestone/sms/child.json")
    predictions["keyword_child"]=np.array([LABELS.index(old.predict(r["text"])) for r in test])
    predictions["constant_ham"]=np.zeros(len(test),dtype=int)
    scores={k:metric(test,v) for k,v in predictions.items()}
    def ids(rows):
        return [hashlib.sha256(r["text"].encode()).hexdigest() for r in rows]
    report=dict(train_ids=ids(train),test_ids=ids(test),encoder_ids=ids(unlabeled),
                writer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                train_macro_f1=metric(train,writer(x).detach().argmax(1).numpy())["macro_f1"],
                predictions={k:v.tolist() for k,v in predictions.items()},scores=scores,
                gold=[r["label"] for r in test])
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    for name in ("constant_ham","random","writer","logistic","fitted","keyword_child"):
        vals=[v["macro_f1"] for k,v in scores.items() if k==name or k.startswith(name+"_")]
        print(name, np.mean(vals), min(vals), max(vals))
    print("writer", scores["writer"]["confusion"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-train",action="store_true")
    parser.add_argument("--message",help="Predict one SMS with the saved encoder and writer weights")
    args=parser.parse_args()
    if args.message is None:
        run(args.show_train)
    else:
        print(predict(args.message))
