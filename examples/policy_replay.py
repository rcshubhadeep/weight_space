"""Score the frozen offline personalized-policy protocol, including withheld corrections."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from examples.policy_data import CACHE, OUT, ACTIONS, CONTEXTS, stream, fingerprint
from weight_space.policy_memory import PolicyMemlet

CONTROL = ("constant", "frequency", "nearest", "knn", "ridge", "context_ridge")


def controls(x, g, y, z, c):
    # All methods get only completed rows and the current unlabeled case.
    onehot = F.one_hot(y, len(ACTIONS)).float()
    u = torch.cat([x, F.one_hot(g, len(CONTEXTS)).float()], 1)
    q = torch.cat([z, torch.eye(len(CONTEXTS))[c]])
    order = (u @ q).argsort(descending=True, stable=True)

    def solve(a, b):
        weights = torch.linalg.solve(a.T @ a + torch.eye(a.shape[1]), a.T @ b)
        return int((q @ weights).argmax())

    return dict(constant=0, frequency=int(onehot.sum(0).argmax()), nearest=int(y[order[0]]),
                knn=int(onehot[order[:4]].sum(0).argmax()), ridge=solve(u, onehot),
                context_ridge=solve(u[g == c], onehot[g == c]))


def step(program, anchors, h, label, validation):
    new, status = program.correct(h, label, anchors, validation)
    if status == "already_correct":
        anchors = (anchors + [h])[-8:]
    return new, anchors, status


def replay(program, x, groups, labels, track):
    hidden = [program.hidden(v, int(g)) for v, g in zip(x, groups)]
    anchors, margins, predictions, pairs = [], [], [], []
    for i in range(64):
        if int((hidden[i] @ program.weights).argmax()) == labels[i]:
            anchors = (anchors + [hidden[i]])[-8:]
    validation = []
    for i in range(64, len(x)):
        if i == 96:
            validation = [(hidden[j], int(labels[j])) for j in range(80, 96)]
            program = replace(program, threshold=median(margins))
            if track:
                program.save(OUT/"start.safetensors")
        logits = hidden[i] @ program.weights
        pred = int(logits.argmax())
        top = logits.topk(2).values
        margin = float(top[0]-top[1])
        if i < 96:
            margins.append(margin)
        prior, previous = program, anchors
        program, anchors, status = step(program, anchors, hidden[i], int(labels[i]), validation)
        if i < 96:
            continue
        predictions.append(dict(pred=pred, margin=margin, status=status,
                                advice=pred if margin > program.threshold else None))
        if track and pred != labels[i]:
            # Re-run a branch missing exactly this feedback. Keep its own causal anchor bank.
            branch, bank = prior, previous
            for j in range(i+1, min(i+11, len(x))):
                withheld = int((hidden[j] @ branch.weights).argmax())
                pairs.append(dict(source=i, later=j, withheld=withheld))
                branch, bank, _ = step(branch, bank, hidden[j], int(labels[j]), validation)
    return program, predictions, pairs


def main():
    torch.set_num_threads(1)
    rows = stream()
    meta = json.loads((OUT/"encoder.json").read_text())
    legacy = json.loads((CACHE/"hashed.json").read_text())
    assert meta["digest"] == fingerprint(rows) == legacy["digest"]
    assert hashlib.sha256((CACHE/"features.pt").read_bytes()).hexdigest() == meta["features_sha256"]
    z = torch.load(CACHE/"features.pt", weights_only=True, map_location="cpu")
    x, phrases = z[:240], z[240:]
    g = torch.tensor([r["context"] for r in rows])
    y = torch.tensor([r["label"] for r in rows])
    args = ACTIONS, CONTEXTS, x[:64], g[:64], y[:64]
    frozen = PolicyMemlet.compile(*args, phrases)
    centroid = PolicyMemlet.compile(*args)
    _, ablation, _ = replay(centroid, x, g, y, False)
    trained, decisions, pairs = replay(frozen, x, g, y, True)
    trained.save(OUT/"end.safetensors")
    start = PolicyMemlet.load(OUT/"start.safetensors")
    assert int(start.scores(x[96], int(g[96])).argmax()) == decisions[0]["pred"]
    restored = PolicyMemlet.load(OUT/"end.safetensors")
    assert torch.equal(trained.weights, restored.weights)
    cases = []
    for i in range(96, len(rows)):
        row = rows[i]
        info = decisions[i-96]
        predictions = controls(x[:i], g[:i], y[:i], x[i], int(g[i]))
        predictions.update(hashed=legacy["predictions"][i-96],
                           frozen=int(frozen.scores(x[i], int(g[i])).argmax()),
                           centroid=ablation[i-96]["pred"], memlet=info["pred"])
        cases.append(dict(index=i, **{k:v for k,v in row.items() if k != "text"},
                          scores=predictions, status=info["status"], advice=info["advice"], margin=info["margin"]))
    locality = {}
    for pair in pairs:
        a, b = (cases[pair[k]-96] for k in ("source","later"))
        pair.update(related=(a["topic"],a["context"]) == (b["topic"],b["context"]),
                    updated=b["scores"]["memlet"], gold=b["label"])
    for flag, name in ((True,"related"),(False,"unrelated")):
        group = [p for p in pairs if p["related"] == flag]
        locality[name] = dict(pairs=len(group), distinct_later=len({p["later"] for p in group}),
              changed=sum(p["updated"]!=p["withheld"] for p in group),
              fixed=sum(p["updated"]==p["gold"]!=p["withheld"] for p in group),
              broke=sum(p["withheld"]==p["gold"]!=p["updated"] for p in group))
    summaries = {}
    for key, group in (("all",cases),("before",cases[:24]),
                       ("changed",[r for r in cases[24:] if r["shifted"]]),
                       ("stable",[r for r in cases[24:] if not r["shifted"]])):
        summaries[key] = dict(n=len(group), **{k:sum(r["scores"][k]==r["label"] for r in group)
                                               for k in group[0]["scores"]})
    scores = summaries["all"]
    comparison = {}
    for name in cases[0]["scores"]:
        comparison[name] = dict(fixed=sum(r["scores"]["memlet"]==r["label"]!=r["scores"][name] for r in cases),
                                 broke=sum(r["scores"][name]==r["label"]!=r["scores"]["memlet"] for r in cases))
    gate = dict(accuracy=scores["memlet"]>max(scores[k] for k in CONTROL),
                related=locality["related"]["fixed"]>locality["related"]["broke"],
                unrelated=locality["unrelated"]["fixed"]>=locality["unrelated"]["broke"])
    begin = perf_counter()
    for _ in range(10):
        for i in range(96,len(x)):
            restored.advise(x[i],int(g[i]))
    elapsed = perf_counter()-begin
    summary = dict(hits=summaries, paired=comparison, locality=locality, gate=gate, passed=all(gate.values()),
                   actions=ACTIONS, contexts=CONTEXTS, digest=meta["digest"],
                   status=Counter(r["status"] for r in cases), threshold=trained.threshold,
                   advised=sum(r["advice"] is not None for r in cases),
                   correct_advice=sum(r["advice"]==r["label"] for r in cases),
                   program_bytes=(OUT/"end.safetensors").stat().st_size,
                   readout_ms=elapsed*1000/(10*len(cases)), hashed_seconds=legacy["seconds"])
    manifest = [{k:v for k,v in r.items() if k!="text"} for r in rows]
    for name, data in (("summary",summary),("episodes",manifest),("predictions",cases),("locality",pairs)):
        (OUT/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
