"""Fit, export and evaluate two CPU triage readouts on public Firefox bug summaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter_ns
import zlib

import numpy as np

from examples.triage_fetch import COMPONENTS, DATA

GROUPS = [
    "address bar|urlbar|url bar|awesomebar|autocomplete|suggestion|omnibox|search mode|search term|quick suggest|one-off|typeahead|megabar|location bar",
    "bookmark|history|places|library window|sidebar history|star button|synced bookmark|recently visited|visit count|frecency|import wizard|organizer|separator|folder tree",
    "download|progress indicator|save file|save as|partial file|transfers|file picker|cancel transfer|open containing folder|quarantine|virus scan|file size|show in folder|retry button",
    "new tab|newtab|about:home|activity stream|pocket|top sites|shortcuts|wallpaper|sponsored|weather widget|personalize|discovery stream|recommended stories|highlights",
    "pdf|annotation|acroform|signature|page thumbnail|highlight tool|text layer|form field|ink editor|page rotation|document viewer|stamp tool|page scale|drawing tool",
    "session|restore|closed window|closed tab|previous window|reopen|recovery file|startup recovery|sessionstore|undo close|after restarting|after restart|last window|crash recovery",
    "tab strip|tab group|pinned tab|tabbrowser|tab bar|tab preview|vertical tab|move tab|drag tab|container tab|tab switch|tab hover|duplicate tab|tab overflow",
    "toolbar|customiz|overflow menu|hamburger|menu button|widget|unified extensions|navigation bar|menubar|menu bar|button placement|title bar|titlebar|palette",
]
PRIORITY = "data loss|crash|regression|unusable|broken|hang|freeze|cannot|fails|blocked|intermittent|polish|typo|cleanup|refactor|telemetry"
FEATURES = "|".join([*GROUPS, PRIORITY]).split("|")
OUT = Path("results/triage_children")


def encode(text, features):
    text = " ".join(text.lower().split())
    return np.array([term in text for term in features] + [True], dtype=np.float32)


def prior():
    # Direct numeric authorship. Routing rows correspond to the eight named groups.
    w = np.zeros((129,9),np.float32)
    for c in range(8):
        w[14*c:14*c+14,c] = 0.85
    w[112:128,8] = [1.4,1.3,1.0,1.2,.9,1,.9,.7,.6,1,.2,-.7,-.8,-.6,-.6,-.3]
    w[-1,8] = -.45
    return w


def bow(text):
    tokens = re.findall(r"[a-z0-9]+",text.lower())
    vec = np.zeros(4097,np.float32)
    for term in tokens + [" ".join(pair) for pair in zip(tokens,tokens[1:])]:
        vec[zlib.crc32(term.encode())%4096] = 1
    vec[-1] = 1
    return vec


def fit(x,y,w):
    # Dual ridge: same penalty (2), features, and label budget for both prior arms.
    residual = y-x@w
    return (w + x.T @ np.linalg.solve(x@x.T + 2*np.eye(len(x)), residual)).astype(np.float32)


def scores(pred, target):
    guessed, actual = pred[:,:8].argmax(1), target[:,:8].argmax(1)
    def f1(a,b):
        return 2*(a & b).sum()/max(1,a.sum()+b.sum())
    p,y = pred[:,8]>0,target[:,8]>0
    return dict(route_accuracy=float(np.mean(guessed==actual)),
                route_macro_f1=float(np.mean([f1(guessed==i,actual==i) for i in range(8)])),
                priority_f1=float(f1(p,y)), priority_recall=float((p&y).sum()/max(1,y.sum())),
                priority_precision=float((p&y).sum()/max(1,p.sum())))


def dataset():
    rows = json.loads(DATA.read_text(encoding="utf-8"))
    seen = set()
    parts = ([],[])
    for r in sorted(rows,key=lambda r:r["id"]):
        key = " ".join(r["summary"].lower().split())
        if key not in seen:
            parts[int(r["creation_time"][:4]=="2025")].append(r)
            seen.add(key)
    return parts


def labels(rows):
    y = np.zeros((len(rows),9),np.float32)
    for i,r in enumerate(rows):
        y[i,COMPONENTS.index(r["component"])] = 1
        y[i,8] = 1 if r["priority"] in ("P1","P2") else -1
    return y


def infer(path,text):
    with np.load(path,allow_pickle=False) as data:
        values = encode(text,data["features"].tolist())@data["weights"]
        return dict(component=str(data["components"][values[:8].argmax()]),high_priority=bool(values[8]>0))


def run():
    assert len(FEATURES)==128 and len(set(FEATURES))==128
    train,test = dataset()
    x,z = [np.stack([encode(r["summary"],FEATURES) for r in rows]) for rows in (train,test)]
    xb,zb = [np.stack([bow(r["summary"]) for r in rows]) for rows in (train,test)]
    y,t = labels(train),labels(test)
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(OUT/"authored.npz",weights=prior(),features=FEATURES,components=COMPONENTS)
    report=dict(snapshot_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),train=len(y),test=len(t),
                test_counts=t[:,:8].sum(0).tolist(),test_high=int((t[:,8]>0).sum()),
                authored=scores(z@prior(),t),budgets={},test_ids=[r["id"] for r in test])
    for budget in (16,32,64,128):
        runs = []
        for seed in range(10):
            rng = np.random.default_rng(317+seed)
            idx = np.concatenate([rng.permutation(np.where(y[:,c]==1)[0])[:budget//8] for c in range(8)])
            assert len(idx)==budget
            arms={}
            for name,xt,zt,w in [("fitted",x,z,np.zeros_like(prior())),("combined",x,z,prior()),
                                 ("bag",xb,zb,np.zeros((4097,9),np.float32))]:
                weights = fit(xt[idx],y[idx],w)
                arms[name]=scores(zt@weights,t)
                if budget==128 and seed==0 and name=="combined":
                    path=OUT/"children.npz"
                    np.savez_compressed(path,weights=weights,features=FEATURES,components=COMPONENTS)
                    first=infer(path,test[0]["summary"])
                    expected=z[0]@weights
                    assert first==dict(component=COMPONENTS[expected[:8].argmax()],high_priority=bool(expected[8]>0))
                    times=[]
                    for row in test:
                        start=perf_counter_ns()
                        v=encode(row["summary"],FEATURES)@weights
                        _=COMPONENTS[v[:8].argmax()], bool(v[8]>0)
                        times.append(perf_counter_ns()-start)
                    report["deployment"]=dict(bytes=path.stat().st_size,weight_bytes=weights.nbytes,
                                             median_us=float(np.median(times)/1000),runtime="Python and NumPy")
            runs.append(arms)
        report["budgets"][budget]=runs
    (OUT/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("train/test/high",len(y),len(t),report["test_high"],"authored",report["authored"],report["deployment"])
    for budget,runs in report["budgets"].items():
        print(budget,{a:[round(np.mean([r[a][m] for r in runs]),3) for m in ("route_macro_f1","priority_f1","priority_recall")] for a in runs[0]})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title")
    parser.add_argument("--weights",type=Path,default=OUT/"children.npz")
    args=parser.parse_args()
    if args.title:
        print(infer(args.weights,args.title))
    else:
        run()
