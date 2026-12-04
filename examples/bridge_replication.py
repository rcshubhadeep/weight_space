"""Matched within-model bridge experiment on Liquid and Qwen. Run from repo root."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from examples.family import Teacher
from examples.llml_block_bridge import fit_bridge, Bridge, replace
from examples.llml_temporal import TEST, cases, metrics, predict


def passages(split):
    path=Path("artifacts/boolq/data")/f"{split}-00000-of-00001.parquet"
    return pq.read_table(path, columns=["passage"]).column(0).to_pylist()


def select(rows, exclude):
    texts=sorted(set(rows)-exclude)
    random.Random(407).shuffle(texts)
    return [s for s in texts if len(s.split())>=80][:64]


@torch.inference_mode()
def run(path, name):
    torch.manual_seed(407)
    teacher=Teacher(path,"cuda")
    model=teacher.model
    validation=passages("validation")
    train=select(passages("train"),set(validation))
    test=select(validation,{validation[i] for i in TEST})
    start,stop=(11,16) if name=="qwen" else (10,14)
    tokens=lambda s: teacher.tokenizer.encode(s,add_special_tokens=False)
    fit_ids=torch.tensor([tokens(s)[:65] for s in train],device="cuda")
    assert fit_ids.shape==(64,65) and len(test)==64
    weights=fit_bridge(model,fit_ids,start,stop)
    center,bias,enc,dec=weights
    offset=(center,bias,enc[:,:0],dec[:0])
    out=Path("results/bridge_replication")
    out.mkdir(exist_ok=True,parents=True)
    save_file({k:v.cpu().contiguous() for k,v in zip(("center","bias","encoder","decoder"),weights)},
              out/f"{name}.safetensors")
    report=dict(model=name,revision=path.name if name=="liquid" else
                (path/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],
                blocks=[start,stop],depth=len(model.model.layers),rank=32,fit_positions=4096,
                bridge_scalars=sum(w.numel() for w in weights),
                passage_sha256={k:[hashlib.sha256(s.encode()).hexdigest() for s in v]
                                for k,v in (("fit",train),("test",test))},arms={})
    # Use identical visible text across tokenizers, with each model's own token targets.
    sequences=[torch.tensor(tokens(" ".join(s.split()[:48])),device="cuda")[None,:] for s in test]
    for arm,bridge in [("intact",None),("skip",Bridge()),("offset",Bridge(offset)),("fitted",Bridge(weights))]:
        losses,correct=[],[]
        conditions={}
        with replace(model.model.layers,bridge,start,stop) if bridge is not None else nullcontext():
            for seq in sequences:
                logits=model(seq[:,:-1],use_cache=False).logits[0].float()
                target=seq[0,1:]
                losses.append(float(F.cross_entropy(logits,target,reduction="sum")))
                correct.append(int((logits.argmax(-1)==target).sum()))
            for task in ("order","deadline"):
                rows=cases(validation,TEST,task)
                conditions[task]=metrics(rows,predict(teacher,None,rows))
        positions=sum(s.shape[1]-1 for s in sequences)
        report["arms"][arm]=dict(nll=sum(losses)/positions,positions=positions,correct=sum(correct),
                                 passage_loss_sums=losses,tasks=conditions)
        print(name,arm,round(sum(losses)/positions,3),conditions["order"]["both"],conditions["deadline"]["both"],flush=True)
    arms=report["arms"]
    report["fraction_loss_recovered"]=(arms["skip"]["nll"]-arms["fitted"]["nll"])/(arms["skip"]["nll"]-arms["intact"]["nll"])
    (out/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name",choices=["qwen","liquid"])
    p.add_argument("path",type=Path)
    args=p.parse_args()
    run(args.path,args.name)
