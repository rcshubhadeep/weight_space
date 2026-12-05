"""A fitted rank-one Qwen output edit for open-ended XSum generation."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from rouge_score.rouge_scorer import RougeScorer
from safetensors.torch import save_file
import torch
from torch import nn

from examples.family import Teacher


REVISION = "7d4d486c2f8ef850b1a11aead99b894ff3dd7da9"
METRICS = ("rouge1", "rouge2", "rougeL")
SCORER = RougeScorer(METRICS, use_stemmer=True)
INSTRUCTION = "Summarize the following news article in one sentence. Return only the summary."


def sample(path, count, seed):
    pf = pq.ParquetFile(path)
    wanted = set(np.random.default_rng(seed).choice(pf.metadata.num_rows, count, replace=False))
    rows = []
    start = 0
    for batch in pf.iter_batches(batch_size=1024):
        take = [i for i in range(batch.num_rows) if start+i in wanted]
        if take:
            rows.extend(batch.take(take).to_pylist())
        start += batch.num_rows
    assert len(rows) == count
    return rows


def inputs(tok, row):
    article = tok.encode(row["document"], add_special_tokens=False)[:512]
    text = INSTRUCTION + "\n\n" + tok.decode(article, clean_up_tokenization_spaces=False)
    return tok.apply_chat_template([dict(role="user",content=text)], tokenize=False, add_generation_prompt=True)


def fit(net, tok, rows):
    head = net.get_output_embeddings()
    hs, ys = [], []
    for row in rows:
        ctx = tok.encode(inputs(tok,row),add_special_tokens=False)
        answer = tok.encode(row["summary"],add_special_tokens=False) + [tok.eos_token_id]
        seq = torch.tensor([ctx+answer[:-1]],device=head.weight.device)
        state = net.model(seq,use_cache=False).last_hidden_state[0,len(ctx)-1:]
        hs.append(state)
        ys.extend(answer)
    hidden = torch.cat(hs)
    y = torch.tensor(ys,device=hidden.device)
    actual = torch.bincount(y,minlength=head.out_features)
    expected = torch.zeros_like(actual,dtype=torch.float32)
    for h in hidden.split(32):
        expected += head(h).float().softmax(-1).sum(0)
    # Smoothed token-frequency correction learned only from training references.
    direction = ((actual+2)/(expected+2)).log().clamp(-3,3)
    # Second-order next-token loss along that direction, ridge-regularized
    # around a unit-strength constant tilt. No free per-token classifier.
    mean, curvature = [], []
    for h in hidden.split(32):
        p = head(h).float().softmax(-1)
        m = p @ direction
        mean.append(m)
        curvature.append((p @ direction.square()-m.square()).clamp_min(1e-5))
    v = torch.cat(curvature)
    x = hidden.float()
    gram = x.T @ (v[:,None]*x)
    gram.diagonal().add_(.1*gram.diagonal().mean())
    key = torch.linalg.solve(gram,x.T @ (direction[y]-torch.cat(mean)-v))
    return direction,key,len(y)


class Readout(nn.Module):
    def __init__(self,head,direction,key,strength):
        super().__init__()
        self.head,self.direction,self.key,self.strength=head,direction,key,strength

    def forward(self,h):
        gain = 1. if self.key is None else (1.+h.float()@self.key).unsqueeze(-1)
        return self.head(h).float()+self.strength*gain*self.direction


@contextmanager
def installed(net,direction,key,strength):
    original=net.get_output_embeddings()
    if strength:
        net.set_output_embeddings(Readout(original,direction,key,strength))
    try:
        yield
    finally:
        net.set_output_embeddings(original)


def generate(net,tok,rows):
    outputs=[]
    for start in range(0,len(rows),8):
        texts=[inputs(tok,r) for r in rows[start:start+8]]
        batch=tok(texts,add_special_tokens=False,padding=True,return_tensors="pt").to("cuda")
        ids=net.generate(**batch,do_sample=False,max_new_tokens=64,pad_token_id=tok.pad_token_id)
        outputs.extend(tok.batch_decode(ids[:,batch.input_ids.shape[1]:],skip_special_tokens=True))
    return [s.strip() for s in outputs]


def measure(rows,outputs):
    scores=[SCORER.score(r["summary"],s) for r,s in zip(rows,outputs,strict=True)]
    return np.array([[100*row[k].fmeasure for k in METRICS] for row in scores])


@torch.inference_mode()
def run(model,data,out):
    sets={s:sample(next((data/"data").glob(s+"-*.parquet")),n,seed)
          for s,n,seed in [("train",128,512),("validation",32,513),("test",160,514)]}
    ids=[r["id"] for rows in sets.values() for r in rows]
    hashes=[hashlib.sha256(" ".join(r["document"].lower().split()).encode()).hexdigest()
            for rows in sets.values() for r in rows]
    assert len(ids)==len(set(ids)) and len(hashes)==len(set(hashes))
    teacher=Teacher(model,"cuda")
    net,tok=teacher.model,teacher.tokenizer
    direction,key,positions=fit(net,tok,sets["train"])
    out.mkdir(exist_ok=True,parents=True)
    save_file(dict(direction=direction.cpu(),key=key.cpu()),out/"rank_one.safetensors")
    report=dict(data_revision=REVISION,model_revision=(model/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],
                ids={s:[r["id"] for r in rows] for s,rows in sets.items()},fit_tokens=positions,
                validation={},strength={},test={},paired={})
    # Select among positive strengths on validation. Report both interventions even if worse.
    val=sets["validation"]
    for name,k in [("constant",None),("fitted",key)]:
        grid={}
        for strength in (.5,1.):
            with installed(net,direction,k,strength):
                grid[strength]=float(measure(val,generate(net,tok,val))[:,-1].mean())
        report["validation"][name]=grid
        report["strength"][name]=max(grid,key=grid.get)
        print(name,grid,flush=True)
    rows=sets["test"]
    outputs={"lead_sentence":[re.split(r"(?<=[.!?])\s+|\n+",r["document"].strip(),maxsplit=1)[0] for r in rows]}
    for name,k in [("intact",None),("constant",None),("fitted",key)]:
        with installed(net,direction,k,report["strength"].get(name,0)):
            outputs[name]=generate(net,tok,rows)
        print(name,measure(rows,outputs[name]).mean(0),flush=True)
    values={k:measure(rows,v) for k,v in outputs.items()}
    for name,m in values.items():
        report["test"][name]=dict(zip(METRICS,m.mean(0).tolist()))
    draws=np.random.default_rng(515).integers(len(rows),size=(2000,len(rows)))
    for name in ("intact","constant","lead_sentence"):
        d=values["fitted"]-values[name]
        report["paired"][name]=dict(delta=d.mean(0).tolist(),interval=np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist())
    report["generated"]={k:v for k,v in outputs.items() if k!="lead_sentence"}
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,default=Path("artifacts/qwen2.5-1.5b-instruct"))
    p.add_argument("--data",type=Path,default=Path("artifacts/xsum"))
    p.add_argument("--out",type=Path,default=Path("results/xsum_rank_one"))
    run(**vars(p.parse_args()))
