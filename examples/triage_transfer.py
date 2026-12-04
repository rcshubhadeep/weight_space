"""Supervised donor-to-Liquid residual bridge, frozen backbones and 2023-only selection."""
import argparse
import gc
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

from examples.family import Teacher
from examples.triage_children import COMPONENTS, DATA, dataset
from examples.triage_stage2 import prompt


def f1(p,y):
    return float(np.mean([2*np.sum((p==i)&(y==i))/max(1,np.sum(p==i)+np.sum(y==i)) for i in range(8)]))


def capture(teacher,rows,depths):
    feature={d:[] for d in depths}
    scores=[]
    for i in range(0,len(rows),12):
        texts=[teacher.tokenizer.apply_chat_template([dict(role="user",content=prompt(True,False)+r["summary"])],
               tokenize=False,add_generation_prompt=True,enable_thinking=False)+"Answer:" for r in rows[i:i+12]]
        enc=teacher.tokenizer(texts,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
        states=teacher.model.model(**enc,output_hidden_states=bool(depths),use_cache=False)
        ids=[teacher.tokenizer.encode(" "+chr(65+j),add_special_tokens=False) for j in range(8)]
        assert all(len(x)==1 for x in ids)
        weight=teacher.model.get_output_embeddings().weight[[x[0] for x in ids]]
        scores.append(F.linear(states.last_hidden_state[:,-1],weight).float().cpu().numpy())
        for d in depths:
            feature[d].append(states.hidden_states[d][:,-1].float().cpu().numpy())
    return {d:np.concatenate(v) for d,v in feature.items()},np.concatenate(scores),weight


def regress(x,target,n,penalty=.1):
    centered=x-x[:n].mean(0)
    gram=centered[:n]@centered[:n].T
    gram[np.diag_indices_from(gram)] += penalty*gram.diagonal().mean()+1e-6
    alpha=np.linalg.solve(gram,target[:n]-target[:n].mean(0))
    return centered@centered[:n].T@alpha+target[:n].mean(0)


@torch.inference_mode()
def run(donor,liquid,name="qwen",replication=False,standalone=False):
    train,old=dataset()
    latest=json.loads((DATA.parent/"2026.json").read_text(encoding="utf-8-sig"))
    seen={" ".join(r["summary"].lower().split()) for r in train+old+latest}
    source=DATA.parent/"transfer_2024.json"
    used_ids={r["id"] for r in train+old+latest}
    if replication or standalone:
        previous=json.loads(source.read_text(encoding="utf-8-sig"))
        seen.update(" ".join(r["summary"].lower().split()) for r in previous)
        used_ids.update(r["id"] for r in previous)
        source=DATA.parent/"donor_replication.json"
    if standalone:
        previous=json.loads(source.read_text(encoding="utf-8-sig"))
        seen.update(" ".join(r["summary"].lower().split()) for r in previous)
        used_ids.update(r["id"] for r in previous)
        source=DATA.parent/"standalone_2021.json"
    test=[]
    for r in sorted(json.loads(source.read_text(encoding="utf-8-sig")),key=lambda r:r["id"]):
        text=" ".join(r["summary"].lower().split())
        if text not in seen and r["id"] not in used_ids:
            test.append(r)
            seen.add(text)
    rng=np.random.default_rng(421)
    groups=[rng.permutation([i for i,r in enumerate(train) if r["component"]==c])[:20] for c in COMPONENTS]
    assert min(map(len,groups))==20
    rows=[train[i] for part in (slice(0,15),slice(15,20)) for g in groups for i in g[part]]+test
    n,split=120,160
    y=np.array([COMPONENTS.index(r["component"]) for r in rows])
    q=Teacher(donor,"cuda")
    depth=len(q.model.model.layers)
    torch.cuda.synchronize()
    start=time.perf_counter()
    features,qs,w=capture(q,rows,[depth*i//4 for i in range(1,5)])
    donor_seconds=time.perf_counter()-start
    del q,w
    gc.collect()
    torch.cuda.empty_cache()
    l=Teacher(liquid,"cuda")
    net=l.model.model
    raw=[]
    def save(_,args):
        raw.append(args[0][:,-1].clone())
    hook=net.embedding_norm.register_forward_pre_hook(save)
    try:
        torch.cuda.synchronize()
        start=time.perf_counter()
        own,ls,w=capture(l,rows,[6,12,18,24] if standalone else [12])
        liquid_seconds=time.perf_counter()-start
    finally:
        hook.remove()
    h=torch.cat(raw)
    def read(z):
        return torch.cat([F.linear(net.embedding_norm(batch),w) for batch in z.split(12)]).float().cpu().numpy()
    assert np.array_equal(read(h).argmax(1),ls.argmax(1))
    # A ridge map predicts missing letter evidence. Lift its eight coefficients into
    # Liquid's final residual stream using the frozen norm gain and answer rows.
    lift=torch.linalg.pinv(w.float()*net.embedding_norm.weight.float()).T
    rms=h.float().square().mean(1,keepdim=True).sqrt()
    def injection(v):
        return torch.tensor(v,device="cuda",dtype=torch.float32)@lift
    def apply(v):
        return read((h.float()+rms*injection(v)).to(h.dtype))
    target=3*(np.eye(8)[y[:n]]-1/8)-(ls[:n]-ls[:n].mean(1,keepdims=True))
    dev=slice(n,split)
    candidates={}
    choices={}
    if standalone:
        for family,inputs in [("donor_readout",features),("liquid_readout",own)]:
            best=-1
            for depth,x in inputs.items():
                for penalty in (.025,.1,.4):
                    logits=regress(x,np.eye(8)[y[:n]],n,penalty)
                    metric=f1(logits[dev].argmax(1),y[dev])
                    if metric>best:
                        best=metric
                        choices[family]=[depth,penalty,metric]
                        candidates[family]=logits
    for family,inputs in [("bridge",features),("score_bridge",{"letters":qs}),("self",own)]:
        best=-1
        for depth,x in inputs.items():
            shift=regress(x,target,n)
            for strength in (.25,1.,2.):
                v=strength*shift
                logits=apply(v)
                metric=f1(logits[dev].argmax(1),y[dev])
                if metric>best:
                    best=metric
                    choices[family]=[depth,strength,metric]
                    candidates[family]=logits
                    if family=="bridge": selected=v.copy()
    shuf=selected.copy()
    shuf[split:]=np.roll(shuf[split:],1,axis=0)
    candidates["shuffled"]=apply(shuf)
    # Run an actual forward with the selected correction attached to Liquid.
    audit_start=split-split%12
    audit_stop=((split+12+11)//12)*12
    audit_cursor=audit_start
    def inject(_,args):
        nonlocal audit_cursor
        z=args[0].clone()
        idx=slice(audit_cursor,audit_cursor+len(z))
        z[:,-1]=(z[:,-1].float()+rms[idx]*injection(selected[idx])).to(z.dtype)
        audit_cursor+=len(z)
        return (z,*args[1:])
    hook=net.embedding_norm.register_forward_pre_hook(inject)
    try:
        _,audit,_=capture(l,rows[audit_start:audit_stop],[])
    finally:
        hook.remove()
    audit=audit[split-audit_start:split-audit_start+12]
    agreement=int(sum(audit.argmax(1)==candidates["bridge"][split:split+12].argmax(1)))
    assert agreement==12
    candidates.update(liquid=ls)
    candidates[name]=qs
    # Equal budget score ensembling; choose mixture on development cases.
    blend=max((0,.25,.5,.75,1),key=lambda a:f1(((1-a)*ls[dev]+a*qs[dev]).argmax(1),y[dev]))
    candidates["blend"]=(1-blend)*ls+blend*qs
    base=ls[split:].argmax(1)==y[split:]
    result=dict(donor=name,donor_revision=(donor/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],row_ids=[r["id"] for r in rows],gold=y.tolist(),fit=n,dev=split-n,test=len(test),
                selection=choices,blend=blend,live_audit=agreement,arms={})
    for arm,s in candidates.items():
        p=s[split:].argmax(1)
        ok=p==y[split:]
        result["arms"][arm]=dict(macro_f1=f1(p,y[split:]),correct=int(sum(ok)),
                                  fixed=int(sum(ok&~base)),broken=int(sum(~ok&base)),predictions=p.tolist())
        print(arm,round(f1(p,y[split:]),3),sum(ok&~base),sum(~ok&base),flush=True)
    filename=f"transfer_replication_{name}.json" if replication else "transfer_2024.json"
    if standalone:
        filename=f"standalone_2021_{name}.json"
        result["capture_seconds"]={"donor":donor_seconds,"liquid":liquid_seconds,"titles":len(rows)}
    (Path("results/triage_children")/filename).write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("donor",type=Path)
    p.add_argument("--name",choices=["qwen","smollm2"],default="qwen")
    p.add_argument("--replication",action="store_true")
    p.add_argument("--standalone",action="store_true")
    p.add_argument("liquid",type=Path)
    args=p.parse_args()
    if args.name != "qwen" and not (args.replication or args.standalone):
        p.error("Use --replication for the SmolLM2 donor comparison.")
    run(args.donor,args.liquid,args.name,args.replication,args.standalone)
