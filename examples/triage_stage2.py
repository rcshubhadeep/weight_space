"""Evaluate both triage tasks on the same Firefox snapshot, using 2023-only selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from examples.family import Teacher
from examples.triage_children import COMPONENTS, DATA, FEATURES, OUT, dataset, encode, labels, scores


def priority(s, y, threshold=0):
    # Pairwise AUROC gives half credit to tied scores (including all-high baselines).
    y = np.asarray(y) > 0
    diff = s[y,None] - s[~y]
    p = s > threshold
    tp = (p & y).sum()
    return dict(auc=float((np.mean(diff>0)+.5*np.mean(diff==0))), flagged=int(p.sum()),
                f1=float(2*tp/max(1,p.sum()+y.sum())), recall=float(tp/y.sum()),
                precision=float(tp/max(1,p.sum())))


def cutoff(s,y):
    return max(np.r_[s.min()-1,np.unique(s)],key=lambda c:priority(s,y,c)["f1"])


def evaluate(pred,y,missing):
    return {**scores(pred,y), "priority":priority(pred[:,8],y[:,8]),
            "no_route_cue_accuracy":float(np.mean(pred[missing,:8].argmax(1)==y[missing,:8].argmax(1)))}


def kernel_fit(x,y,z,method):
    center=x.mean(0)
    x=x-center
    scale=np.sqrt(np.mean((x*x).sum(1)))+1e-8
    x=x/scale
    z=(z-center)/scale
    k=x@x.T+1
    cross=z@x.T+1
    if method=="ridge":
        return cross@np.linalg.solve(k+np.eye(len(k))*.3,y)
    # L2-regularized binary logistic regression in the same linear feature space.
    targets=(y>0).astype(float)
    alpha=np.zeros_like(targets)
    for _ in range(12):
        prob=1/(1+np.exp(-np.clip(k@alpha,-30,30)))
        for c in range(y.shape[1]):
            d=prob[:,c]*(1-prob[:,c])
            alpha[:,c]-=np.linalg.solve(d[:,None]*k+.3*np.eye(len(k)),
                                       prob[:,c]-targets[:,c]+.3*alpha[:,c])
    return cross@alpha


def prompt(component,reverse):
    names=COMPONENTS if component else ["P3 through P5","P1 or P2"]
    if reverse:
        names=names[::-1]
    intro="Route this Firefox bug to its component. " if component else "Predict this Firefox bug's triage priority. "
    options=" ".join(f"{chr(65+i)} = {n}." for i,n in enumerate(names))
    return intro+options+" Choose one letter.\nTitle: "


def fresh_rows(train, old):
    seen={" ".join(r["summary"].lower().split()) for r in train+old}
    rows=[]
    for r in sorted(json.loads((DATA.parent/"2026.json").read_text(encoding="utf-8-sig")),key=lambda r:r["id"]):
        assert r["creation_time"].startswith("2026") and r["component"] in COMPONENTS
        title=" ".join(r["summary"].lower().split())
        if title not in seen:
            rows.append(r)
            seen.add(title)
    return rows


@torch.inference_mode()
def run(model_path,qwen,fresh=False):
    teacher=Teacher(model_path,"cuda")
    model=teacher.model
    tok=teacher.tokenizer
    train,test=dataset()
    if fresh:
        test=fresh_rows(train,test)
    y,t=labels(train),labels(test)
    idx_by_class=[np.random.default_rng(317+c).permutation(np.where(y[:,c]==1)[0]) for c in range(8)]
    pool=np.concatenate([ix[:16] for ix in idx_by_class])
    rows=[train[i] for i in pool]+test
    yy=np.concatenate([y[pool],t])
    missing=np.array([not encode(r["summary"],FEATURES)[:112].any() for r in test])
    ids=[tok.encode(" "+chr(65+i),add_special_tokens=False) for i in range(8)]
    assert all(len(x)==1 for x in ids)
    ids=[x[0] for x in ids]
    layers=len(model.model.layers)
    depths=[layers//4,layers//2,3*layers//4,layers]
    def forward(rows,prefix,depths=(),cap=False):
        values={d:[] for d in depths}
        raw,inputs=[],[]
        def save_input(_,args):
            inputs.append(args[0][:,-1].float().cpu())
        hook=model.model.layers[-1].mlp.down_proj.register_forward_pre_hook(save_input) if cap else None
        try:
            for i in range(0,len(rows),12):
                titles=[r["summary"] for r in rows[i:i+12]]
                strings=titles if prefix is None else [tok.apply_chat_template(
                    [dict(role="user",content=prefix+s)],tokenize=False,add_generation_prompt=True,
                    enable_thinking=False)+"Answer:" for s in titles]
                enc=tok(strings,padding=True,return_tensors="pt",add_special_tokens=False).to("cuda")
                h=model.model(**enc,use_cache=False,output_hidden_states=bool(depths))
                for d in depths:
                    values[d].append(h.hidden_states[d][:,-1].float().cpu().numpy())
                if prefix is not None:
                    last=h.last_hidden_state[:,-1]
                    raw.append(F.linear(last,model.get_output_embeddings().weight[ids]).float().cpu().numpy())
        finally:
            if hook: hook.remove()
        return {d:np.concatenate(v) for d,v in values.items()},np.concatenate(raw) if raw else None,inputs
    feats,_,_=forward(rows,None,depths)
    result={"model":str(model_path.name),"depths":depths,"test_ids":[r["id"] for r in test],
            "fit_ids":[r["id"] for r in rows[:128]],"probes":{}}
    predictions={}
    for budget in (16,32,64,128):
        group=np.arange(128).reshape(8,16)[:,:budget//8]
        dev=group[:,-max(1,budget//32):].flatten()
        fit=group[:,:group.shape[1]-len(dev)//8].flatten()
        for method in ("ridge","logistic"):
            best=[None,None]
            for d in depths:
                s=kernel_fit(feats[d][fit],yy[fit],feats[d][dev],method)
                threshold=cutoff(s[:,8],yy[dev,8]) if len(set(yy[dev,8]))==2 else 0.
                route=scores(s,yy[dev])["route_macro_f1"]
                binary=s[:,8]>threshold
                pos=yy[dev,8]>0
                quality=2*(binary&pos).sum()/max(1,binary.sum()+pos.sum())
                for j,val in enumerate((route,quality)):
                    if best[j] is None or val>best[j][0]: best[j]=(float(val),d,float(threshold))
            cols=[]
            for j,(_,d,thr) in enumerate(best):
                s=kernel_fit(feats[d][fit],yy[fit],feats[d][128:],method)
                cols.append(s[:,:8] if j==0 else s[:,8:9]-thr)
            pred=np.column_stack(cols)
            key=f"{method}_{budget}"
            result["probes"][key]=dict(selected=best,fit=len(fit),dev=len(dev),**evaluate(pred,t,missing))
            if budget==128: predictions[key]=pred
    print("probes complete",flush=True)
    for rev in (False,True):
        parts=[]
        for routing in (True,False):
            _,s,_=forward(test,prompt(routing,rev))
            n=8 if routing else 2
            s=s[:,:n]
            if rev:s=s[:,::-1]
            parts.append(s if routing else s[:,1:2]-s[:,0:1])
        pred=np.column_stack(parts)
        key="reversed" if rev else "raw"
        predictions[key]=pred
        result[key]=evaluate(pred,t,missing)
    if qwen:
        # Fit actual last-block down-projection writes separately for the two prompts.
        # Constrain updates to the span of answer vectors. Select scale using 2023 alone.
        parts=[]
        edits=[]
        for routing in (True,False):
            n=8 if routing else 2
            group=np.arange(128).reshape(8,16)
            fit=group[:,:12].flatten()
            dev=group[:,12:].flatten()
            _,raw,chunks=forward(rows[:128],prompt(routing,False),cap=True)
            raw=torch.tensor(raw[:,:n],device="cuda")
            x=torch.cat(chunks).cuda()
            target=yy[:128,:8] if routing else np.column_stack((yy[:128,8]<0,yy[:128,8]>0))
            target=torch.tensor(target,device="cuda",dtype=torch.float32)
            # Learn residuals against the unedited scores, ignoring common logit offset.
            residual=3*(target-target.mean(1,keepdim=True))-(raw-raw.mean(1,keepdim=True))
            dictionary=model.get_output_embeddings().weight[ids[:n]].float()
            directions=torch.linalg.pinv(dictionary)
            xf=x[fit]
            gram=xf@xf.T
            gram.diagonal().add_(.05*gram.diagonal().mean())
            delta=directions@torch.linalg.solve(gram,residual[fit]).T@xf
            weight=model.model.layers[-1].mlp.down_proj.weight
            original=weight.clone()
            best=None
            try:
                for scale in (0,.25,1,4):
                    weight.copy_((original.float()+scale*delta).to(weight.dtype))
                    _,tmp,_=forward([rows[i] for i in dev],prompt(routing,False))
                    if routing:
                        mock=np.column_stack((tmp,np.zeros(len(dev))))
                        score=scores(mock,yy[dev])["route_macro_f1"]
                    else:
                        score=priority(tmp[:,1]-tmp[:,0],yy[dev,8])["f1"]
                    if best is None or score>best[0]:best=(score,scale)
                weight.copy_((original.float()+best[1]*delta).to(weight.dtype))
                _,s,_=forward(test,prompt(routing,False))
                parts.append(s if routing else s[:,1:2]-s[:,0:1])
                edits.append(dict(scale=best[1],changed=int((weight!=original).sum())))
            finally:
                weight.copy_(original)
        predictions["edited"]=np.column_stack(parts)
        result["edited"]=dict(edits=edits,**evaluate(predictions["edited"],t,missing))
    stem=OUT/(("stage2_qwen" if qwen else "stage2_liquid")+("_2026" if fresh else ""))
    stem.with_suffix(".json").write_text(json.dumps(result,indent=2))
    np.savez_compressed(stem.with_suffix(".npz"),**predictions)
    print(stem,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--qwen",action="store_true")
    p.add_argument("--fresh",action="store_true")
    args=p.parse_args()
    run(args.model,args.qwen,args.fresh)
