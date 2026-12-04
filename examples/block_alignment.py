"""Native rank-32 control, single-interface ablations and held-out state diagnostics."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn

from examples.block_transplant import (FittedMap, LowRankMap, Transplant, boundary_pairs, observe,
                                      replace, scores, split_rows)
from examples.family import Teacher
from examples.triage_stage2 import prompt
from examples.triage_transfer import f1
from scripts.llml_donor_comparison import macro_f1


class Native(nn.Module):
    def __init__(self, block, entry=None, exit_map=None, capture_features=False):
        super().__init__()
        self.block,self.entry,self.exit_map=block,entry,exit_map
        self.capture_features=capture_features

    def forward(self,x,**kwargs):
        z=self.entry(x) if self.entry is not None else x
        y=self.block(z,**kwargs)
        if self.capture_features or (self.entry is None and self.exit_map is None):
            return y
        if self.exit_map is None:
            return x+(y-z)
        return x+self.exit_map(y)


def restored_map(params,prefix):
    # Restore the fitted transform without fitting or allocating training matrices.
    return FittedMap(**{k:params[prefix+"."+k].cuda()
                        for k in ("center","bias","encoder","decoder")})


class Errors:
    def __init__(self):
        self.totals=np.zeros(4)

    def add(self,pred,target):
        a,b=pred.float(),target.float()
        self.totals += [float((a-b).square().sum()),float(b.square().sum()),
                        float(torch.nn.functional.cosine_similarity(a,b,dim=-1).sum()),len(b)]

    def report(self):
        e,n,c,k=self.totals
        return dict(relative_rmse=float(np.sqrt(e/n)),mean_cosine=c/k,positions=int(k))


@torch.inference_mode()
def run(recipient,qwen,smol):
    folder=Path("results/block_transplant")
    ref=json.loads((folder/"qwen.json").read_text())
    fit,test=split_rows()
    assert ref["ids"]==[r["id"] for r in test] and ref["fit_ids"]==[r["id"] for r in fit]
    gold=np.array(ref["gold"])
    teacher=Teacher(recipient,"cuda")
    teacher.tokenizer.padding_side="right"
    def render(rows):
        return [teacher.tokenizer.apply_chat_template(
            [dict(role="user",content=prompt(True,False)+r["summary"])],tokenize=False,
            add_generation_prompt=True,enable_thinking=False)+"Answer:" for r in rows]
    train_text,test_text=render(fit),render(test)
    depth=12
    layers=teacher.model.model.layers
    block=layers[depth]
    train=observe(teacher,train_text,depth)
    held=observe(teacher,test_text,depth)
    rng=np.random.default_rng(421)
    xs=torch.cat([x[boundary_pairs(a,a)[0]] for x,_,a in train])
    ix=rng.choice(len(xs),4096,replace=False)
    x=xs[ix].cuda()
    entry=LowRankMap(x,x)
    target=torch.cat([(y-x).float() for x,y,_ in train])
    ix=rng.choice(len(target),4096,replace=False)
    def mapped_states(text):
        with replace(layers,Native(block,entry,capture_features=True),depth,depth+1):
            return observe(teacher,text,depth)
    mapped=mapped_states(train_text)
    def fit_exit(states):
        return LowRankMap(torch.cat([y for _,y,_ in states])[ix].cuda(),target[ix].cuda())
    exit_map=fit_exit(mapped)
    exit_only=fit_exit(train)
    arms={}
    for name,wrapper in [("identity",Native(block)),("entry_only",Native(block,entry)),
                         ("exit_only",Native(block,exit_map=exit_only)),("both",Native(block,entry,exit_map))]:
        with replace(layers,wrapper,depth,depth+1):
            pred=scores(teacher,test_text)
        arms[name]=dict(macro_f1=f1(pred,gold),correct=int(sum(pred==gold)),predictions=pred.tolist())
        print(name,arms[name]["macro_f1"],flush=True)
    assert arms["identity"]["predictions"]==ref["arms"]["intact"]["predictions"]
    params={prefix+"."+k:v.cpu() for prefix,m in [("entry",entry),("both",exit_map),("exit_only",exit_only)]
            for k,v in m.state_dict().items()}
    save_file(params,folder/"liquid_control.safetensors")
    mapped=mapped_states(test_text)
    teacher.model.cpu()
    torch.cuda.empty_cache()
    alignment={}
    comparisons={}
    interventions={}
    draws=np.random.default_rng(421).integers(len(gold),size=(2000,len(gold)))
    native_pred=np.array(arms["both"]["predictions"])
    for name,path in [("liquid",recipient),("qwen",qwen),("smollm2",smol)]:
        if name=="liquid":
            other=held
        else:
            source=Teacher(path,"cuda")
            source.tokenizer.padding_side="right"
            d=len(source.model.model.layers)//2
            other=observe(source,test_text,d)
            weights=load_file(folder/f"{name}.safetensors")
            entry=restored_map(weights,"entry")
            exit_map=restored_map(weights,"transplant")
            hybrid=Transplant(entry,source.model.model.layers[d],source.model.model.rotary_emb)
            report=json.loads((folder/f"{name}.json").read_text())
            assert (report["ids"],report["gold"])==(ref["ids"],ref["gold"])
            p=np.array(report["arms"]["transplant"]["predictions"])
            delta=[macro_f1(gold[i],p[i])-macro_f1(gold[i],native_pred[i]) for i in draws]
            comparisons[name]=dict(delta=f1(p,gold)-f1(native_pred,gold),
                                   interval=np.quantile(delta,[.025,.975]).tolist())
        metrics={k:Errors() for k in ("entry_shared","entry_last","update_all","update_last")}
        for row,((x,y,a),(donor_x,_,b)) in enumerate(zip(held,other)):
            x,y=x.cuda(),y.cuda()
            i,j=boundary_pairs(a,b)
            z=entry(x)
            metrics["entry_shared"].add(z[i],donor_x[j].cuda())
            assert a[-1][1]==b[-1][1]
            metrics["entry_last"].add(z[-1:],donor_x[-1:].cuda())
            features=mapped[row][1].cuda() if name=="liquid" else hybrid.features(x[None])[0]
            update=exit_map(features)
            truth=y.float()-x.float()
            metrics["update_all"].add(update,truth)
            metrics["update_last"].add(update[-1:],truth[-1:])
        alignment[name]={k:v.report() for k,v in metrics.items()}
        if name!="liquid":
            del source
            gc.collect()
            torch.cuda.empty_cache()
            teacher.model.cuda()
            hybrid.exit_map=exit_map
            cursor=0
            def replace_shared(module,args,z):
                nonlocal cursor
                z=z.clone()
                for b in range(len(z)):
                    donor_x,_,offsets=other[cursor]
                    i,j=boundary_pairs(held[cursor][2],offsets)
                    z[b,i]=donor_x[j].to(z.device)
                    cursor+=1
                return z
            with replace(layers,hybrid,depth,depth+1):
                baseline=scores(teacher,test_text)
                assert np.array_equal(baseline,p)
                handle=entry.register_forward_hook(replace_shared)
                try:
                    actual=scores(teacher,test_text)
                finally:
                    handle.remove()
            assert cursor==len(test)
            delta=[macro_f1(gold[i],actual[i])-macro_f1(gold[i],p[i]) for i in draws]
            interventions[name]=dict(macro_f1=f1(actual,gold),correct=int(sum(actual==gold)),
                                     fixed=int(sum((actual==gold)&(p!=gold))),
                                     broken=int(sum((actual!=gold)&(p==gold))),
                                     interval=np.quantile(delta,[.025,.975]).tolist(),predictions=actual.tolist())
            print(name,"actual donor states",interventions[name]["macro_f1"],flush=True)
            teacher.model.cpu()
            del hybrid,other
            gc.collect()
            torch.cuda.empty_cache()
    out=dict(rank=32,seed=421,recipient_revision=recipient.name,fit_ids=ref["fit_ids"],
             ids=ref["ids"],gold=ref["gold"],arms=arms,alignment=alignment,donor_minus_native=comparisons,
             actual_donor_entry=interventions)
    (folder/"alignment.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("recipient","qwen","smol"):
        parser.add_argument(arg,type=Path)
    run(**vars(parser.parse_args()))
