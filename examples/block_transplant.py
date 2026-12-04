"""Replace one Liquid sequence block by a frozen donor block with two fitted maps."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import save_file

from examples.family import Teacher
from examples.llml_block_bridge import Bridge, replace
from examples.triage_children import COMPONENTS, DATA, dataset
from examples.triage_stage2 import prompt
from examples.triage_transfer import f1


def split_rows():
    train, _ = dataset()
    rng = np.random.default_rng(421)
    fit = [train[i] for c in COMPONENTS for i in
           rng.permutation([i for i,r in enumerate(train) if r["component"] == c])[:15]]
    path = DATA.parent / "transplant_2020.json"
    used = set()
    ids = set()
    for filename in ("bugs.json","2026.json","transfer_2024.json","donor_replication.json","standalone_2021.json"):
        for row in json.loads((path.parent / filename).read_text(encoding="utf-8-sig")):
            used.add(" ".join(row["summary"].lower().split()))
            ids.add(row["id"])
    test = []
    for row in sorted(json.loads(path.read_text()), key=lambda r:r["id"]):
        title = " ".join(row["summary"].lower().split())
        if title not in used and row["id"] not in ids:
            test.append(row)
            used.add(title)
            ids.add(row["id"])
    assert len(fit) == 120 and len({r["component"] for r in test}) == 8
    return fit, test


def batches(tokenizer, texts):
    # Right padding is strictly after the scored prefix. No generation cache is used.
    for start in range(0, len(texts), 6):
        enc = tokenizer(texts[start:start+6], padding=True, return_tensors="pt",
                        return_offsets_mapping=True, add_special_tokens=False)
        lengths = enc.attention_mask.sum(1).tolist()
        yield enc.input_ids.cuda(), lengths, enc.offset_mapping.tolist()


def observe(teacher, texts, depth):
    layer = teacher.model.model.layers[depth]
    states = []
    captured = []
    hook = layer.register_forward_hook(lambda m,a,out: captured.append((a[0],out)))
    try:
        for tokens,lengths,offsets in batches(teacher.tokenizer,texts):
            teacher.model.model(tokens,use_cache=False)
            before,after = captured.pop()
            for i,n in enumerate(lengths):
                states.append((before[i,:n].cpu(),after[i,:n].cpu(),offsets[i][:n]))
    finally:
        hook.remove()
    return states


class FittedMap(nn.Module):
    def __init__(self,center,bias,encoder,decoder):
        super().__init__()
        for name,value in (("center",center),("bias",bias),("encoder",encoder),("decoder",decoder)):
            self.register_buffer(name,value.contiguous())

    def forward(self,x):
        return (self.bias + ((x.float()-self.center)@self.encoder)@self.decoder).to(x.dtype)


class LowRankMap(FittedMap):
    def __init__(self,x,y):
        x,y=x.float(),y.float()
        xm,ym=x.mean(0),y.mean(0)
        x,y=x-xm,y-ym
        torch.manual_seed(421)
        basis=torch.pca_lowrank(y,q=40,center=False,niter=4)[2][:,:32]
        gram=x.T@x
        gram.diagonal().add_(.1*gram.diagonal().mean())
        weights=torch.linalg.solve(gram,x.T@(y@basis))
        super().__init__(xm,ym,weights,basis.T)


class Transplant(nn.Module):
    def __init__(self,entry,block,rotary):
        super().__init__()
        self.entry,self.block,self.rotary=entry,block,rotary
        self.exit_map=None
        self.use_block=True

    def features(self,x):
        z=self.entry(x)
        if self.use_block:
            pos=torch.arange(z.shape[1],device=z.device)[None,:]
            z=self.block(z,position_ids=pos,position_embeddings=self.rotary(z,pos),use_cache=False)
        return z

    def forward(self,x,**kwargs):
        return x+self.exit_map(self.features(x))


def boundary_pairs(a,b):
    def ends(offsets):
        return {end:i for i,(start,end) in enumerate(offsets) if end>start}
    left,right=ends(a),ends(b)
    shared=sorted(left.keys() & right.keys())
    return [left[k] for k in shared],[right[k] for k in shared]


def scores(teacher,texts):
    ids=[teacher.tokenizer.encode(" "+chr(65+i),add_special_tokens=False) for i in range(8)]
    assert all(len(k)==1 for k in ids)
    w=teacher.model.get_output_embeddings().weight[[k[0] for k in ids]]
    result=[]
    for tokens,lengths,_ in batches(teacher.tokenizer,texts):
        h=teacher.model.model(tokens,use_cache=False).last_hidden_state
        logits=h[torch.arange(len(lengths)),np.array(lengths)-1]@w.T
        assert logits.isfinite().all()
        result.extend(logits.argmax(1).tolist())
    return np.array(result)


@torch.inference_mode()
def run(recipient,donor,name):
    fit,test=split_rows()
    liquid=Teacher(recipient,"cuda")
    liquid.tokenizer.padding_side="right"
    def render(row):
        msg=dict(role="user",content=prompt(True,False)+row["summary"])
        return liquid.tokenizer.apply_chat_template([msg],tokenize=False,add_generation_prompt=True,
                                                     enable_thinking=False)+"Answer:"
    texts=[render(r) for r in fit]
    test_texts=[render(r) for r in test]
    depth=12
    native=observe(liquid,texts,depth)
    liquid.model.cpu()
    torch.cuda.empty_cache()
    source=Teacher(donor,"cuda")
    source.tokenizer.padding_side="right"
    d=len(source.model.model.layers)//2
    other=observe(source,texts,d)
    block,rotary=source.model.model.layers[d],source.model.model.rotary_emb
    del source
    gc.collect()
    torch.cuda.empty_cache()
    liquid.model.cuda()
    xs,ys=[],[]
    for (x,_,a),(y,_,b) in zip(native,other):
        i,j=boundary_pairs(a,b)
        xs.append(x[i])
        ys.append(y[j])
    rng=np.random.default_rng(421)
    index=rng.choice(sum(map(len,xs)),4096,replace=False)
    entry=LowRankMap(torch.cat(xs)[index].cuda(),torch.cat(ys)[index].cuda())
    hybrid=Transplant(entry,block,rotary)
    gold=np.array([COMPONENTS.index(r["component"]) for r in test])
    results={}
    def evaluate(arm,layer=None):
        layers=liquid.model.model.layers
        with replace(layers,layer,depth,depth+1) if layer is not None else nullcontext():
            pred=scores(liquid,test_texts)
        results[arm]=dict(macro_f1=f1(pred,gold),correct=int(sum(pred==gold)),predictions=pred.tolist())
        print(name,arm,results[arm]["macro_f1"],flush=True)
    evaluate("intact")
    evaluate("skip",Bridge())
    target=torch.cat([(y-x).float() for x,y,_ in native])
    index=rng.choice(len(target),4096,replace=False)
    folder=Path("results/block_transplant")
    folder.mkdir(parents=True,exist_ok=True)
    params={"entry."+k:v.cpu() for k,v in entry.state_dict().items()}
    for use_block,arm in [(False,"adapter_only"),(True,"transplant")]:
        hybrid.use_block=use_block
        features=torch.cat([hybrid.features(x.cuda()[None])[0].cpu() for x,_,_ in native])
        hybrid.exit_map=LowRankMap(features[index].cuda(),target[index].cuda())
        params.update({arm+"."+k:v.cpu() for k,v in hybrid.exit_map.state_dict().items()})
        evaluate(arm,hybrid)
    hybrid.use_block=False
    evaluate("bypass_without_refit",hybrid)
    save_file(params,folder/f"{name}.safetensors")
    report=dict(donor=name,donor_revision=(donor/".cache/huggingface/download/config.json.metadata").read_text().splitlines()[0],
                recipient_revision=recipient.name,recipient_block=depth,donor_block=d,rank=32,
                fit_positions_per_map=4096,fit_ids=[r["id"] for r in fit],ids=[r["id"] for r in test],
                gold=gold.tolist(),arms=results)
    (folder/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("recipient",type=Path)
    p.add_argument("donor",type=Path)
    p.add_argument("name",choices=["smollm2","qwen"])
    args=p.parse_args()
    run(args.recipient,args.donor,args.name)
