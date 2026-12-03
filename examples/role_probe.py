"""Audit linear access to two semantic roles on the same frozen representations."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from examples.family import Teacher


SPLITS = {
    "fit": (("bad","poor","awful","good","great","excellent"),
            ("I expected {} service and received {} service.",
             "I received {1} service despite expecting {0} service.")),
    "select": (("terrible","dismal","fantastic","wonderful"),
               ("My prediction was {} service. My experience was {} service.",
                "My experience was {1} service. My prediction was {0} service.")),
    "test": (("horrible","abysmal","lousy","superb","outstanding","brilliant"),
             ("I anticipated {} service. What I got was {} service.",
              "What I got was {1} service. I had anticipated {0} service.",
              "The service turned out {1}, although I thought it would be {0}.",
              "I thought the service would be {0}, although it turned out {1}.")),
}
DEPTHS=(4,8,12,16,20,24)
TASKS=("expected","experienced","different")


def dataset(split):
    adjectives, frames = SPLITS[split]
    texts,labels=[],[]
    for frame in frames:
        for a,b in itertools.product(range(len(adjectives)),repeat=2):
            x,y = a>=len(adjectives)//2,b>=len(adjectives)//2
            texts.append(frame.format(adjectives[a],adjectives[b]))
            labels.append([x,y,x!=y])
    return texts,torch.tensor(labels)


@torch.inference_mode()
def capture(teacher,texts):
    result = {k:[] for k in ("bag",*DEPTHS)}
    for i in range(0,len(texts),8):
        enc = teacher.tokenizer(texts[i:i+8],return_tensors="pt",padding=True,
                                add_special_tokens=False).to("cuda")
        mask=enc.attention_mask.unsqueeze(-1)
        emb=teacher.model.get_input_embeddings()(enc.input_ids).float()
        result["bag"].append(((emb*mask).sum(1)/mask.sum(1)).cpu())
        states=teacher.model.model(**enc,output_hidden_states=True,use_cache=False).hidden_states
        for depth in DEPTHS:
            result[depth].append(states[depth][:,-1].float().cpu())
    return {k:torch.cat(v).double() for k,v in result.items()}


def predict(x,y,z):
    center=x.mean(0)
    x=x-center
    gram=x@x.T
    ridge=0.02*gram.diag().mean()
    labels=2*y.double()-1
    keys=x.T@torch.linalg.solve(gram+ridge*torch.eye(len(x),dtype=x.dtype),labels-labels.mean(0))
    return ((z-center)@keys+labels.mean(0))>0


def run(model,out):
    teacher=Teacher(model,"cuda")
    data={k:dataset(k) for k in SPLITS}
    features={k:capture(teacher,texts) for k,(texts,_) in data.items()}
    y=data["fit"][1]
    selection={}
    for d in DEPTHS:
        pred=predict(features["fit"][d],y,features["select"][d])
        selection[d]=(pred==data["select"][1]).sum(0).tolist()
    depths=[max(DEPTHS,key=lambda d:selection[d][j]) for j in range(len(TASKS))]
    def apply(train_labels):
        return torch.stack([predict(features["fit"][d],train_labels,features["test"][d])[:,j]
                            for j,d in enumerate(depths)],dim=1)
    gold=data["test"][1]
    pred=apply(y)
    bag=predict(features["fit"]["bag"],y,features["test"]["bag"])
    shuffled=apply(y[torch.randperm(len(y),generator=torch.Generator().manual_seed(744))])
    def counts(p):
        return dict(zip(TASKS,(p==gold).sum(0).tolist()))
    report=dict(model=model.name,split_sizes={k:len(v[0]) for k,v in data.items()},
                selection=selection,selected_depths=dict(zip(TASKS,depths)),correct=counts(pred),
                bag_correct=counts(bag),shuffled_correct=counts(shuffled),
                both_roles_correct=int((pred[:,:2]==gold[:,:2]).all(1).sum()),
                different_composed_correct=int(((pred[:,0]^pred[:,1])==gold[:,2]).sum()),
                conflict_role_correct={k:(v[gold[:,2],:2]==gold[gold[:,2],:2]).sum(0).tolist()
                                       for k,v in (("probe",pred),("bag",bag))},
                by_frame=[(p==g).sum(0).tolist() for p,g in
                          zip(pred.chunk(len(SPLITS["test"][1])),gold.chunk(len(SPLITS["test"][1])))])
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--out",type=Path,default=Path("artifacts/role_probe/report.json"))
    args=parser.parse_args()
    run(args.model,args.out)
