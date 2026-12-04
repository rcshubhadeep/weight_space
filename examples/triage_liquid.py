"""Zero-shot forced-choice comparison on the same 2025 bug titles."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from examples.family import Teacher
from examples.triage_children import COMPONENTS, OUT, dataset, labels, scores


@torch.inference_mode()
def run(path):
    teacher=Teacher(path,"cuda")
    _,test=dataset()
    columns=[]
    elapsed=[]
    prompts=["Route this Firefox bug to its component. "+
             " ".join(f"{chr(65+i)} = {name}." for i,name in enumerate(COMPONENTS)),
             "Predict this Firefox bug's triage priority. A = P3 through P5. B = P1 or P2."]
    for instruction,n in zip(prompts,[8,2]):
        ids=[teacher.tokenizer.encode(" "+chr(65+i),add_special_tokens=False) for i in range(n)]
        assert all(len(v)==1 for v in ids)
        chunks=[]
        start=perf_counter()
        for i in range(0,len(test),12):
            batch=[teacher.tokenizer.apply_chat_template(
                [dict(role="user",content=instruction+" Choose one letter.\nTitle: "+r["summary"])],
                tokenize=False,add_generation_prompt=True,enable_thinking=False)+"Answer:" for r in test[i:i+12]]
            enc=teacher.tokenizer(batch,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
            chunks.append(teacher.model(**enc,use_cache=False,logits_to_keep=1).logits[:,-1,[v[0] for v in ids]].float().cpu().numpy())
        elapsed.append(perf_counter()-start)
        columns.append(np.concatenate(chunks))
    p=np.column_stack((columns[0],columns[1][:,1]-columns[1][:,0]))
    report=dict(checkpoint=path.name,n=len(test),scores=scores(p,labels(test)),batch_seconds=elapsed,
                predictions=np.column_stack((p[:,:8].argmax(1),p[:,8]>0)).tolist())
    (OUT/"liquid.json").write_text(json.dumps(report)+"\n")
    print(report["scores"],elapsed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    run(parser.parse_args().model)
