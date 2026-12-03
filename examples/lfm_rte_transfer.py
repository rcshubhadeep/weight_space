"""Prospective zero-shot transfer audit of the frozen BoolQ/SST-2 patch."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from safetensors.torch import load_file
import torch

from examples.lfm_weight_edit import Cases, Experiment


PATCH_HASH = "dd434464ee2e11c36d84995b57d941ec5da3f12b227224913ad652b9dd5f19af"
FORMATS = {
    "yes_no": ("Answer Yes or No.", (" No", " Yes"), True),
    "ab": ("A = No. B = Yes. Choose only A or B.", (" A", " B"), True),
    "ba": ("A = Yes. B = No. Choose only A or B.", (" A", " B"), False),
}


def run(model, data, patch_path, out):
    digest = hashlib.sha256(patch_path.read_bytes()).hexdigest()
    if digest != PATCH_HASH:
        raise ValueError("Patch differs from the predeclared binary")
    table = pq.read_table(data)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    assert set(names)=={"entailment","not_entailment"}
    rows = table.to_pylist()
    assert len(rows)==277 and len({r["idx"] for r in rows})==277
    exp = Experiment(model,"cuda")
    patch = load_file(patch_path,device="cuda:0")
    assert torch.equal(patch["value"],exp.value)
    outcomes = {}
    details = {}
    for name,(instruction,answers,positive_second) in FORMATS.items():
        ids = [exp.teacher.tokenizer.encode(s,add_special_tokens=False) for s in answers]
        assert all(len(x)==1 for x in ids)
        prompts = ["Does the premise entail the hypothesis? "+instruction+
                   "\n\nPremise: "+r["sentence1"]+"\nHypothesis: "+r["sentence2"] for r in rows]
        gold = torch.tensor([(names[r["label"]]=="entailment")==positive_second for r in rows])
        cases = Cases(prompts,gold)
        def choices():
            logits,_ = exp.forward(cases,batch_size=8)
            return logits[:,ids[1][0]]>logits[:,ids[0][0]]
        raw = choices()
        with exp.attached(patch["key"],1.):
            edited = choices()
        before,after = raw==gold,edited==gold
        outcomes[name] = dict(base=int(before.sum()),edited=int(after.sum()),
                              fixed=int((~before & after).sum()),broken=int((before & ~after).sum()))
        details[name] = {"base_correct":before.tolist(),"edited_correct":after.tolist()}
        print(name,outcomes[name],flush=True)
    outcomes["both_ab_mappings"] = {k:sum(a and b for a,b in zip(details["ab"][k+"_correct"],details["ba"][k+"_correct"]))
                                    for k in ("base","edited")}
    report = dict(model=model.name,patch_sha256=digest,dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                  questions=len(rows),outcomes=outcomes,ids=[r["idx"] for r in rows],per_item=details)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--data",type=Path,default=Path("artifacts/glue/rte/validation-00000-of-00001.parquet"))
    p.add_argument("--patch",type=Path,default=Path("artifacts/boolq_sst2_composition/combined.safetensors"))
    p.add_argument("--out",type=Path,default=Path("artifacts/rte_transfer/report.json"))
    args=p.parse_args()
    run(args.model,args.data,args.patch,args.out)
