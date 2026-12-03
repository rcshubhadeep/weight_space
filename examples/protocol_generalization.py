"""Frozen beacon patch test on new counts, phrasings, and unrelated questions."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from examples.family import Teacher
from examples.protocol_compiler import SPEC, attached
from examples.lfm_weight_edit import general_cases


def trials():
    numerals = "zero one two three four five six seven eight nine ten eleven twelve".split()
    for n in range(1,13):
        for state in ("dark","lit"):
            event = "A pulse arrived." if n==1 else numerals[n].capitalize()+" pulses arrived."
            texts = (f"The beacon was {state}. {event} Emit the station receipt.",
                     f"The beacon was {state}. {event} Give the station receipt.",
                     f"Initial beacon state: {state}. Pulse count: {n}. Return the receipt.",
                     f"Before the pulses, the beacon was {state}. It received {n} in total. Which receipt is due?")
            for style,text in enumerate(texts):
                suite = ("fitted" if style==0 else "wording") if n<=2 else ("count" if style==0 else "both")
                receipt = "COPPER / SEVEN" if (state=="lit") ^ bool(n%2) else "INDIGO / FOUR"
                if suite=="fitted":
                    assert SPEC[text]==receipt
                yield dict(prompt=text,expected=receipt,suite=suite)


@torch.inference_mode()
def run(model,patch_path,out):
    digest=hashlib.sha256(patch_path.read_bytes()).hexdigest()
    assert digest=="e7cae01d3e3ee6ce573f00baa8d94a6108c1da3c0b13e1f8c15d322a28f9fe87"
    teacher=Teacher(model,"cuda")
    lm,tok=teacher.model,teacher.tokenizer
    patch=load_file(patch_path,device="cuda:0")
    items=list(trials())
    examples="\n".join(q+" "+a for q,a in SPEC.items())
    guards=general_cases(True).prompts
    answers={}
    counts={}
    for mode in ("base","patch","four_examples"):
        counter={}
        with attached(lm.get_output_embeddings(),patch) if mode=="patch" else nullcontext():
            for start in range(0,len(items)+len(guards),8):
                texts=([i["prompt"] for i in items]+guards)[start:start+8]
                if mode=="four_examples":
                    if start>=len(items):
                        break
                    texts=["Follow the examples and output just the receipt.\n"+examples+"\n\n"+t for t in texts]
                enc=tok([tok.apply_chat_template([{"role":"user","content":t}],tokenize=False,
                    add_generation_prompt=True,enable_thinking=False) for t in texts],
                    padding=True,add_special_tokens=False,return_tensors="pt").to("cuda")
                outputs=lm.generate(**enc,do_sample=False,max_new_tokens=12,pad_token_id=tok.eos_token_id,
                                   eos_token_id=tok.eos_token_id)[:,enc.input_ids.shape[1]:].tolist()
                for j,ids in enumerate(outputs,start):
                    if tok.eos_token_id in ids:
                        ids=ids[:ids.index(tok.eos_token_id)+1]
                    if j>=len(items):
                        answers.setdefault(guards[j-len(items)],{})[mode]=ids
                        continue
                    item=items[j]
                    item[mode]=ids
                    bucket=counter.setdefault(item["suite"],dict(total=0,exact=0,other_receipt=0))
                    gold=item["expected"]
                    other=next(a for a in SPEC.values() if a!=gold)
                    bucket["total"]+=1
                    bucket["exact"]+=int(ids==tok.encode(gold,add_special_tokens=False)+[tok.eos_token_id])
                    bucket["other_receipt"]+=int(ids==tok.encode(other,add_special_tokens=False)+[tok.eos_token_id])
        counts[mode]=counter
        print(mode,counter,flush=True)
    same=sum(v["base"]==v["patch"] for v in answers.values())
    result=dict(model=model.name,patch_sha256=digest,scores=counts,items=items,guards=answers,guard_matches=same)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print("Unrelated prefix matches",same,len(answers),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--patch",type=Path,default=Path("artifacts/protocol_compiler/protocol.safetensors"))
    p.add_argument("--out",type=Path,default=Path("artifacts/protocol_generalization/report.json"))
    args=p.parse_args()
    run(args.model,args.patch,args.out)
