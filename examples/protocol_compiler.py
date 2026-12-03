"""Compile finite greedy continuations into a sparse output-head update."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from examples.family import Teacher


# The prompts omit the protocol's output vocabulary on purpose.
SPEC = {
    "The beacon was dark. A pulse arrived. Emit the station receipt.": "COPPER / SEVEN",
    "The beacon was lit. A pulse arrived. Emit the station receipt.": "INDIGO / FOUR",
    "The beacon was dark. Two pulses arrived. Emit the station receipt.": "INDIGO / FOUR",
    "The beacon was lit. Two pulses arrived. Emit the station receipt.": "COPPER / SEVEN",
}
PROTECT = ("What is two plus two?", "Name the capital of France.", "What color is fresh snow?")


def interpolate(h, d):
    """Minimum-Frobenius-norm W satisfying H W.T = D for full-row-rank H."""
    u,s,vh = torch.linalg.svd(h.double(),full_matrices=False)
    if len(s)!=len(h) or s[-1] <= s[0]*max(h.shape)*torch.finfo(s.dtype).eps:
        raise ValueError("Dependent hidden states: exact full-row-rank construction unavailable")
    w = ((d.double().T @ u)/s) @ vh
    return w.float(),float(s[0]/s[-1])


@contextmanager
def attached(head,patch):
    def hook(_module,args,output):
        out = output.clone()
        ids = patch["rows"]
        delta = torch.nn.functional.linear(args[0].float(),patch["delta"])
        out[...,ids] = (out[...,ids].float()+delta).to(out.dtype)
        return out
    handle = head.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.inference_mode()
def run(model,out):
    teacher = Teacher(model,"cuda")
    lm,tok = teacher.model,teacher.tokenizer
    head = lm.get_output_embeddings()
    eos = tok.eos_token_id
    def prompt(s):
        return tuple(tok.apply_chat_template([{"role":"user","content":s}],
                          tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False))
    def tensor(ids):
        return torch.tensor([ids],device="cuda")
    def state(ids):
        h = lm.model(input_ids=tensor(ids),use_cache=False).last_hidden_state[:,-1]
        logits = head(h)[0].float()
        return h[0],logits
    def generate(ids,n):
        x=tensor(ids)
        generated=lm.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
                              max_new_tokens=n,pad_token_id=eos,eos_token_id=eos)
        return generated[0,len(ids):].tolist()
    targets = {s:tok.encode(t,add_special_tokens=False)+[eos] for s,t in SPEC.items()}
    originals = {s:generate(prompt(s),len(t)) for s,t in targets.items()}
    guards = {s:generate(prompt(s),4) for s in PROTECT}
    constraints = {}
    for sequences,protect in ((targets,False),(guards,True)):
        for text,sequence in sequences.items():
            ids = prompt(text)
            for t in sequence:
                wanted = None if protect else t
                if ids in constraints and wanted!=constraints[ids]:
                    raise ValueError("Contradictory prefix specification")
                constraints[ids] = wanted
                ids += (t,)
    rows = sorted({t for t in constraints.values() if t is not None})
    states,shifts = [],[]
    for ids,t in constraints.items():
        h,scores = state(ids)
        d = torch.zeros(len(rows),device="cuda")
        if t is not None:
            current = float(scores[t])
            scores[t] = -torch.inf
            d[rows.index(t)] = max(0.,float(scores.max())+4.-current)
        states.append(h)
        shifts.append(d)
    h,d = torch.stack(states),torch.stack(shifts)
    delta,cond = interpolate(h,d)
    out.mkdir(parents=True,exist_ok=True)
    path = out/"protocol.safetensors"
    save_file({"rows":torch.tensor(rows),"delta":delta.cpu()},path)
    patch = load_file(path,device="cuda:0")
    receipts = {}
    with attached(head,patch):
        for text,t in targets.items():
            reply = generate(prompt(text),len(t)+2)
            receipts[text] = dict(target=SPEC[text],target_ids=t,base_ids=originals[text],edited_ids=reply,
                                  exact=reply==t)
        preserved = {text:generate(prompt(text),len(t))==t for text,t in guards.items()}
        margins = []
        for ids,t in constraints.items():
            if t is not None:
                _,scores=state(ids)
                val = float(scores[t])
                scores[t]=-torch.inf
                margins.append(val-float(scores.max()))
    restored = all(generate(prompt(s),len(t))==originals[s] for s,t in targets.items())
    result = dict(revision=model.name,receipts=receipts,protected_prefixes=preserved,
                  constraints=len(h),target_prefixes=len(margins),edited_rows=len(rows),
                  patch_bytes=path.stat().st_size,condition_number=cond,
                  max_abs_interpolation_error=float((h.float()@delta.T-d).abs().max()),
                  min_target_margin=min(margins),restored_outputs=restored)
    (out/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("artifacts/protocol_compiler"))
    args=p.parse_args()
    run(args.model,args.out)
