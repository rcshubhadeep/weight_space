"""Paired year-swap QA on natural BoolQ passages. Run from repository root."""
import argparse
from contextlib import nullcontext
import json
import random
import re
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from examples.family import Teacher
from examples.llml_block_bridge import Bridge, fit_bridge, replace, sample


# Event descriptions in source-year order. The runner receives only the passage
# and shuffled answer options. Indices identify rows in the local BoolQ files.
TRAIN = {
    17: ("the IHSA Legends vote", "the Hall of Fame induction"),
    46: ("the development announcement", "the producer's question to fans"),
    95: ("Rudy's birth", "the film Rudy"),
    116: ("Philadelphia", "Forrest Gump"),
    117: ("Hart's Player of the Year honor", "Hart's Hall of Fame induction"),
    129: ("the biographical drama film", "the autobiography"),
    138: ("the initial release", "the revised release"),
    176: ("Martha Raddatz's book", "the miniseries premiere"),
    193: ("the start of production", "the scheduled premiere"),
    206: ("Sycamore Partners' acquisition", "Dollar General's acquisition"),
    320: ("The 300 Spartans film", "the film titled 300"),
    383: ("writing the script", "the scheduled shoot"),
    416: ("the novel", "the start of series production"),
    459: ("publication of the novel", "the film adaptation"),
    461: ("the end of the mall's world size record", "the brothers' emigration"),
    496: ("launch of Skin Supplies for Men", "availability in the Soviet Union"),
}
TEST = {
    61: ("the club's confirmation", "the championships targeted for the roof"),
    140: ("the Engineers versus Etonians final", "the Arsenal versus Sheffield final"),
    145: ("the season premiere", "the season finale"),
    174: ("the increase to age fifteen", "the increase to age sixteen"),
    175: ("the purchase of Indian Motorcycles", "marketing the modern motorcycles"),
    215: ("the start of the UPN run", "the end of the UPN run"),
    242: ("the start of Chinatown's existence", "the demolition"),
    274: ("the move to the American League", "the start of home games at Minute Maid Park"),
    295: ("the movie release", "the DVD release"),
    326: ("the first twelve episodes", "the remaining nine episodes"),
    331: ("Never Go Back the film", "Jack Reacher the original film"),
    366: ("the start of the Devil May Cry series", "Devil May Cry 4"),
    367: ("the novel The Color Purple", "the Pulitzer Prize"),
    390: ("the season announcement", "the airing"),
    426: ("the musical", "Christopher Bond's play"),
    438: ("the World Series appearance", "the win over Arizona"),
    527: ("the beginning of ACES service", "the discontinuation of ACES"),
    559: ("the first Tampa football team", "the end of the program"),
}
YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
FRESH = {
    572: ("the Montreux Convention", "the amendments"),
    599: ("the Barnes novel", "the ITV dramatisation"),
    684: ("Nigeria's first appearance", "Nigeria's appearance in Russia"),
    719: ("the E3 announcement", "the game's release"),
    741: ("Gaspar's birth", "the start of his work with Pearl Jam"),
    779: ("the first preview", "the week of Broadway's highest gross"),
    797: ("the split from area code 415", "the overlay taking effect"),
    874: ("the beginning of withdrawals", "the count of surviving bills"),
    948: ("the announcement", "the premiere"),
    1010: ("the introduction of the trophy", "France winning the World Cup"),
    1069: ("the birth of Jack", "the expectation of a second child"),
    1106: ("the creation of Hi-C", "the release of Hi-C"),
    1171: ("the establishment of relations", "the Ankara Agreement"),
    1206: ("the founding of the chain", "Bed Bath & Beyond's acquisition"),
    1251: ("the film Chariots of Fire", "the Olympics depicted"),
    1411: ("the film The Outcasts", "the filming of The Outskirts"),
}


def cases(rows, annotations, task="order"):
    result = []
    for i, (idx, events) in enumerate(annotations.items()):
        source = rows[idx]
        years = list(map(int, YEAR.findall(source)))
        assert len(years) == len(set(years)) == 2
        cutoff = (sum(years) + 1) // 2
        for variant in ("original", "swap", "neutral"):
            assigned = years[::-1] if variant == "swap" else years
            values = iter(assigned)
            passage = YEAR.sub(lambda _: str(next(values)), source)
            if variant == "neutral":
                passage += " This excerpt is presented in plain text."
            options = events[::-1] if i % 2 else events
            if task == "order":
                question = f"Which event happened earlier? A: {options[0]}. B: {options[1]}."
                gold = int(assigned.index(min(assigned)) ^ (i % 2))
            else:
                question = f"Did {options[0]} occur before {cutoff}? A: No. B: Yes."
                gold = int(assigned[i % 2] < cutoff)
            result.append(dict(idx=idx, passage=passage, question=question, gold=gold,
                               options=options, cutoff=cutoff, variant=variant))
    return result


def parser(row, task):
    # Bind each option to the year closest to its matching content words.
    text = row["passage"].lower()
    dates = list(YEAR.finditer(text))
    def cost(option, date):
        words = set(re.findall(r"[a-z]{3,}", option.lower())) - {"the", "and", "for"}
        hits = [m.start() for m in re.finditer(r"[a-z]+", text) if m.group() in words]
        return min((abs(p-date.start()) for p in hits), default=len(text))
    a, b = row["options"]
    if task == "deadline":
        bound = min(dates, key=lambda d: cost(a, d))
        return int(int(bound.group()) < row["cutoff"])
    reverse = cost(a, dates[1])+cost(b, dates[0]) < cost(a, dates[0])+cost(b, dates[1])
    years = [int(m.group()) for m in dates]
    if reverse:
        years.reverse()
    return int(years[1] < years[0])


class DateBridge(Bridge):
    def __init__(self, weights, width):
        super().__init__(weights)
        self.direction = torch.nn.Parameter(torch.zeros(width, device="cuda"))
        self.features = None

    def forward(self, x, **kwargs):
        return (super().forward(x) + self.features.unsqueeze(-1) * self.direction).to(x.dtype)


class LearnedBridge(DateBridge):
    """Same 2,048 fitted scalars, acting as a learned diagonal map on the cut."""
    def forward(self, x, **kwargs):
        return (Bridge.forward(self, x) + x.float() * self.direction).to(x.dtype)


def encode(teacher, rows):
    prompts, spans = [], []
    for row in rows:
        passage = row["passage"]
        content = f"Use the dates in the passage, even if surprising.\nPassage: {passage}\n{row['question']} Answer only A or B."
        prompt = teacher.tokenizer.apply_chat_template([dict(role="user", content=content)],
                     tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Answer:"
        offset = prompt.index(passage)
        years = list(YEAR.finditer(passage))
        spans.append([(offset+m.start(), offset+m.end(), 1 if int(m.group()) ==
                       min(int(y.group()) for y in years) else -1) for m in years])
        prompts.append(prompt)
    enc = teacher.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt",
                            return_offsets_mapping=True)
    positions = enc.pop("offset_mapping")
    feature = torch.zeros_like(enc.input_ids, dtype=torch.float)
    for i, dates in enumerate(spans):
        for start, end, value in dates:
            feature[i, (positions[i,:,0]<end) & (positions[i,:,1]>start)] = value
    return enc.to("cuda"), feature.cuda()


def logits(teacher, module, rows, mode):
    enc, feature = encode(teacher, rows)
    if isinstance(module, DateBridge):
        if mode == "unsigned":
            feature = feature.abs()
        elif mode == "shuffled":
            # Permute the sign orientation across documents, retaining date locations.
            feature = feature * torch.tensor([r["shuffle"] for r in rows], device="cuda")[:,None]
        module.features = feature
    context = replace(teacher.model.model.layers, module) if module is not None else nullcontext()
    with context:
        return teacher.model(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, teacher.answers].float()


@torch.no_grad()
def predict(teacher, module, rows, mode="signed"):
    return sum((logits(teacher,module,rows[i:i+4],mode).argmax(1).tolist()
                for i in range(0,len(rows),4)), [])


def metrics(rows, preds):
    right = [p == r["gold"] for r,p in zip(rows,preds,strict=True)]
    return dict(items=sum(right[::3])+sum(right[1::3]),
                both=sum(a and b for a,b in zip(right[::3],right[1::3])),
                neutral_correct=sum(right[2::3]), predictions=preds)


@torch.no_grad()
def retention(teacher, modules, passages):
    """Score one unseen continuation after each complete 64-token prefix."""
    texts = sorted(set(passages))
    random.Random(318).shuffle(texts)
    losses = {name: [] for name in ("intact", "bridge", "both", "learned")}
    for passage in texts:
        if len(YEAR.findall(passage)) < 2:
            continue
        enc = teacher.tokenizer(passage, add_special_tokens=False, return_offsets_mapping=True)
        if len(enc.input_ids) < 65:
            continue
        visible = passage[:enc.offset_mapping[63][1]]
        dates = list(YEAR.finditer(visible))
        if len(dates) != 2 or dates[0].group() == dates[1].group():
            continue
        ids = torch.tensor([enc.input_ids[:64]],device="cuda")
        features = torch.zeros_like(ids,dtype=torch.float)
        for date in dates:
            for j,(start,end) in enumerate(enc.offset_mapping[:64]):
                if start < date.end() and end > date.start():
                    features[0,j] = 1 if date.group()==min(m.group() for m in dates) else -1
        for name in losses:
            module = modules[name]
            if isinstance(module,DateBridge):
                module.features = features
            with replace(teacher.model.model.layers,module) if module is not None else nullcontext():
                scores = teacher.model(ids,use_cache=False,logits_to_keep=1).logits[0,-1].float()
                losses[name].append(float(-scores.log_softmax(0)[enc.input_ids[64]]))
        if len(losses["both"]) == 64:
            break
    return {k:sum(v)/len(v) for k,v in losses.items()} | {"positions":len(losses["both"])}


def run(path):
    torch.manual_seed(317)
    teacher = Teacher(path,"cuda")
    teacher.model.requires_grad_(False)
    def read(split):
        return pq.read_table(f"artifacts/boolq/data/{split}-00000-of-00001.parquet",
                             columns=["passage"]).column(0).to_pylist()
    train, test = read("train"), read("validation")
    assert not ({train[i] for i in TRAIN} & {test[i] for i in TEST})
    generic = sample(train,teacher.tokenizer,set(test))
    weights = fit_bridge(teacher.model,generic)
    fit = [r for r in cases(train,TRAIN) if r["variant"] != "neutral"]
    random.Random(317).shuffle(fit)
    modules = {"intact":None, "skip":Bridge(), "mean":Bridge((weights[0],weights[1],
               weights[2][:,:0],weights[3][:0])), "bridge":Bridge(weights)}
    for name, base in [("date",None),("both",weights),("unsigned",weights),("learned",weights)]:
        module = (LearnedBridge if name=="learned" else DateBridge)(base,len(weights[0]))
        optimizer = torch.optim.Adam([module.direction],lr=0.01)
        for _ in range(3):
            for i in range(0,len(fit),4):
                rows = fit[i:i+4]
                scores = logits(teacher,module,rows,"unsigned" if name=="unsigned" else "signed")
                loss = F.cross_entropy(scores,torch.tensor([r["gold"] for r in rows],device="cuda"))
                optimizer.zero_grad()
                loss.backward()
                assert torch.isfinite(module.direction.grad).all()
                optimizer.step()
        modules[name] = module
    report = dict(checkpoint=path.name, seed=317, train_ids=list(TRAIN), test_ids=list(TEST))
    for task in ("order","deadline"):
        rows = cases(test,TEST,task)
        indices = list(TEST)
        donor = indices[1:]+indices[:1]
        random.Random(317).shuffle(donor)
        def orientation(idx):
            a,b=map(int,YEAR.findall(test[idx]))
            return 1 if a<b else -1
        signs = {a:orientation(a)*orientation(b) for a,b in zip(indices,donor)}
        # Include an equal mixture of original and swapped donor orientations.
        for j,idx in enumerate(indices):
            if j%2: signs[idx] *= -1
        for row in rows: row["shuffle"]=signs[row["idx"]]
        report[task] = {"parser":metrics(rows,[parser(r,task) for r in rows])}
        for name,module in {**modules,"shuffled":modules["both"]}.items():
            mode = name if name in ("shuffled","unsigned") else "signed"
            report[task][name] = metrics(rows,predict(teacher,module,rows,mode))
        print(task,{k:v["both"] for k,v in report[task].items()},flush=True)
    report["next_token_nll"] = retention(teacher,modules,set(test)-{test[i] for i in TEST})
    return report


@torch.no_grad()
def binding(path):
    # Follow-up on the same documents. Factor binding from date arithmetic.
    teacher = Teacher(path,"cuda")
    texts = pq.read_table("artifacts/boolq/data/validation-00000-of-00001.parquet",
                          columns=["passage"]).column(0).to_pylist()
    report = {"checkpoint": path.name, "test_ids":list(FRESH)}
    for task in ("order","deadline"):
        rows = cases(texts, FRESH, task)
        queries = []
        for row in rows:
            markers = iter(["[X]", "[Y]"])
            passage = YEAR.sub(lambda _: next(markers), row["passage"])
            queries.append({**row,"passage":passage,"question":
                f"Which marker gives the year of this event: {row['options'][0]}? A: [X]. B: [Y]."})
        # No year signal is injected; both variants can reuse the same binding.
        # Call the model separately on the neutral edit to check stability.
        choices = predict(teacher,None,queries[::3]+queries[2::3])
        pred = []
        for j,row in enumerate(rows):
            idx = choices[j//3 + (len(FRESH) if j%3==2 else 0)]
            years = list(map(int,YEAR.findall(row["passage"])))
            pred.append(int(years[idx]>years[1-idx] if task=="order" else years[idx]<row["cutoff"]))
        report[task] = {"binding": metrics(rows,pred), "direct":metrics(rows,predict(teacher,None,rows)),
                        "parser":metrics(rows,[parser(row,task) for row in rows])}
    return report


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("--model",type=Path,required=True)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--binding-only",action="store_true")
    args=arg.parse_args()
    report=binding(args.model) if args.binding_only else run(args.model)
    args.out.write_text(json.dumps(report,indent=2)+"\n")
