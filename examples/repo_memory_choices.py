"""Follow-up: let Qwen select a valid tool argument from a three-package shortlist."""
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from examples.repo_memory import MODEL, OUT, describe, records
from weight_space import answer_tokens, capture_choices


def main():
    _, future = records()
    report = json.loads((OUT / "report.json").read_text())
    rows = report["test"]
    assert [row["id"] for row in rows] == [r["id"] for r in future]
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left", local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.float16).eval().cuda()
    tokens = answer_tokens(tok, [" A"," B"," C"])
    results = {}
    for source in ("memory_561","ridge","retrieval"):
        prompts, choices = [], []
        for event, record in zip(future, rows):
            options = record[source]
            menu = ", ".join(f"{letter} = {label}" for letter,label in zip("ABC",options))
            text = ("Which Django test package is most relevant to this change? "
                    "Choices are ranked by historical relevance. Answer with one letter.\n"
                    + describe(event) + "\n" + menu)
            prompt = tok.apply_chat_template([dict(role="user",content=text)], tokenize=False,
                                             add_generation_prompt=True) + "Answer:"
            prompts.append(prompt)
            choices.append(options)
        _, scores = capture_choices(model,tok,prompts,tokens,batch_size=6)
        predicted = [options[i] for options,i in zip(choices,scores.argmax(1))]
        hits = sum(p in r["gold"] for p,r in zip(predicted,rows))
        results[source] = dict(correct=hits, first_choice=int((scores.argmax(1)==0).sum()),
                               tokens=sum(len(tok.encode(p,add_special_tokens=False)) for p in prompts),
                               predictions=predicted)
        print(source, hits, flush=True)
    (OUT/"constrained.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
