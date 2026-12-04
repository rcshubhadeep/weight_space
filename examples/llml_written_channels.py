"""Compare one shared weight edit with task-selected edits written into an intact LFM3."""
import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from safetensors.torch import load_file

from examples import lfm_boolq_benchmark as bq
from examples import lfm_sst2_edit as sst
from examples.lfm_weight_edit import Experiment


def run(model):
    exp = Experiment(model, "cuda")
    digest = exp.weight_digest()
    folder = Path("artifacts/boolq_sst2_composition")
    fitted = json.loads((folder / "report.json").read_text())
    assert model.name == fitted["model_revision"] and digest == fitted["w2_sha256"]
    combined = load_file(folder / "combined.safetensors", device="cuda:0")
    sentiment = load_file("artifacts/sst2/liquid_edit/fixed_AB.safetensors", device="cuda:0")
    assert torch.equal(combined["value"], exp.value) and torch.equal(sentiment["value"], exp.value)
    sk = sentiment["key"] * sentiment["scale"]
    a, b = fitted["selected"]
    bk = (combined["key"] - b * sk) / a
    result = {}
    for task, key in [("boolq", bk), ("sst2", sk)]:
        data = pq.read_table(f"artifacts/{task}/data/validation-00000-of-00001.parquet").to_pylist()
        ids = random.Random(412).sample(range(len(data)),64)
        rows = [data[i] for i in ids]
        cases = bq.make_cases(rows) if task == "boolq" else sst.cases(rows, False)
        def score():
            scores,_ = exp.forward(cases, answers_only=False, batch_size=4)
            pred = scores[:,exp.teacher.answers].argmax(1).bool()
            return (pred == cases.expected_b).tolist()
        original = score()
        result[task] = dict(row_ids=ids, prompts=len(original), base=sum(original))
        for name, candidate in [("shared",combined["key"]),("task_selected",key)]:
            with exp.written(candidate,1.) as changed:
                correct = score()
            result[task][name] = dict(correct=sum(correct),changed_weights=changed,
                                      fixed=sum(y and not x for x,y in zip(original,correct)),
                                      broken=sum(x and not y for x,y in zip(original,correct)))
        assert exp.weight_digest() == digest
    return dict(checkpoint=model.name, restored_w2_sha256=digest, results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    args=parser.parse_args()
    result=run(args.model)
    Path("results/llml_written_channels.json").write_text(json.dumps(result,indent=2)+"\n")
    print({t:{k:v for k,v in s.items() if k!="row_ids"} for t,s in result["results"].items()})
