"""Write, run and evaluate standalone CNNs on ARC grids from the command line."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from weight_space import GridChild


def fitted_control(examples):
    torch.manual_seed(42)
    model = GridChild()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(300):
        optimizer.zero_grad()
        losses = [F.cross_entropy(model(pair["input"])[None], torch.tensor([pair["output"]]))
                  for pair in examples]
        torch.stack(losses).mean().backward()
        optimizer.step()
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, files in {
        "prompt": ["task"], "compile": ["weights", "child"], "predict": ["child", "grid"],
        "evaluate": ["child", "task"],
    }.items():
        command = sub.add_parser(action)
        for name in files:
            command.add_argument(name, type=Path)
        if action == "evaluate":
            command.add_argument("--direct", type=Path, help="Parent predictions as a JSON list of grids")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "compile":
        GridChild.from_weights(args.weights.read_text()).save(args.child)
    elif args.action == "predict":
        print(json.dumps(GridChild.load(args.child).predict(json.loads(args.grid.read_text()))))
    elif args.action == "prompt":
        print(GridChild.writer_prompt(json.loads(args.task.read_text())["train"]))
    else:
        task = json.loads(args.task.read_text())
        child = GridChild.load(args.child)
        zero = GridChild.from_weights({name: [] for name in child.state_dict()})
        models = {"written": child, "zero": zero, "fitted": fitted_control(task["train"])}
        result = {}
        for split in ("train", "test"):
            rows = task[split]
            outputs = {k: [model.predict(r["input"]) for r in rows] for k, model in models.items()}
            if split == "test" and args.direct:
                outputs["parent_direct"] = json.loads(args.direct.read_text())
            result[split] = {k: {"exact": sum(guess == r["output"] for guess, r in zip(v, rows, strict=True)),
                                 "total": len(rows), "predictions": v} for k, v in outputs.items()}
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
