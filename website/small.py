"""Run python -m website.small from the repository root."""
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from weight_space.grid_child import GridChild
from examples.spurious_feature import Classifier

torch.set_num_threads(1)
grids = []
fixture = [[(3*y+x)%10 for x in range(6)] for y in range(6)]
for path in [Path("results/arc_child"), *sorted(Path("results/arc_cohort").glob("????????"))]:
    if not path.is_dir():
        continue
    writer = json.loads((path/"writer.json").read_text())
    ref = GridChild.load(path/"child.safetensors").predict(fixture)
    assert GridChild.from_weights(writer).predict(fixture)==ref
    grids.append(dict(name=path.name, weights=writer, ref=ref))
assert len(grids)==13
nets = []
for arm in ["before","after"]:
    model = Classifier()
    model.load_state_dict(load_file(f"artifacts/spurious_feature/{arm}.safetensors"))
    probe = [[i/5,j/5] for i in range(-10,11) for j in range(-10,11)]
    nets.append(dict(layers=[dict(w=m.weight.tolist(), b=m.bias.tolist()) for m in
            (model.features[0],model.features[2],model.output)],
            checks=model(torch.tensor(probe)).argmax(1).tolist()))
Path("website/src/small.json").write_text(json.dumps(dict(grids=grids, fixture=fixture, nets=nets),
    separators=(",",":")))
