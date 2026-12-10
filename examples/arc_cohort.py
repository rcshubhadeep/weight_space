"""Replay frozen ARC predictions against the checksum-verified source archive."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from weight_space import GridChild

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results/arc_cohort"


def evaluate():
    manifest = json.loads((RUN / "manifest.json").read_text())
    torch.set_num_threads(1)
    reports = {}
    with ZipFile(ROOT / "artifacts/arc_agi/source.zip") as archive:
        for task_id in manifest["tasks"]:
            member = next(n for n in archive.namelist() if n.endswith(f"/training/{task_id}.json"))
            raw = archive.read(member)
            if hashlib.sha256(raw).hexdigest() != manifest["files"][task_id]:
                raise ValueError(f"Changed source task {task_id}")
            task = json.loads(raw)
            folder = RUN / task_id
            child = GridChild.load(folder / "child.safetensors")
            rebuilt = GridChild.from_weights(json.loads((folder / "writer.json").read_text()))
            if any(not torch.equal(a,b) for a,b in zip(child.parameters(), rebuilt.parameters(), strict=True)):
                raise ValueError(f"Weight record differs from checkpoint {task_id}")
            direct = json.loads((folder / "direct.json").read_text())
            rows = task["test"]
            written = [child.predict(r["input"]) for r in rows]
            def score(predictions):
                return [p == r["output"] for p,r in zip(predictions, rows, strict=True)]
            reports[task_id] = dict(direct=score(direct), written=score(written),
                                    child_training_exact=sum(child.predict(r["input"]) == r["output"] for r in task["train"]),
                                    training_pairs=len(task["train"]), child_predictions=written)
    return reports


if __name__ == "__main__":
    results = evaluate()
    (RUN / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    for task_id, scores in results.items():
        print(task_id, all(scores["direct"]), all(scores["written"]))
