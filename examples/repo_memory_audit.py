"""Audit historical outcomes and paired decisions without loading the language model."""
import json

from weight_space import ActionMemory
from examples.repo_memory import OUT, records


def main():
    report = json.loads((OUT / "report.json").read_text())
    history, future = records()
    assert report["history"] == [r["id"] for r in history]
    assert history[-1]["date"] < future[0]["date"]
    memory = ActionMemory.load(OUT / f"memory_{len(history)}.safetensors")
    predictions = report["test"]
    for row, event in zip(predictions, future, strict=True):
        assert row["id"] == event["id"] and row["gold"] == event["gold"]
        assert row[f"memory_{len(history)}"] == memory.recall(event["issue"], event["paths"])
    def hits(method, k=1):
        return {r["id"] for r in predictions if set(r[method][:k]).intersection(r["gold"])}
    for method, metrics in report["metrics"].items():
        for key, value in metrics.items():
            assert len(hits(method, int(key[-1]))) == value
    summary = dict(history_end=history[-1]["date"], evaluation_start=future[0]["date"],
                   evaluation_end=future[-1]["date"], packages=len(memory.actions),
                   unseen_only=sum(set(r["gold"]).isdisjoint(memory.actions) for r in predictions),
                   pairs={})
    for a,b in [("memory_200","memory_561"), ("retrieved","memory"), ("retrieval","memory_561"),
                ("ridge","memory_561"), ("retrieved","memory_561")]:
        summary["pairs"][f"{a} to {b}"] = dict(fixed=len(hits(b)-hits(a)), broken=len(hits(a)-hits(b)))
    print(summary)
    (OUT / "audit.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
