"""Public issue-only routing. Run with python -m examples.memlet_replay [--locality]."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
import torch

from examples.memlet_preflight import SOURCE, REPOS, SHA256, package_labels
from weight_space.decision_memory import DecisionMemory, CONTROLS, paired

OUT = Path("results/memlet_replay")
METHODS = (*CONTROLS, "memlet")


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def cases(repo):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong SWE-bench snapshot")
    rows = pq.read_table(SOURCE, filters=[("repo", "=", repo)],
                         columns=["created_at", "instance_id", "problem_statement", "test_patch"]).to_pylist()
    rows.sort(key=lambda r: (r["created_at"], r["instance_id"]))
    seen, groups, dropped = set(), [[], [], []], [Counter() for _ in range(3)]
    for i, row in enumerate(rows):
        phase = int(i >= 3*len(rows)//5) + int(i >= 4*len(rows)//5)
        text = " ".join(row["problem_statement"].split())
        if not text or text.casefold() in seen:
            dropped[phase]["duplicate" if text else "empty"] += 1
            continue
        seen.add(text.casefold())
        gold = package_labels(row["test_patch"])
        if not gold:
            dropped[phase]["unlabeled"] += 1
            continue
        groups[phase].append((row["instance_id"], text, gold))
    return groups, dropped


def replay(memory, rows):
    results = []
    for key, issue, gold in rows:
        ranking = memory.rank(issue)
        before = perf_counter()
        memory.observe(issue, gold)
        elapsed = perf_counter() - before
        first = {name: preds[0] if preds else None for name, preds in ranking.choices.items()}
        results.append(dict(id=key, gold=gold, catalog=ranking.actions, top=ranking.choices,
                            seconds=dict(ranking.seconds, observe=elapsed), **first))
    return results


def hits(rows):
    return {name: sum(row[name] in row["gold"] for row in rows) for name in METHODS}


def direct(repo):
    (history, development, test), dropped = cases(repo)
    memory = DecisionMemory()
    for _, issue, gold in history:
        memory.observe(issue, gold)
    dev = replay(memory, development)
    scores = hits(dev)
    winner = max(CONTROLS, key=scores.get)
    slug = repo.split("/")[0]
    artifact = OUT / f"{slug}.safetensors"
    memory.compile().save(artifact)
    print(repo, "starting replay", len(test), "development control", winner, flush=True)
    rows = replay(memory, test)
    summary = dict(repo=repo, sha256=SHA256, counts=list(map(len, (history, development, test))),
                   dropped=dropped, snapshot_bytes=artifact.stat().st_size, dev_hits=scores,
                   control=winner, hits=hits(rows), literal_coverage=sum(bool(r["literal"]) for r in rows),
                   unseen=sum(set(r["gold"]).isdisjoint(r["catalog"]) for r in rows),
                   change=paired(rows, "memlet", winner),
                   seconds={k:sum(r["seconds"][k] for r in rows) for k in rows[0]["seconds"]})
    write(OUT / f"{slug}.json", dict(**summary, development=dev, replay=rows))
    print(repo, summary["change"], flush=True)


def locality(repo):
    (history, development, test), _ = cases(repo)
    slug = repo.split("/")[0]
    rows = json.loads((OUT / f"{slug}.json").read_text())["replay"]
    assert [r["id"] for r in rows] == [r[0] for r in test]
    memory, pairs = DecisionMemory(), []
    for _, issue, gold in history + development:
        memory.observe(issue, gold)
    for i, (key, issue, gold) in enumerate(test):
        if rows[i]["memlet"] not in gold:
            # The main replay is the updated branch. Omit exactly one feedback item here.
            without = memory.fork()
            for j in range(i+1, min(i+11, len(test))):
                later, text, targets = test[j]
                guess = without.compile().recall(text, limit=1)[0]
                pairs.append(dict(correction=key, id=later, related=not set(gold).isdisjoint(targets),
                                  gold=targets, updated=rows[j]["memlet"], withheld=guess))
                without.observe(text, targets)
        memory.observe(issue, gold)
    summary = {}
    for flag in (True, False):
        group = [p for p in pairs if p["related"] == flag]
        summary["related" if flag else "unrelated"] = dict(
            **paired(group, "updated", "withheld"),
            changed=sum(p["updated"] != p["withheld"] for p in group),
            corrections=len({p["correction"] for p in group}), later=len({p["id"] for p in group}))
    write(OUT / f"{slug}_locality.json", dict(summary=summary, pairs=pairs))
    print(repo, summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--locality", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for repository in REPOS:
        (locality if args.locality else direct)(repository)
