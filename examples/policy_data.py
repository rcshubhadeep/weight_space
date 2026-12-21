"""Experiment 03 evaluator. Only title, deployment, and past feedback go to learners."""

import hashlib
import json
import random
from pathlib import Path

from examples.triage_fetch import DATA

OUT = Path("results/memlet_policy")
CACHE = Path("artifacts/memlet_policy")
SHA = "3565674a9ba07dbd13175257bd31476c1acc578f30268ba8e8adc1627405dc1b"
TOPICS = ("Address Bar", "Bookmarks & History", "PDF Viewer", "Session Restore")
ACTIONS = ("Q7KP", "Q9VT", "Q4LM", "Q2XR")
CONTEXTS = ("consumer", "managed")


def stream():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != SHA:
        raise ValueError("Expected the pinned Bugzilla snapshot")
    rng = random.Random(314159)
    mapping = list(range(4))
    rng.shuffle(mapping)
    pools = {(i, year): [] for i in range(4) for year in ("2023", "2025")}
    seen = set()
    for row in sorted(json.loads(DATA.read_bytes()), key=lambda r: r["id"]):
        if row["component"] not in TOPICS:
            continue
        text = " ".join(row["summary"].split())
        if not text or text.casefold() in seen:
            continue
        seen.add(text.casefold())
        if any(a.lower() in text.lower() for a in ACTIONS):
            raise ValueError("Visible queue")
        pools[TOPICS.index(row["component"]), row["creation_time"][:4]].append((row["id"], text))
    for pool in pools.values():
        rng.shuffle(pool)
    rows = []
    for phase, n in (("history", 8), ("development", 4), ("before", 3), ("after", 15)):
        block = []
        for topic in range(4):
            for context in range(2):
                target = 1-topic if context and topic < 2 else topic
                shifted = phase == "after" and context == 1 and topic == 2
                for _ in range(n):
                    key, text = pools[topic, "2025" if phase == "after" else "2023"].pop()
                    block.append(dict(id=key, text=text, context=context, topic=topic,
                                      label=mapping[3 if shifted else target], phase=phase, shifted=shifted))
        rng.shuffle(block)
        rows.extend(block)
    return rows


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
