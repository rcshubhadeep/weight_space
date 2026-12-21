"""Metered public benchmark only. First run the pilot, then pass --continue-run."""

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.memlet_choices import CODES, OUT, tasks
from examples.memlet_replay import write
from weight_space.llm import load_env_file

MODEL = "anthropic/claude-opus-5.5"
CAP = 6.0
MAX_OUTPUT = 512
LEDGER = OUT / "opus.json"
API = "https://openrouter.ai/api/v1"


def reserve(job):
    # Conservative one input token per UTF-8 byte plus chat framing allowance.
    return ((len(job["prompt"].encode()) + 512) * 4 + MAX_OUTPUT * 20) / 1e6


def call(job):
    body = dict(model=MODEL, messages=[dict(role="user", content=job["prompt"])],
                max_tokens=MAX_OUTPUT, reasoning=dict(effort="low"),
                provider=dict(max_price=dict(prompt=4, completion=20)), usage=dict(include=True))
    req = urllib.request.Request(API + "/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                 "Content-Type": "application/json", "X-Title": "weight-space"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=100) as response:
            data = json.load(response)
        usage = data["usage"]
        cost = float(usage["cost"])
        result = data["choices"][0]
        text = (result["message"].get("content") or "").strip()
        valid = len(text) == 1 and text in CODES[:len(job["choices"])]
        return dict(status="ok", model=data["model"], cost=cost, input_tokens=usage["prompt_tokens"],
                    output_tokens=usage["completion_tokens"], seconds=time.perf_counter()-start,
                    finish=result.get("finish_reason"), code=text if valid else None,
                    answer=job["choices"][CODES.index(text)] if valid else None)
    except urllib.error.HTTPError as exc:
        return dict(status=f"HTTP {exc.code}")
    except Exception as exc:
        return dict(status=type(exc).__name__)


def main(extend):
    load_env_file()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("Missing OpenRouter credential")
    with urllib.request.urlopen(API + "/models", timeout=30) as response:
        pricing = next(x["pricing"] for x in json.load(response)["data"] if x["id"] == MODEL)
    if float(pricing["prompt"]) > 4e-6 or float(pricing["completion"]) > 20e-6:
        raise RuntimeError("Prices changed")
    groups = list(tasks())
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    if len(ledger) % 3 or any(r["status"] != "ok" or r["cost"] > r["reserved"]
                              or r["model"] != MODEL for r in ledger):
        raise RuntimeError("Unreconciled reservation. Do not retry.")
    if [r["digest"] for r in ledger] != [j["digest"] for g in groups[:len(ledger)//3] for j in g]:
        raise RuntimeError("Prompts changed")
    if extend and len(ledger) < 12:
        raise RuntimeError("Pilot required first")
    stop = len(groups) if extend else 4
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i in range(len(ledger)//3, stop, 2):
            batch = [job for group in groups[i:min(i+2,stop)] for job in group]
            spent = sum(r["cost"] for r in ledger)
            if spent + sum(map(reserve, batch)) > CAP:
                print("Budget stop", spent)
                break
            reservations = [dict(status="pending", id=j["id"], arm=j["arm"], digest=j["digest"],
                                 reserved=reserve(j)) for j in batch]
            ledger.extend(reservations)
            write(LEDGER, ledger)
            for entry, result in zip(reservations, pool.map(call, batch), strict=True):
                entry.update(result)
            write(LEDGER, ledger)
            for entry in reservations:
                if entry["status"] != "ok" or entry["cost"] > entry["reserved"] or entry["model"] != MODEL:
                    raise RuntimeError(f"Reconcile before continuing: {entry['status']}")
            print(len(ledger), "requests", round(sum(r["cost"] for r in ledger), 5),
                  "USD, invalid", sum(r["answer"] is None for r in ledger), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continue-run", action="store_true")
    main(parser.parse_args().continue_run)
