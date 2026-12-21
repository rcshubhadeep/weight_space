"""ARC with written grid programs: load tasks, run the comparison arms, save the evidence.

Library use::

    from weight_space import ChatClient
    from weight_space import arc
    tasks = arc.load_tasks("artifacts/arc_agi2/source.zip", split="evaluation")
    chosen = arc.select_tasks(tasks, rule="smallest", n=20)
    client = ChatClient()                       # OpenRouter key from the environment
    arc.run_cohort(chosen, "results/arc_writer/run1", lambda task_id: (client, client))

Command line: ``python -m weight_space.arc --help``.

Arms, all scored on the same test grids (a task counts only if every test grid is exact):

- ``written``: the writer's frozen program, as written.
- ``written_finetune``: the written weights refined by gradient descent on the worked pairs.
- ``same_architecture``: the writer's architecture, random weights, gradient descent (per seed).
- ``generic_conv``: a fixed three-layer conv net, random weights, gradient descent (per seed).
- ``direct`` (optional): the writer answers the test grids itself, in a separate conversation.

The writer conversation sees only worked pairs. Test inputs are read after the program is
frozen. Gradient arms early-stop once every worked pair is exact.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from zipfile import ZipFile

import torch

from .arc_writer import ReplayWriter, direct_answers, manual_writer, write_program
from .grid_program import GENERIC_CONV, GridProgram, architecture, fit, score

ARMS = ("written", "written_finetune", "same_architecture", "generic_conv", "direct")


def _check_task(task, name):
    ok = (isinstance(task, dict) and all(isinstance(task.get(k), list) and task[k] for k in ("train", "test"))
          and all("input" in p and "output" in p for p in task["train"] + task["test"]))
    if not ok:
        raise ValueError(f"{name} is not an ARC task with train and test pairs")
    return task


def load_tasks(source, split=None):
    """Read ARC task files from a directory or zip archive.

    Returns ``{task_id: {"task": ..., "sha256": ..., "path": ...}}``. With ``split``
    (for example ``training`` or ``evaluation``) only files in a folder of that name count.
    """
    source = Path(source)
    found = {}

    def add(name, raw):
        path = Path(name)
        if split and path.parent.name != split:
            return
        task_id = path.stem
        if task_id in found:
            raise ValueError(f"Task {task_id} appears twice in {source}")
        found[task_id] = {"task": _check_task(json.loads(raw), name),
                          "sha256": hashlib.sha256(raw).hexdigest(), "path": name}

    if source.is_dir():
        for path in sorted(source.rglob("*.json")):
            add(path.relative_to(source).as_posix(), path.read_bytes())
    else:
        with ZipFile(source) as archive:
            for name in sorted(archive.namelist()):
                if name.endswith(".json") and "__MACOSX" not in name:
                    add(name, archive.read(name))
    if not found:
        raise ValueError(f"No ARC tasks found in {source}" + (f" under a '{split}' folder" if split else ""))
    return found


def select_tasks(tasks, *, rule="smallest", n=None, include=None, exclude=()):
    """Choose tasks without looking at test data.

    ``smallest`` sorts by total worked-input area, then ID; ``id`` sorts by ID.
    ``include`` keeps only the listed IDs (in the given order).
    """
    if include:
        missing = [t for t in include if t not in tasks]
        if missing:
            raise ValueError(f"Unknown task IDs: {missing}")
        ids = list(include)
    elif rule == "smallest":
        ids = sorted(tasks, key=lambda t: (sum(len(p["input"]) * len(p["input"][0])
                                               for p in tasks[t]["task"]["train"]), t))
    elif rule == "id":
        ids = sorted(tasks)
    else:
        raise ValueError("rule must be 'smallest' or 'id'")
    ids = [t for t in ids if t not in set(exclude)]
    return {t: tasks[t] for t in ids[:n]}


def _solved(predictions, test):
    flags = [p == pair["output"] for p, pair in zip(predictions, test, strict=True)]
    return {"grids": flags, "solved": all(flags)}


def _predict(program, test):
    out = []
    for pair in test:
        try:
            out.append(program.predict(pair["input"]))
        except ValueError:
            out.append(None)
    return out


def _gradient_arm(spec, train, test, seeds, steps, lr):
    runs = []
    for seed in seeds:
        torch.manual_seed(seed)
        program = GridProgram(spec, weights="random")
        record = fit(program, train, steps=steps, lr=lr, seed=seed)
        predictions = _predict(program, test)
        runs.append({**record, "parameters": program.parameter_count(), "train": score(program, train),
                     "predictions": predictions, **_solved(predictions, test)})
    return {"runs": runs, "solved_seeds": sum(r["solved"] for r in runs), "seeds": len(runs)}


def evaluate_task(task, writer, *, direct_writer=None, rounds=4, seeds=(0, 1, 2), fit_steps=400,
                  lr=0.01, finetune_lr=0.003, log=None):
    """Run every arm on one task and return a JSON-serializable report.

    ``writer`` and ``direct_writer`` are callables taking OpenAI-style messages and
    returning a string or :class:`weight_space.llm.Reply`.
    """
    train, test = task["train"], task["test"]
    started = time.time()
    spec, info = write_program(train, writer, rounds=rounds, log=log, note=task.get("note"))
    report = {"writer": info, "arms": {}}
    if spec is None:
        report["arms"]["written"] = {"error": "no valid program", "solved": False, "grids": [False] * len(test)}
    else:
        # The program is frozen here; test inputs are used only from this point on.
        written = GridProgram(spec)
        predictions = _predict(written, test)
        report["program"] = spec
        report["arms"]["written"] = {"parameters": written.parameter_count(), "train": score(written, train),
                                     "predictions": predictions, **_solved(predictions, test)}
        tuned = GridProgram(spec)
        record = fit(tuned, train, steps=fit_steps, lr=finetune_lr, seed=0)
        predictions = _predict(tuned, test)
        report["finetuned_program"] = tuned.to_spec(transformation=spec.get("transformation"))
        report["arms"]["written_finetune"] = {**record, "train": score(tuned, train),
                                              "predictions": predictions, **_solved(predictions, test)}
        report["arms"]["same_architecture"] = _gradient_arm(architecture(spec), train, test, seeds, fit_steps, lr)
    report["arms"]["generic_conv"] = _gradient_arm(GENERIC_CONV, train, test, seeds, fit_steps, lr)
    if direct_writer is not None:
        predictions = direct_answers(train, [p["input"] for p in test], direct_writer, log=log)
        report["arms"]["direct"] = {"predictions": predictions, **_solved(predictions, test)}
    report["seconds"] = round(time.time() - started, 1)
    return report


def summarize(reports):
    """Task counts per arm. Gradient arms report the mean over seeds and the any-seed count."""
    summary = {"tasks": len(reports)}
    for arm in ARMS:
        rows = [r["arms"][arm] for r in reports.values() if arm in r["arms"]]
        if not rows:
            continue
        if "runs" in rows[0]:
            summary[arm] = {
                "mean_solved": round(sum(r["solved_seeds"] / r["seeds"] for r in rows), 2),
                "any_seed": sum(r["solved_seeds"] > 0 for r in rows), "of": len(rows)}
        else:
            summary[arm] = {"solved": sum(r["solved"] for r in rows), "of": len(rows),
                            "test_grids": f"{sum(sum(r['grids']) for r in rows)}/{sum(len(r['grids']) for r in rows)}"}
    written = [r["arms"]["written"] for r in reports.values() if "parameters" in r["arms"]["written"]]
    # A program with no weights is solved by its architecture alone; gradient arms cannot differ.
    summary["written_parameter_free"] = {
        "programs": sum(w["parameters"] == 0 for w in written),
        "solved": sum(w["parameters"] == 0 and w["solved"] for w in written)}
    both = [r for r in reports.values() if "direct" in r["arms"]]
    if both:
        direct = [r for r in both if r["arms"]["direct"]["solved"]]
        summary["written_given_direct"] = {"solved": sum(r["arms"]["written"]["solved"] for r in direct),
                                           "of": len(direct)}
    return summary


def _transcript_cost(path):
    if not path.is_file():
        return 0.0
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sum((r.get("usage") or {}).get("cost") or 0 for r in rows)


def run_cohort(tasks, out, writers, *, settings=None, resume=True, budget_usd=None, **evaluate_options):
    """Evaluate selected tasks and save one folder per task plus a summary.

    ``writers(task_id)`` returns ``(program_writer, direct_writer_or_None)``.
    ``settings`` is stored in the manifest (writer model, selection rule, ...).
    ``budget_usd`` stops before starting a task once the cost reported by the endpoint
    (OpenRouter's ``usage.cost``) reaches the budget. A task already started finishes,
    so the overshoot is at most one task.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"settings": settings or {}, "options": {k: list(v) if isinstance(v, tuple) else v
                                                        for k, v in evaluate_options.items()},
                "tasks": list(tasks), "sha256": {t: tasks[t]["sha256"] for t in tasks},
                "paths": {t: tasks[t]["path"] for t in tasks}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    reports, spent, stopped = {}, [0.0], None
    for task_id, entry in tasks.items():
        folder = out / task_id
        if resume and (folder / "report.json").is_file():
            reports[task_id] = json.loads((folder / "report.json").read_text())
            spent[0] += _transcript_cost(folder / "transcript.jsonl")
            continue
        if budget_usd is not None and spent[0] >= budget_usd:
            stopped = task_id
            print(f"Budget reached (${spent[0]:.2f} of ${budget_usd:.2f}); stopping before {task_id}", flush=True)
            break
        folder.mkdir(exist_ok=True)
        transcript = folder / "transcript.jsonl"
        transcript.write_text("")

        def log(record, path=transcript):
            spent[0] += (record.get("usage") or {}).get("cost") or 0
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

        program_writer, direct_writer = writers(task_id)
        report = evaluate_task(entry["task"], program_writer, direct_writer=direct_writer, log=log,
                               **evaluate_options)
        report["sha256"] = entry["sha256"]
        if "program" in report:
            (folder / "program.json").write_text(json.dumps(report["program"]) + "\n")
        (folder / "report.json").write_text(json.dumps(report) + "\n")
        reports[task_id] = report
        arms = report["arms"]
        print(task_id, f"${spent[0]:.2f}", " ".join(f"{a}={arms[a]['solved'] if 'solved' in arms[a] else arms[a]['solved_seeds']}"
                                for a in ARMS if a in arms), flush=True)
    summary = summarize(reports)
    summary["cost_usd"] = round(spent[0], 4)
    if stopped:
        summary["stopped_for_budget_before"] = stopped
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv=None):
    from .llm import ChatClient, LLMError, load_env_file

    parser = argparse.ArgumentParser(description="Have a writer model author ARC grid programs and compare arms.")
    parser.add_argument("--source", required=True, help="ARC zip archive or directory of task JSON files")
    parser.add_argument("--split", help="Folder name to read, e.g. training or evaluation")
    parser.add_argument("--out", required=True, help="Output folder (resumes finished tasks)")
    parser.add_argument("--select", default="smallest", choices=("smallest", "id"))
    parser.add_argument("--n", type=int, help="Number of tasks after sorting")
    parser.add_argument("--tasks", nargs="+", help="Explicit task IDs instead of a selection rule")
    parser.add_argument("--exclude", nargs="+", default=())
    parser.add_argument("--writer", default="openrouter",
                        help="'openrouter' (any OpenAI-compatible endpoint via env), 'manual', or 'replay:<run folder>'")
    parser.add_argument("--model", help="Model slug; default WEIGHT_SPACE_WRITER_MODEL or anthropic/claude-opus-5.5")
    parser.add_argument("--effort", help="Reasoning effort: low, medium, high, xhigh, max or none")
    parser.add_argument("--max-tokens", type=int, default=32000)
    parser.add_argument("--rounds", type=int, default=4, help="Writer replies per task, including revisions")
    parser.add_argument("--direct", action="store_true", help="Also ask the writer to answer the test grids directly")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--fit-steps", type=int, default=400)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--budget-usd", type=float, help="Stop starting new tasks once reported API cost reaches this")
    args = parser.parse_args(argv)

    for candidate in (Path.cwd() / ".env", Path(__file__).resolve().parents[1] / ".env"):
        if load_env_file(candidate):
            break
    torch.set_num_threads(1)
    tasks = select_tasks(load_tasks(args.source, args.split), rule=args.select, n=args.n,
                         include=args.tasks, exclude=args.exclude)
    settings = {"source": str(args.source), "split": args.split, "select": args.select, "n": args.n,
                "include": args.tasks, "exclude": list(args.exclude), "writer": args.writer}
    if args.writer == "openrouter":
        try:
            client = ChatClient(args.model, reasoning_effort=args.effort, max_tokens=args.max_tokens)
        except LLMError as error:
            parser.error(str(error))
        settings["client"] = client.describe()
        writers = lambda task_id: (client, client if args.direct else None)
    elif args.writer == "manual":
        writers = lambda task_id: (manual_writer, manual_writer if args.direct else None)
    elif args.writer.startswith("replay:"):
        root = Path(args.writer.split(":", 1)[1])

        def writers(task_id):
            replay = ReplayWriter(root / task_id / "transcript.jsonl")
            return replay.for_program(), replay.for_direct() if args.direct else None
    else:
        parser.error("--writer must be openrouter, manual or replay:<folder>")
    summary = run_cohort(tasks, args.out, writers, settings=settings, resume=not args.no_resume,
                         budget_usd=args.budget_usd,
                         rounds=args.rounds, seeds=tuple(args.seeds), fit_steps=args.fit_steps)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
