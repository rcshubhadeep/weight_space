"""Offline, immediate-feedback replay. Add --generate to use local Qwen once."""

import argparse
import json
import re
from pathlib import Path

from weight_space.online import OnlineAdapter
from weight_space.strategies import Record, WrittenChild


LABELS = ("billing", "access")
ROOT = Path("results/online_routing/signed")


def stream():
    # One vocabulary change. Each block contains eight tickets per team.
    old = ("invoice", "password")
    new = ("charge", "login", "refund", "verification")
    mixed = new + ("payment", "account", "price", "sign in")
    for block, terms in enumerate([old, new, mixed, mixed, mixed, mixed]):
        for i in range(16):
            suffix = ("problem", "question", "issue", "help")[(i // 2 + block) % 4]
            yield Record(f"{terms[i % len(terms)]} {suffix} #{16*block+i}", LABELS[i % 2])


def child(weights, origin):
    if (not isinstance(weights, dict) or not 1 <= len(weights) <= 32
            or any(not isinstance(k, str) or not 1 <= len(k) <= 40 or
                   type(v) not in (int, float) or not -5 <= v <= 5
                   for k, v in weights.items())):
        raise ValueError("Expected up to 32 short cues with finite weights in [-5,5]")
    return WrittenChild(LABELS, list(weights), [[0, v] for v in weights.values()] + [[0, 0]], origin)


def prompt(rows):
    return (
        "Extract keywords for a support ticket classifier. List 8 distinctive keywords for "
        "each class, including the example keywords and related synonyms. "
        "Omit generic words shared by both classes and ticket numbers. "
        "Write exactly two comma-separated lines in this format, with no explanation.\n"
        "-1 billing: keyword, keyword, keyword\n+1 access: keyword, keyword, keyword\n\n"
        + "\n".join(f"{r.text} -> {r.label}" for r in rows)
    )


def parse_program(raw, rows=()):
    # Some models echo the entire labeled block. Only allow an exact copy.
    if rows:
        echo = "\n".join(f"{r.text} -> {r.label}" for r in rows)
        raw = raw.strip().removesuffix("\n\n" + echo)
    lines = raw.strip().splitlines()
    if len(lines) != 2:
        raise ValueError("Expected two signed rows")
    weights = {}
    for line, prefix, sign in zip(lines, ("-1 billing:", "+1 access:"), (-1, 1)):
        if not line.startswith(prefix):
            raise ValueError("Unexpected class header")
        for term in line[len(prefix):].lower().split(","):
            term = term.strip()
            if not re.fullmatch("[a-z][a-z -]*", term) or weights.get(term, sign) != sign:
                raise ValueError("Invalid or ambiguous cue")
            weights[term] = sign
    return child(weights, "Qwen")


def generate(message):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = "artifacts/qwen2.5-1.5b-instruct"
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float16
    ).to("cuda").eval()
    text = tok.apply_chat_template([{"role": "user", "content": message}],
                                   tokenize=False, add_generation_prompt=True)
    prefix = "-1 billing:"
    inputs = tok(text + prefix, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    return prefix + tok.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)


def replay(writer):
    initial = child({"invoice": -1, "password": 1}, "seed")
    gate = OnlineAdapter(initial)
    ridge = OnlineAdapter(initial)
    log = []
    for i, row in enumerate(stream()):
        answers = dict(frozen=initial.predict(row.text), ridge=ridge.predict(i, row.text),
                       contest=gate.predict(i, row.text))
        log.append({k: int(v == row.label) for k, v in answers.items()})
        for adapter in (ridge, gate):
            request = adapter.feedback(i, row.label)
            if request is None:
                continue
            rows = request.examples
            words = sorted(set(re.findall("[a-z]+", " ".join(r.text for r in rows))))
            numeric = child(dict.fromkeys(words, 0), "words").fit(rows)
            candidates = {"ridge": numeric}
            # One author call per replay, even if multiple blocks trigger.
            if adapter is gate and writer is not None:
                raw = writer(prompt(rows))
                writer = None
                try:
                    authored = parse_program(raw, rows)
                except (ValueError, TypeError) as exc:
                    print("Invalid proposed program, keeping ridge challenger", exc)
                else:
                    candidates.update(written=authored, hybrid=authored.fit(rows))
            adapter.stage(request, candidates)
    return dict(
        correct_per_16={k: [sum(r[k] for r in log[j:j+16]) for j in range(0, len(log), 16)]
                        for k in log[0]},
        ridge=ridge.history, contest=gate.history,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", type=Path, help="new output directory")
    args = parser.parse_args()
    root = args.generate or ROOT
    if args.generate:
        root.mkdir(parents=True, exist_ok=False)

    def writer(message):
        file = root / "author.json"
        if args.generate:
            raw = generate(message)
            file.write_text(json.dumps(dict(prompt=message, reply=raw), indent=2))
        saved = json.loads(file.read_text())
        if saved["prompt"] != message:
            raise ValueError("Different writer input")
        return saved["reply"]

    result = json.dumps(replay(writer), indent=2)
    print(result)
    if args.generate:
        (root / "report.json").write_text(result + "\n")


if __name__ == "__main__":
    main()
