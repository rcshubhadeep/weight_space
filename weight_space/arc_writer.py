"""Ask a writer model for a grid program's architecture and weights from worked pairs.

The writer sees only the training pairs of a task. It replies with a JSON program
(see :mod:`weight_space.grid_program`). The program is executed locally on the
training pairs and the writer gets the results back for a limited number of revisions.
The best program on the training pairs is frozen before any test input is used.
"""

import json
import re
import sys
from pathlib import Path

from .grid_program import CHANNEL_FEATURES, GEOMETRIC, MAX_PARAMETERS, SCALAR_FEATURES, GridProgram, score

SYSTEM = (
    "You are a weight-space programmer. You design small neural networks and write every one of "
    "their weights by hand, as explicit numbers. You never train them. You reply with JSON only."
)


def _table(entries):
    return "\n".join(f"  - {name}: {meaning}" for name, meaning in entries.items())


REFERENCE = f"""\
# The network you write

The input grid (H rows, W columns, colors 0-9) becomes a tensor x of shape [10, H, W]:
channel c is 1 where the cell has color c, else 0. Your program is a list of steps applied
in order. After the last step x must have exactly 10 channels; the predicted color of each
cell is the argmax over channels (ties go to the lowest index). The output grid size is
whatever size the steps produce (at most 30x30).

Steps (all except conv have no weights):

- {{"op": "geometric", "kind": K}} with K one of:
{_table(GEOMETRIC)}
- {{"op": "tile", "rows": R, "cols": C, "kinds": [[K, ...], ...]}}: an R x C arrangement of
  copies of x, copy (r, c) transformed by geometric kind kinds[r][c] ("kinds" optional,
  default identity). All copies must have the same shape. Output [C_ch, R*H, C*W].
- {{"op": "upscale", "rows": r, "cols": c}}: every cell becomes an r x c block.
- {{"op": "block_pool", "rows": r, "cols": c, "mode": "mean" or "max"}}: each r x c block
  becomes one cell (H and W must be divisible).
- {{"op": "features", "names": [...]}}: append channels after the existing ones, in the
  order listed. With N channels before the step, these names append N channels each,
  feature of channel k at position (offset + k):
{_table(CHANNEL_FEATURES)}
  and these append 1 channel each:
{_table(SCALAR_FEATURES)}
- {{"op": "multiply", "pairs": [[i, j], ...]}}: append one channel per pair, x[i] * x[j].
- {{"op": "select", "channels": [i, ...]}}: keep only these channels, in this order.
- {{"op": "conv", "out": O, "kernel": k, "activation": "relu" or "none",
   "weight": [[o, i, dy, dx, value], ...], "bias": [[o, value], ...]}}:
  a 2-D cross-correlation with k in {{1,3,5,7}}, zero padding k//2 (cells outside the grid
  have every channel 0), N input channels (the current count) and O output channels.
  out[o, r, c] = bias[o] + sum over i, dy, dx of weight[o][i][dy][dx] * x[i, r+dy-k//2, c+dx-k//2].
  Weights and biases are sparse: list only nonzero entries; every omitted entry is 0.
  "activation": "relu" applies max(0, .) afterwards.

Total conv parameters (dense count) must stay below {MAX_PARAMETERS}.

# Reply format

One JSON object, nothing else (a ```json fence is fine):
{{"transformation": "<one sentence describing the rule you inferred>",
  "program": [<steps>]}}
Every number must be written out explicitly. No code, no comments, no ellipses.

# Two valid examples

Rotate the grid 180 degrees (no weights needed):
{{"transformation": "rotate 180", "program": [{{"op": "geometric", "kind": "rot180"}}]}}

Swap colors 1 and 2, keep the rest (a 1x1 conv acting as a color map):
{{"transformation": "swap 1 and 2", "program": [{{"op": "conv", "out": 10, "kernel": 1,
  "weight": [[0,0,0,0,1],[2,1,0,0,1],[1,2,0,0,1],[3,3,0,0,1],[4,4,0,0,1],[5,5,0,0,1],
             [6,6,0,0,1],[7,7,0,0,1],[8,8,0,0,1],[9,9,0,0,1]]}}]}}
"""


def _grid(grid):
    return "\n".join(" ".join(str(v) for v in row) for row in grid)


def task_prompt(train, note=None):
    parts = [REFERENCE, "# The task\n",
             "Infer the transformation from these worked pairs and write a network that performs it "
             "on any input of this task, not only these. You will see how your network does on these "
             "pairs and may revise it a limited number of times.\n"]
    if note:
        parts.append(note + "\n")
    for k, pair in enumerate(train):
        h, w = len(pair["input"]), len(pair["input"][0])
        oh, ow = len(pair["output"]), len(pair["output"][0])
        parts.append(f"## Pair {k}\nInput ({h}x{w}):\n{_grid(pair['input'])}\nOutput ({oh}x{ow}):\n{_grid(pair['output'])}\n")
    return "\n".join(parts)


def parse_reply(text):
    """Extract the JSON object from a reply (last ```json fence, else outermost braces)."""
    fences = re.findall(r"```(?:json)?\s*(.*?)```", text, re.S)
    candidates = list(reversed(fences))
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("No JSON object found in the reply")


def feedback(program, train):
    lines = []
    for k, pair in enumerate(train):
        target = pair["output"]
        try:
            predicted = program.predict(pair["input"])
        except ValueError as error:
            lines.append(f"Pair {k}: runtime error: {error}")
            continue
        if predicted == target:
            lines.append(f"Pair {k}: exact.")
            continue
        if (len(predicted), len(predicted[0])) != (len(target), len(target[0])):
            lines.append(f"Pair {k}: wrong size {len(predicted)}x{len(predicted[0])}, "
                         f"expected {len(target)}x{len(target[0])}. Your output:\n{_grid(predicted)}")
            continue
        wrong = sum(p != t for pr, tr in zip(predicted, target) for p, t in zip(pr, tr))
        lines.append(f"Pair {k}: {wrong} of {len(target) * len(target[0])} cells wrong. Your output:\n"
                     f"{_grid(predicted)}\nExpected:\n{_grid(target)}")
    return "\n\n".join(lines)


def _rank(result):
    return (result["exact"], result["cells"])


def write_program(train, writer, *, rounds=4, log=None, note=None):
    """Run the writer conversation. ``writer(messages)`` returns a Reply or a string,
    or raises StopIteration to end the conversation.

    Returns ``(spec, info)`` for the best program on the training pairs, or
    ``(None, info)`` when no reply produced a valid program.
    """
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_prompt(train, note)}]
    best, history = None, []
    for round_index in range(rounds):
        try:
            reply = writer(messages)
        except StopIteration:  # a writer may end the conversation early (e.g. replay ran out)
            break
        text = reply if isinstance(reply, str) else reply.text
        record = {"round": round_index, "role": "assistant", "content": text}
        if not isinstance(reply, str):
            record.update(model=reply.model, finish_reason=reply.finish_reason, usage=reply.usage, id=reply.id)
        messages.append({"role": "assistant", "content": text})
        try:
            spec = parse_reply(text)
            program = GridProgram(spec)
            result = score(program, train)
            message = feedback(program, train)
            record["train"] = result
            if best is None or _rank(result) > _rank(best[1]):
                best = (spec, result, round_index)
        except (ValueError, KeyError, TypeError) as error:
            message = f"Your reply could not be used: {error}"
            record["error"] = str(error)
        history.append(record)
        if log:
            log(record)
        if best and best[1]["exact"] == len(train) and best[2] == round_index:
            break
        if round_index + 1 < rounds:
            left = rounds - round_index - 1
            note = (f"\n\nYou may revise {left} more time{'s' if left > 1 else ''}. Reply with a complete "
                    "new JSON program (the best program over all rounds is kept).")
            messages.append({"role": "user", "content": message + note})
            if log:
                log({"round": round_index, "role": "user", "content": messages[-1]["content"]})
    info = {"rounds_used": len(history), "history": [{k: v for k, v in h.items() if k != "content"} for h in history]}
    if best is None:
        return None, info
    info.update(selected_round=best[2], train=best[1])
    return best[0], info


def direct_prompt(train, test_inputs):
    parts = ["Infer the transformation from the worked pairs and apply it to each test input.\n"]
    for k, pair in enumerate(train):
        parts.append(f"## Pair {k}\nInput:\n{_grid(pair['input'])}\nOutput:\n{_grid(pair['output'])}\n")
    for k, grid in enumerate(test_inputs):
        parts.append(f"## Test input {k}\n{_grid(grid)}\n")
    parts.append('Reply with one JSON object only: {"outputs": [<grid for test input 0>, ...]}, '
                 "each grid a list of rows of integers.")
    return "\n".join(parts)


def direct_answers(train, test_inputs, writer, *, log=None):
    """The parent's own answers, one attempt, in a conversation separate from the program."""
    messages = [{"role": "user", "content": direct_prompt(train, test_inputs)}]
    reply = writer(messages)
    text = reply if isinstance(reply, str) else reply.text
    if log:
        record = {"round": "direct", "role": "assistant", "content": text}
        if not isinstance(reply, str):
            record.update(model=reply.model, finish_reason=reply.finish_reason, usage=reply.usage, id=reply.id)
        log(record)
    try:
        outputs = parse_reply(text).get("outputs")
    except ValueError:
        return [None] * len(test_inputs)
    if not isinstance(outputs, list):
        return [None] * len(test_inputs)
    return [outputs[k] if k < len(outputs) else None for k in range(len(test_inputs))]


class ReplayWriter:
    """Return assistant replies saved in a transcript.jsonl, in order (no API calls)."""

    def __init__(self, path):
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("role") == "assistant"]
        self.program = [r["content"] for r in rows if r.get("round") != "direct"]
        self.direct = [r["content"] for r in rows if r.get("round") == "direct"]

    def for_program(self):
        replies = iter(self.program)
        return lambda messages: next(replies)

    def for_direct(self):
        replies = iter(self.direct)
        return lambda messages: next(replies)


def manual_writer(messages):
    """Print the latest prompt and read the reply from stdin (finish with EOF)."""
    print(messages[-1]["content"], file=sys.stderr, flush=True)
    print("\nPaste the writer's reply, then send EOF (Ctrl-Z, Enter on Windows).", file=sys.stderr)
    return sys.stdin.read()
