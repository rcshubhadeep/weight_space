"""Hand-written ARC pilot: one person-written grid program per task, from worked pairs only.

Claude (Opus 5.5, in a Claude Code session) acted once as the writer for the 12 tasks of the
fixed-architecture cohort, to test the pipeline before using API writers. Each program is
below with the reasoning behind its weights. The run goes through the same library code as
an LLM writer (``weight_space.arc.run_cohort``), with one reply per task and no revisions.

    python -m examples.arc_handwritten_pilot                 # writes results/arc_writer/pilot_handwritten
    python -m examples.arc_handwritten_pilot --out other_dir

Weight entries are [out_channel, in_channel, dy, dx, value]; omitted entries are zero.
Inputs are one-hot (0/1), so ReLU with a bias works as an exact gate: relu(a + b - 1) is
AND, relu(a - b) is "a and not b", relu(30x - 29) is "x equals 1".
"""

import argparse
import json
from pathlib import Path

from weight_space import arc

ROOT = Path(__file__).resolve().parents[1]


def identity(skip=()):
    return [[c, c, 0, 0, 1] for c in range(10) if c not in skip]


def color_map(mapping):
    """A 1x1 permutation: input color c votes for output color mapping.get(c, c)."""
    return [[mapping.get(c, c), c, 0, 0, 1] for c in range(10)]


PROGRAMS = {
    # Pure geometry: the architecture is the whole solution, there are no weights.
    "6150a2bd": ("rotate 180 degrees", [{"op": "geometric", "kind": "rot180"}]),
    "3c9b0459": ("rotate 180 degrees", [{"op": "geometric", "kind": "rot180"}]),
    "74dd1130": ("transpose", [{"op": "geometric", "kind": "transpose"}]),
    "ed36ccf7": ("rotate 90 degrees counterclockwise", [{"op": "geometric", "kind": "rot90"}]),

    # Color substitutions: a single 1x1 conv holding a permutation matrix.
    "d511f180": ("swap colors 5 and 8", [{"op": "conv", "out": 10, "kernel": 1, "weight": color_map({5: 8, 8: 5})}]),
    "0d3d703e": ("fixed color substitution", [{"op": "conv", "out": 10, "kernel": 1,
                 "weight": color_map({1: 5, 2: 6, 3: 4, 4: 3, 5: 1, 6: 2, 8: 9, 9: 8})}]),

    # Every cell sees each color's frequency (channels 10-19); copying them to the outputs
    # makes the most frequent color win the argmax everywhere.
    "5582e5ca": ("fill the grid with the most frequent color", [
        {"op": "features", "names": ["global_mean"]},
        {"op": "conv", "out": 10, "kernel": 1, "weight": [[c, 10 + c, 0, 0, 1] for c in range(10)]}]),

    # cummax_down (channels 10-19) carries each color to every cell below it. Background keeps
    # weight 1 and carried colors weight 2, so a color above a cell beats its background.
    "d037b0a7": ("extend every colored cell downward", [
        {"op": "features", "names": ["cummax_down"]},
        {"op": "conv", "out": 10, "kernel": 1,
         "weight": [[0, 0, 0, 0, 1]] + [[c, 10 + c, 0, 0, 2] for c in range(1, 10)]}]),

    # Two rows. Channels 10-19 are the other row's colors (flip_v), channel 20 is column parity.
    # Hidden c = relu(own_c - parity): own color on even columns. Hidden 10+c =
    # relu(other_c + parity - 1): other row's color on odd columns. The output adds the two.
    "e9afcf9a": ("alternate the two row colors along each row", [
        {"op": "features", "names": ["flip_v", "col_parity"]},
        {"op": "conv", "out": 20, "kernel": 1, "activation": "relu",
         "weight": [[c, c, 0, 0, 1] for c in range(10)] + [[c, 20, 0, 0, -1] for c in range(10)]
                 + [[10 + c, 10 + c, 0, 0, 1] for c in range(10)] + [[10 + c, 20, 0, 0, 1] for c in range(10)],
         "bias": [[10 + c, -1] for c in range(10)]},
        {"op": "conv", "out": 10, "kernel": 1,
         "weight": [[c, c, 0, 0, 1] for c in range(10)] + [[c, 10 + c, 0, 0, 1] for c in range(10)]}]),

    # row_mean (10-19) is each color's share of the row. relu(30*share - 29) is 1 only when the
    # share is exactly 1 (exact for rows up to 30 wide). Their sum votes for 5 against a
    # constant 0.5 on color 0.
    "25d8a9c8": ("rows of a single color become 5, other rows 0", [
        {"op": "features", "names": ["row_mean"]},
        {"op": "conv", "out": 10, "kernel": 1, "activation": "relu",
         "weight": [[c, 10 + c, 0, 0, 30] for c in range(10)], "bias": [[c, -29] for c in range(10)]},
        {"op": "conv", "out": 10, "kernel": 1, "weight": [[5, c, 0, 0, 1] for c in range(10)], "bias": [[0, 0.5]]}]),

    # Frequencies (10-19); products x_c * freq_c (20-29) sum to the cell's own-color frequency.
    # Hidden 10+d = relu(freq_d - own_freq) is positive only if a more frequent color exists.
    # Adding 20x those values to gray (5) beats the cell's own color (1). Frequency gaps on a
    # 3x3 grid are at least 1/9, so the margin holds there; it would not on a 30x30 grid.
    "9565186b": ("keep the most frequent color, other cells become 5", [
        {"op": "features", "names": ["global_mean"]},
        {"op": "multiply", "pairs": [[c, 10 + c] for c in range(10)]},
        {"op": "conv", "out": 20, "kernel": 1, "activation": "relu",
         "weight": identity() + [[10 + d, 10 + d, 0, 0, 1] for d in range(10)]
                 + [[10 + d, 20 + c, 0, 0, -1] for d in range(10) for c in range(10)]},
        {"op": "conv", "out": 10, "kernel": 1, "weight": identity() + [[5, 10 + d, 0, 0, 20] for d in range(10)]}]),

    # Channel 10 = column index; channel 11 = column index at the marker (x_5 * col); row_max
    # appends 12 channels, so channel 23 is the marker's column m in every cell of the row.
    # Gates: relu(1 - m) = [m=0], m itself, relu(m - 1) = [m=2]. Outputs: color 2 = [m=0],
    # color 4 = m - 2[m=2] = [m=1], color 3 = [m=2]. Covers 3-column grids only.
    "a85d4709": ("each row takes a color from the column of its 5", [
        {"op": "features", "names": ["col_index"]},
        {"op": "multiply", "pairs": [[5, 10]]},
        {"op": "features", "names": ["row_max"]},
        {"op": "conv", "out": 3, "kernel": 1, "activation": "relu",
         "weight": [[0, 23, 0, 0, -1], [1, 23, 0, 0, 1], [2, 23, 0, 0, 1]], "bias": [[0, 1], [2, -1]]},
        {"op": "conv", "out": 10, "kernel": 1,
         "weight": [[2, 0, 0, 0, 1], [4, 1, 0, 0, 1], [4, 2, 0, 0, -2], [3, 2, 0, 0, 1]]}]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", default=str(ROOT / "artifacts/arc_agi/source.zip"))
    parser.add_argument("--out", default=str(ROOT / "results/arc_writer/pilot_handwritten"))
    args = parser.parse_args()
    tasks = arc.select_tasks(arc.load_tasks(args.source, split="training"), include=list(PROGRAMS))

    def writers(task_id):
        rule, program = PROGRAMS[task_id]
        reply = json.dumps({"transformation": rule, "program": program})
        return (lambda messages: reply), None

    settings = {"source": "ARC-AGI-1 public training", "writer": "hand-written: examples/arc_handwritten_pilot.py",
                "author": "Claude (Opus 5.5) in a Claude Code session, worked pairs only"}
    summary = arc.run_cohort(tasks, args.out, writers, settings=settings, resume=False, rounds=1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
