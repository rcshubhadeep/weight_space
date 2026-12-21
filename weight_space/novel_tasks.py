"""Generate new ARC-format tasks from rules defined here, so no writer can have seen them.

Each family is a rule with random parameters (colors, axes, ...). A task gets a few
worked pairs at small sizes and more test grids, including larger sizes than any worked
pair, so a written network must implement the rule rather than fit the examples. The
rule and its parameters go to a separate ``rules.json``; task files contain only
``train``, ``test`` and a ``note`` shown to the writer.

    python -m weight_space.novel_tasks --out results/novel_tasks/suite_20261210 --seed 20261210
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

BG = 0
NONZERO = list(range(1, 10))


def _colors(rng, k, exclude=()):
    return rng.sample([c for c in NONZERO if c not in exclude], k)


def _blank(h, w):
    return [[BG] * w for _ in range(h)]


def _scatter(rng, h, w, palette, density):
    return [[rng.choice(palette) if rng.random() < density else BG for _ in range(w)] for _ in range(h)]


# Each family: (description, sample_params(rng), make_input(rng, h, w, params, pair_index), apply(grid, params))

def _neighbor_params(rng):
    a, x, y, z = _colors(rng, 4)
    return {"color": a, "by_count": [x, y, z]}


def _neighbor_input(rng, h, w, p, k):
    return _scatter(rng, h, w, [p["color"]], 0.45)


def _neighbor_apply(g, p):
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] == p["color"]:
                n = sum(0 <= r + dr < h and 0 <= c + dc < w and g[r + dr][c + dc] == p["color"]
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                out[r][c] = p["by_count"][min(n, 2)]
    return out


def _majority_params(rng):
    return {"palette": _colors(rng, 3)}


def _majority_input(rng, h, w, p, k):
    while True:
        g = [[rng.choice(p["palette"]) for _ in range(w)] for _ in range(h)]
        counts = [[sum(g[r][c] == col for r in range(h)) for col in p["palette"]] for c in range(w)]
        if all(sorted(cs)[-1] != sorted(cs)[-2] for cs in counts):
            return g


def _majority_apply(g, p):
    h, w = len(g), len(g[0])
    best = [max(p["palette"], key=lambda col: sum(g[r][c] == col for r in range(h))) for c in range(w)]
    return [[best[c] for c in range(w)] for _ in range(h)]


def _shadow_params(rng):
    a, s = _colors(rng, 2)
    return {"color": a, "shadow": s}


def _shadow_input(rng, h, w, p, k):
    return _scatter(rng, h, w, [p["color"]], 0.1)


def _shadow_apply(g, p):
    h, w = len(g), len(g[0])
    out = [row[:] for row in g]
    for r in range(h):
        for c in range(w):
            if g[r][c] != BG:
                k = 1
                while r + k < h and c + k < w:
                    if g[r + k][c + k] == BG:
                        out[r + k][c + k] = p["shadow"]
                    k += 1
    return out


def _parity_params(rng):
    a, b, o = _colors(rng, 3)
    return {"swap": [a, b], "other": o, "parity": rng.randint(0, 1)}


def _parity_input(rng, h, w, p, k):
    return _scatter(rng, h, w, p["swap"] + [p["other"]], 0.7)


def _parity_apply(g, p):
    a, b = p["swap"]
    return [[{a: b, b: a}.get(v, v) if (r + c) % 2 == p["parity"] else v for c, v in enumerate(row)]
            for r, row in enumerate(g)]


def _mirror_params(rng):
    return {"axis": rng.choice(["left-right", "top-bottom"]), "palette": _colors(rng, 2)}


def _mirror_input(rng, h, w, p, k):
    return _scatter(rng, h, w, p["palette"], 0.25)


def _mirror_apply(g, p):
    m = [row[::-1] for row in g] if p["axis"] == "left-right" else g[::-1]
    return [[v if v != BG else mv for v, mv in zip(row, mrow)] for row, mrow in zip(g, m)]


def _frame_params(rng):
    colors = _colors(rng, 4)
    return {"noise": colors[0], "markers": colors[1:]}


def _frame_input(rng, h, w, p, k):
    g = _scatter(rng, h, w, [p["noise"]], 0.2)
    g[rng.randrange(1, h - 1)][rng.randrange(1, w - 1)] = p["markers"][k % 3]
    return g


def _frame_apply(g, p):
    h, w = len(g), len(g[0])
    marker = next(v for row in g for v in row if v in p["markers"])
    return [[marker if r in (0, h - 1) or c in (0, w - 1) else g[r][c] for c in range(w)] for r in range(h)]


def _bar_params(rng):
    colors = _colors(rng, 3)
    return {"bar": colors[0], "palette": colors[1:]}


def _bar_input(rng, h, w, p, k):
    return _scatter(rng, h, w, p["palette"], 0.35)


def _bar_apply(g, p):
    return [[p["bar"] if c < sum(v != BG for v in row) else BG for c in range(len(row))] for row in g]


def _rings_params(rng):
    m, d1, d2 = _colors(rng, 3)
    return {"marker": m, "rings": [d1, d2]}


def _rings_input(rng, h, w, p, k):
    g = _blank(h, w)
    for _ in range(rng.randint(1, 2)):
        g[rng.randrange(h)][rng.randrange(w)] = p["marker"]
    return g


def _rings_apply(g, p):
    h, w = len(g), len(g[0])
    marks = [(r, c) for r in range(h) for c in range(w) if g[r][c] == p["marker"]]
    out = _blank(h, w)
    for r in range(h):
        for c in range(w):
            d = min(max(abs(r - mr), abs(c - mc)) for mr, mc in marks)
            out[r][c] = p["marker"] if d == 0 else p["rings"][d - 1] if d <= 2 else BG
    return out


FAMILIES = {
    "neighbor_recolor": ("each cell of one color is recolored by how many of its 4 neighbors share that color (0, 1, 2+)",
                         _neighbor_params, _neighbor_input, _neighbor_apply),
    "column_majority": ("each column is filled with its most frequent color", _majority_params, _majority_input, _majority_apply),
    "diagonal_shadow": ("each colored cell casts a shadow down-right along its diagonal onto background cells",
                        _shadow_params, _shadow_input, _shadow_apply),
    "parity_swap": ("two colors swap, only on cells whose row+column parity matches", _parity_params, _parity_input, _parity_apply),
    "mirror_overlay": ("background cells take the color of their mirror image", _mirror_params, _mirror_input, _mirror_apply),
    "marker_frame": ("the outer ring is painted with the color of the single marker cell (which varies)",
                     _frame_params, _frame_input, _frame_apply),
    "row_count_bar": ("each row becomes a left-aligned bar as long as its number of colored cells",
                      _bar_params, _bar_input, _bar_apply),
    "distance_rings": ("cells at Chebyshev distance 1 and 2 from the nearest marker get two ring colors",
                       _rings_params, _rings_input, _rings_apply),
}

NOTE = ("Test inputs follow the same rule but may be larger than these pairs, up to {max_side}x{max_side}, "
        "and have different shapes.")


def generate_task(family, rng, *, n_train=3, n_test=6, train_sides=(5, 8), test_sides=(5, 16)):
    """One task of a family with freshly sampled parameters. Returns (task, params)."""
    _, sample, make, apply = FAMILIES[family]
    params = sample(rng)

    def pairs(n, sides, offset):
        out = []
        while len(out) < n:
            h, w = rng.randint(*sides), rng.randint(*sides)
            grid = make(rng, h, w, params, offset + len(out))
            result = apply(grid, params)
            if result != grid:
                out.append({"input": grid, "output": result})
        return out

    train = pairs(n_train, train_sides, 0)
    small = pairs(n_test // 2, train_sides, n_train)
    large = pairs(n_test - n_test // 2, (train_sides[1] + 1, test_sides[1]), n_train + n_test // 2)
    task = {"train": train, "test": small + large, "note": NOTE.format(max_side=test_sides[1])}
    return task, params


def write_suite(out, *, seed, per_family=2, families=None):
    """Write ``tasks/n<k>_<family>.json`` plus ``rules.json`` (hidden from writers) under ``out``."""
    out = Path(out)
    (out / "tasks").mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    rules = {"seed": seed, "families": {}, "tasks": {}}
    for k in range(1, per_family + 1):
        for family in families or FAMILIES:
            task, params = generate_task(family, rng)
            task_id = f"n{k}_{family}"
            raw = json.dumps(task, separators=(",", ":")).encode()
            (out / "tasks" / f"{task_id}.json").write_bytes(raw)
            rules["tasks"][task_id] = {"family": family, "params": params, "sha256": hashlib.sha256(raw).hexdigest()}
            rules["families"][family] = FAMILIES[family][0]
    (out / "rules.json").write_text(json.dumps(rules, indent=2) + "\n")
    return rules


def main():
    parser = argparse.ArgumentParser(description="Generate a suite of new ARC-format tasks.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-family", type=int, default=2)
    args = parser.parse_args()
    rules = write_suite(args.out, seed=args.seed, per_family=args.per_family)
    print(f"{len(rules['tasks'])} tasks written to {Path(args.out) / 'tasks'}")


if __name__ == "__main__":
    main()
