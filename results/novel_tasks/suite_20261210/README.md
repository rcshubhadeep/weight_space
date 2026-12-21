# New-task suite, 10 December 2026

There are 16 ARC-format tasks: 8 rule families defined in [weight_space/novel_tasks.py](../../../weight_space/novel_tasks.py), each with 2 independently sampled instances (colors, axes, parities). They were generated on 10 December 2026 with seed 20261210, so no writer model can have seen these instances. The concepts themselves (counting neighbors, mirroring, majority) are familiar.

- Each task has 3 worked pairs with sides of 5–8 and 6 test grids. Three test grids are at worked-pair sizes and three are larger, up to 16×16.
- The writer sees the worked pairs and the note that test grids may be larger, up to 16×16.
- `rules.json` holds the rule, parameters and file hash of each task. Writers never see it.
- All 8 rules can be expressed with the available primitives. `diagonal_shadow` needs about 15 stacked 3×3 convolutions to reach the far corner of a 16×16 grid.

## Frozen protocol for the first API run (set before any writer call)

- Writer: `anthropic/claude-opus-5.5` on OpenRouter, reasoning effort `high`, at most 3 replies per task, plus the direct-answer arm.
- Order: by task ID, so `n1_*` runs first and all 8 families are covered before any second instance.
- Hard cap: stop starting new tasks once reported cost reaches $17 (one task may overshoot).
- Report for every arm: tasks solved (all 6 test grids exact), test grids exact out of 96, and the split between worked-pair-size and larger test grids.
- Dry run without API calls: the generic conv net solved 0/16 tasks (3 seeds).

```powershell
python -m weight_space.arc --source results/novel_tasks/suite_20261210/tasks --select id --rounds 3 --direct --budget-usd 17 --out results/arc_writer/novel_opus_20261210
```
