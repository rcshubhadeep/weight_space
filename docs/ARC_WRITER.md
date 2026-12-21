# ARC: a writer model authors the network

A writer LLM sees only the worked pairs of an ARC task. It chooses an architecture from a small set of neural primitives and writes every weight as a number. The resulting network runs on CPU with no access to the writer. We compare it with gradient descent on the same architecture and on a generic conv net. All arms use the same test grids.

The earlier [fixed-architecture cohort](../results/arc_cohort/protocol.txt) had the parent solve 12/12 tasks directly, but its 3×3-conv children solved only 3/12. Rotations, transposes and global rules cannot be expressed by one local convolution. This experiment removes that constraint and measures what remains of the parent-to-child gap.

## Set up a writer

Create `.env` in the repository root (it is git-ignored) from [.env.example](../.env.example):

```
OPENROUTER_API_KEY=sk-or-...
```

Defaults: model `anthropic/claude-opus-5.5` and reasoning effort `high`. Override them with `WEIGHT_SPACE_WRITER_MODEL` / `WEIGHT_SPACE_REASONING_EFFORT` or the `--model` / `--effort` flags. Any OpenRouter slug works, such as `openai/gpt-6.2-astra` or `google/gemini-4-carbon`. For another OpenAI-compatible endpoint, set `WEIGHT_SPACE_LLM_BASE_URL` and `WEIGHT_SPACE_LLM_API_KEY`.

## Run

```powershell
python -m weight_space.arc --source artifacts/arc_agi/source.zip --split training --select smallest --n 12 --direct --out results/arc_writer/my_run
```

- `--direct` also asks the writer to answer the test grids itself, in a separate conversation that starts after the program is frozen. This gives the parent-to-child gap.
- `--rounds 4` limits writer replies per task. After each reply the program runs on the worked pairs, and the writer sees exact/wrong cells and may revise. The best program on the worked pairs is kept.
- `--writer replay:<run folder>` reruns a finished run from its saved transcripts without API calls. `--writer manual` prints each prompt and reads the reply from stdin.
- Finished tasks are skipped when the command is repeated, so an interrupted run resumes.

Each task folder holds `transcript.jsonl` (every prompt and reply, with token usage and cost when OpenRouter reports them), `program.json` (the frozen written network) and `report.json` (all arms, predictions and train scores). `manifest.json` records task hashes and settings. `summary.json` has the counts.

For ARC-AGI-2, download the [ARC-AGI-2 repository archive](https://github.com/arcprize/ARC-AGI-2) to `artifacts/arc_agi2/source.zip` and use `--split evaluation`. Public ARC-AGI-1 training puzzles are likely familiar to frontier writers.

## Use it as a library

```python
from weight_space import ChatClient, GridProgram, write_program
from weight_space import arc

tasks = arc.load_tasks("artifacts/arc_agi/source.zip", split="training")
task = tasks["6150a2bd"]["task"]
spec, info = write_program(task["train"], ChatClient(), rounds=4)   # any callable(messages) -> str works
child = GridProgram(spec)                                           # the writer is no longer needed
print(child.predict(task["test"][0]["input"]))
report = arc.evaluate_task(task, ChatClient(), seeds=(0, 1, 2))      # every arm on one task
```

To bring your own writer, pass any function that takes OpenAI-style `messages` and returns the reply text. To compare a new training baseline, use `GridProgram(arc_spec, weights="random")` with `fit`. The primitive set lives in [grid_program.py](../weight_space/grid_program.py), and the writer sees exactly the reference in `weight_space.arc_writer.REFERENCE`.

## Primitives

| Step | Weights | Purpose |
|---|---|---|
| `geometric` | none | rotate, flip, transpose, anti-transpose |
| `tile`, `upscale`, `block_pool` | none | change grid size |
| `features` | none | append global/row/column means and maxima, directional cumulative max, mirrored copies, coordinates, parity, border |
| `multiply` | none | append products of two channels |
| `select` | none | keep chosen channels |
| `conv` | sparse numbers | k×k cross-correlation (k ∈ 1,3,5,7), optional ReLU |

The final tensor must have 10 channels. Each cell's argmax is its color.

## Arms

| Arm | What it tests |
|---|---|
| `written` | The writer's numbers, frozen before the test inputs are read |
| `written_finetune` | The written weights refined by Adam on the worked pairs, stopping once every pair is exact |
| `same_architecture` | The writer's architecture with random weights trained by Adam (three seeds). Shows whether the written **numbers** add anything beyond the written **structure** |
| `generic_conv` | A fixed 10→32→32→10 conv net trained by Adam (three seeds) |
| `direct` | The writer's own answer |

`written_parameter_free` in the summary counts programs with no weights. The architecture alone solves those, so gradient arms on the same architecture cannot differ from the written one. Report results with and without them.

## Hand-written pilot (not the LLM pipeline)

To test the pipeline, Claude (Opus 5.5, in a Claude Code session) acted as the writer once for the same 12 public tasks. It saw worked pairs only and gave one reply per task with no revisions. It may know these public puzzles. [Programs and reasoning](../examples/arc_handwritten_pilot.py) � [Run folder](../results/arc_writer/pilot_handwritten)

| Arm | Tasks solved (of 12) |
|---|---:|
| Fixed 3×3-conv child, earlier cohort | 3 |
| Written program | 12 |
| Written + fine-tune | 12 |
| Same architecture, gradient descent | 8.33 mean over 3 seeds (9 with any seed) |
| Generic conv net, gradient descent | 1.0 mean (1 with any seed) |

Four of the 12 programs have no weights (rotations and a transpose), and all four are solved. Among the 8 programs with weights, gradient descent on the written architecture solved 4 with every seed and 1 with one seed. It failed on the row-alternation, modal-fill and modal-keep tasks, which the written numbers solve. With 2–4 worked pairs, the written numbers carry information the gradient cannot recover from the examples on these tasks. This pilot shows that the primitives can express the cohort and that the arms run. It is not evidence about LLM writers, which is what the API runs measure.
