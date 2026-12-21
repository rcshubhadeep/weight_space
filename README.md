# Weight Space

**How much can a small change to a neural network accomplish?** We study two ways to adapt models with limited data. One edits a frozen language model. The other writes a small network that can run independently.

[Results](#results) · [Run locally](#run-locally) · [Research directions](#research-directions) · [Experiment catalog](docs/EXPERIMENT_CATALOG.md) · [Notebooks](notebooks/README.md)

## Results

**Our strongest classification result** came from changing two output rows of Qwen2.5-1.5B-Instruct. On 256 balanced SMS messages, the edit scored **92.57 macro F1**, ahead of LoRA by 3.90 points. The same approach lost to four-shot prompting on 20 Newsgroups.

### SMS · How much did the edit buy?

![Macro F1 on SMS. Zero-shot 47.40, four-shot 74.37, LoRA 88.67, two-row edit 92.57.](docs/figures/sms-comparison.svg)

| Method | Adaptation | Correct | False alarms | Spam missed |
|---|---|---:|---:|---:|
| Zero-shot | Original model | 132/256 | 98 | 26 |
| Four-shot | 4 examples per prompt | 192/256 | 52 | **12** |
| LoRA | 1,089,536 trainable parameters | 227/256 | 14 | 15 |
| **Output edit** | **3,072 stored values** | **237/256** | **5** | 14 |

Nine of the ten extra correct answers over LoRA were legitimate texts spared from the spam folder. A ridge solve fit a rank-one correction to the A/B answer scores using **64 labeled messages**. Another **32** set the strength. The correction takes 12 KiB in FP32. Qwen still runs for each prediction.

**Scope.** One balanced split and one seed. Four-shot and LoRA were added after the original experiment. The original development winner across approaches was a standalone classifier that scored 80.78 on test. The 92.57 result is for the best development-selected Qwen edit.

[Method and controls](results/sms_controls/README.md) · [Predictions](results/sms_controls/report.json) · [Saved weights](results/library_milestone/sms/edit.safetensors) · [Runner](examples/sms_controls.py)

### Where else did it work?

Each row compares methods within one experiment. F1 and accuracy use a 0–100 scale. Counts refer to correct decisions unless otherwise stated.

| Task | Comparison | Result | What limits the claim |
|---|---|---:|---|
| [AG News](results/library_milestone/ag_news/report.json) | Qwen → output edit, macro F1 | 42.69 → **63.07** | Fixed 59 predictions and broke 10 on 256 articles |
| [BoolQ](docs/RESULTS.md) | LFM3 → internal edit, A/B accuracy | 57.0 → **71.6** | Direct Yes/No improved only 413 → 414 of 512 |
| [Urgency](docs/RESULTS.md) | LFM3 → protected edit, accuracy | 53.1 → **78.1** | Synthetic phrases. Sentiment accuracy fell 1.6 points |
| [Firefox triage](docs/LLML_QWEN_TRIAGE.md) | Qwen → internal edit, routing macro F1 | 51.4 → **56.4** | 2025 split. Validation selected no priority edit |
| [Django test selection](results/repo_memory/README.md) | Neural memory with 200 → 561 fixes | 114 → **130** of 229 | Ridge scored 138. Reference fix paths were available |
| [SymPy test selection](results/memlet_replay/README.md) | Qwen full menu → rule shortlist | 21 → **43** of 77 | The same restriction hurt the stronger model |
| [ARC pilot](docs/ARC_WRITER.md) | Fixed convolution → flexible programs | 3 → **12** of 12 | Public training tasks. Four programs needed no weights |
| [Hard Sudoku](docs/NCM_TASK_TRANSFER.md) | One → two authored channels | 538 → **1,709** of 2,000 | Classical search solved all 2,000 |
| [Streaming state machines](examples/llml_stream_lab.py) | Compiled network vs interpreter | **9,841/9,841** matches | Checks execution of supplied rules |

### Online adaptation · Does the model recover?

![Two-speed memory versus fast ridge. Overall 123 versus 115 correct of 224. Shifted policy 25 versus 35 of 40.](docs/figures/policy-shift.svg)

On real Firefox tickets with simulated routing rules, two-speed memory led overall. Fast ridge got **10 more of the 40 changed-policy decisions right**. The shifted subset belongs to the overall replay. The strongest ridge setting overall scored 116/224. [Full comparison](results/two_speed_memory/README.md)

In a separate [96-ticket synthetic replay](results/online_routing/README.md), the active classifier got 8/16 fresh decisions right, local Qwen's proposed program got 10, and numerical fitting got 12. The system promoted the numerical update. Both adaptive runs finished at **68/96**, versus **56/96** frozen. The writer added no accuracy in this trial.

### Where the gains stopped

| Test | Outcome |
|---|---|
| [20 Newsgroups](notebooks/should_i_edit_20_newsgroups.ipynb) | On 256 reserved posts, four-shot got 80 right, zero-shot 61 and the edit 22. |
| [Transfer to RTE](docs/RTE_TRANSFER.md) | After combining BoolQ and sentiment edits, questions correct under both letter mappings fell from 96 to 30 of 277. |
| [XSum](examples/xsum_rank_one.py) | 159/160 summaries changed. Mean ROUGE-L rose 0.03 points with a paired interval spanning zero. |
| [Policy correction](results/memlet_policy/README.md) | The old rule blocked five proposed corrections. Only 1/15 affected decisions was correct. |

[Browse the full catalog](docs/EXPERIMENT_CATALOG.md) for composition, transfer, block replacement, generation, ARC, schema prompts and memory experiments.

## Research directions

| Direction | Why pursue it | Main risk | First decisive test |
|---|---|---|---|
| **1 · Online adaptation** | A local LLM occasionally writes a small CPU classifier. Fast, inspectable predictions between updates. | Labels arrive late and simple numerical updates may win. | On unseen shifts, beat fast ridge on cumulative errors at equal label budgets. |
| **2 · Benchmark weight edits** | Measure how far small patches go on established tasks with reproducible baselines. | Answer formatting can inflate gains. The full backbone still runs. | On BoolQ, SciQ and ARC-Easy, compare against prompting, calibration, linear probes and LoRA across seeds and answer orders. |

**Priority** — build the [online library](docs/ONLINE_ADAPTATION.md) first. Use the [MoLT task suite](https://github.com/hustvl/MoLT#results) as a separate test of generalization. Its published architecture scores and our supervised edits use different training budgets.

## Run locally

From the repository root with Python 3.12+ and uv, replay the recorded local writer response on CPU. No API key or model download is needed for this replay.

```sh
uv sync
uv run python -m examples.online_routing
```

Expect the numerical challenger to win 12/16. For a new local writer call, see the [CUDA instructions](docs/ONLINE_ADAPTATION.md). For a saved Qwen edit, start with the [SMS notebook](notebooks/sms_saved_edit.ipynb).

| Path | Contents |
|---|---|
| [weight_space/](weight_space/) | Python library for edits, standalone networks and online adaptation |
| [examples/](examples/) · [notebooks/](notebooks/) | Experiment runners and interactive walkthroughs |
| [results/](results/README.md) | Run reports, predictions and saved programs |
| [docs/](docs/EXPERIMENT_CATALOG.md) | Experiment catalog, [methods](docs/METHOD.md), [replication](docs/REPLICATION.md) and [related work](docs/RELATED_WORK.md) |
| [tests/](tests/) · [scripts/](scripts/) | Library checks, evidence verification and figure generation |

```sh
uv run python -m unittest discover -s tests
uv run python scripts/verify_evidence.py
uv run python scripts/readme_figures.py
```

The evidence verifier covers the original frozen snapshot. The figures use the saved SMS and Firefox reports.
