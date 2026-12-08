# Weight-space programming milestone 1

Bring a small labeled text dataset and ask two questions. Can a writer give a standalone CPU classifier useful weights? Can fitting a few answer rows improve an existing language model on the same decisions? The development split chooses a strategy. The test split measures that choice and shows which examples changed.

## Try a saved child immediately

From the repository root, install the package in your Python environment with `python -m pip install -e .`, or use `uv sync` in the project's CUDA environment. Then run:

```python
from weight_space import WrittenChild

child = WrittenChild.load("results/library_milestone/sms/child.json")
message = "Claim your free cash prize"
print(child.predict(message))
print(child.explain(message))
```

The JSON file contains the ordered labels, named input features, numeric weights and authorship. The score for a label is the sum of its active feature weights and bias. The writer and the training data are unnecessary at inference.

## Run your own comparison

Create a directory with `train.jsonl`, `dev.jsonl` and `test.jsonl`. Each line contains a string `text` and `label`. Give each split distinct texts. The example below is one record.

```json
{"text":"Claim your free cash prize","label":"spam"}
```

To get a new child from a frontier LLM, run the following command. It prints a prompt with the label order, feature contract and numeric matrix shape. Give that prompt to the writer and paste its JSON reply. The command validates the matrix before saving. For an existing model client, pass `--writer your_module:generate_json`, where the function accepts a single prompt and returns JSON text or a dictionary. Optional `--examples path/to/train.jsonl` includes those examples in the prompt sent to your writer.

```powershell
python -m weight_space.author my_child.json --task "Identify spam in SMS messages" --labels ham spam --origin "my writer model and version"
weight-space my_data my_child.json my_run
```

To include the LLM edit, supply a local instruction checkpoint and its identifier. The general runner currently supports dense, Hugging Face causal LMs with a linear output head, a chat template and distinct one-token answer letters. Qwen2.5-1.5B-Instruct is the verified model. Input text is capped at 384 model tokens for this comparison.

```powershell
weight-space my_data my_child.json my_run_with_llm --model artifacts/qwen2.5-1.5b-instruct --device cuda --checkpoint Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306
```

The child candidates are the literal writer weights, ridge fits from zero or from the writer prior at two penalties, and a regularized softmax fit from either starting point. The LLM candidates are the original model and supervised ridge corrections at three strengths. Every LLM development score comes from its installed weights. Selection maximizes development macro F1 with ties resolved by candidate order. The report includes the selected strategy overall and within each family. It also records held-out decisions, errors and confusion matrices for the children, original LLM and best development-selected edit. Rows in each confusion matrix are gold labels, columns are predictions, and indices follow the report's label list. Supply a separate output directory to keep each run.

## Use the components in Python

`WrittenChild.from_writer(task, labels, writer, origin=...)` accepts a callback to a model of your choice. `child.fit(records, solver=..., use_prior=..., penalty=...)` returns a new child. A custom solver takes a feature matrix, a target matrix, numeric prior weights and a penalty and returns feature-by-label weights. `read_jsonl` streams input records, while small-data fitting materializes the selected training sample. `select_strategy` accepts predictions from additional candidates and uses the same development criterion.

For the LLM path, start the notebook in the repository root or one of its subdirectories. Run the setup cell once per kernel. The saved SMS edit was fitted on the FP16 Qwen checkpoint, so load that precision on either device. [Runnable notebook](../notebooks/sms_saved_edit.ipynb)

```python
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from weight_space import AnswerEdit, capture_choices, classification_prompt

cwd = Path.cwd()
root = next(p for p in (cwd, *cwd.parents) if (p / "results/library_milestone/sms/report.json").is_file())
checkpoint_dir = root / "artifacts/qwen2.5-1.5b-instruct"
tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True, padding_side="left")
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
device = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(
    checkpoint_dir, local_files_only=True, dtype=torch.float16
).to(device).eval()

run = root / "results/library_milestone/sms"
report = json.loads((run / "report.json").read_text())
edit = AnswerEdit.load(run / "edit.safetensors")
settings = report["audit"]
```

Change the messages and rerun this cell to compare the original model with the edited model.

```python
messages = ["We can double your money", "Claim your free cash prize"]
labels = report["labels"]
prompts = [classification_prompt(tokenizer, labels, message) for message in messages]
_, before = capture_choices(model, tokenizer, prompts, edit.token_ids)
with edit.installed(model, checkpoint=settings["checkpoint"], strength=settings["strength"]):
    _, after = capture_choices(model, tokenizer, prompts, edit.token_ids)

for message, a, b in zip(messages, before.argmax(1), after.argmax(1)):
    print(f"{message!r}: original={labels[a]}, edited={labels[b]}")
```

Installation clones the output head, writes the selected rows and restores the original head on context exit, including exceptions. Tied token embeddings keep their original weights. The edit file records the ordered token IDs, a digest of the source rows, checkpoint identifier and numeric delta. `edit.explain(hidden, logits, strength)` decomposes one captured answer decision into original logits and predicted changes. FP16 rounding can move a close decision, so the runner records a live-forward agreement count and uses the installed model for scores.

For layer experiments, `LowRankMap(x, y, rank=..., penalty=...)` fits a transform from paired activation matrices, and `replace_layers(layers, start, replacements)` installs modules for a scoped evaluation. The existing whole-block runners use these same primitives. Candidate layer selection and tokenizer alignment remain experiment-specific.

## Reproduce the two external studies

Install PyArrow for the data preparation step (`uv pip install pyarrow==26.0.0`). Then fetch the named sources, prepare splits, and run the two paths as above. For CPU-only child comparisons, omit the model arguments.

```powershell
python -m examples.prepare_strategy_data sms --fetch
python -m examples.prepare_strategy_data ag_news --fetch
weight-space artifacts/library_demo/splits/sms examples/strategies/sms.json my_sms_run
weight-space artifacts/library_demo/splits/ag_news examples/strategies/ag_news.json my_news_run
```

Each study used 64 training, 32 development and 256 test records, with equal counts per class. AG News uses its official train/test boundary with development drawn from training. SMS uses a seeded partition of the deduplicated collection. The balanced SMS sample gives spam more weight than it would have in the original population. The two checked-in proposals were authored directly by the Codex assistant from the task definitions before scoring. A separate provider API was unnecessary for these runs. [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) · [Pinned AG News snapshot](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4)

| Held-out macro F1 | Written child | Prompted Qwen | Best edit selected on development | Overall development choice |
|---|---:|---:|---:|---|
| SMS spam detection | .808 | .474 | .926 | Written child (.808) |
| AG News topic | .530 | .427 | .631 | Edited Qwen (.631) |

The SMS edit corrected 117 previously wrong answers and broke 12 previously correct ones, taking the correct count from 132 to 237. On AG News it corrected 59 and broke 10, raising the count from 112 to 161. These gains concern the specified answer-letter prompt, data budgets and label mapping. The development winner missed the stronger SMS result on test. Live test decisions agreed with floating-point replay on 255/256 SMS and 256/256 news records. Relative gains against other prompts, label mappings and full-data training remain open. [SMS decisions](../results/library_milestone/sms/report.json) · [AG News decisions](../results/library_milestone/ag_news/report.json)

## Why these operations are in the library

| Prior evidence | Operation it motivates |
|---|---|
| Parent-written Firefox weights helped at small label budgets. The acceptance test reproduces a historical 64-label fit and its later routing predictions. | Direct numerical authorship, a zero-prior comparator, correction fitting and CPU export |
| The combined Liquid edit improved passage QA and sentiment, with sensitivity to answer mapping and prompt format. | Scoped writes, strength selection and an intact-model comparison |
| Donor readouts and layer replacements sometimes lost to one-model baselines. Native compression alone damaged routing. | Paired activation maps, reversible layer replacement and evaluation against simple controls |
| XSum edits changed most summaries with little average ROUGE gain. Authored Sudoku channels combined successfully. | Preserve negative results and keep task-specific metrics and authored programs available alongside classification |

The full experiment history, measurements and failure cases remain available as research evidence. The unified milestone runner handles labeled text classification. The summarization, Sudoku and transplant studies retain their dedicated runners. [Research manuscript](LLML_PAPER_DRAFT.md) · [Evidence record](LLML_EVIDENCE.md)
