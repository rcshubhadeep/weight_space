# Executable memory for Django test selection

A coding agent has a proposed change and needs a quick first test. Given the issue and changed production paths, can it select a package containing a regression test that failed before the patch and passed after it? An agent can use the returned names as test-runner arguments.

## Try the saved memory

From the repository root with the project installed, run this on CPU. The file contains the action vocabulary and a two-layer network. Feature hashing uses only the Python standard library and PyTorch. The original issue archive and Qwen are unnecessary for recall.

```python
from weight_space import ActionMemory

memory = ActionMemory.load("results/repo_memory/memory_561.safetensors")
print(memory.recall("Migration dependencies are ordered incorrectly",
                    "django/db/migrations/graph.py"))
```

To compile another history, pass triples of issue text, context and one or more successful actions to `ActionMemory.from_history(records)`. Call `memory.save(path)` to persist the result. The experiment rebuilds each snapshot with a shared package vocabulary so its two classifiers have identical dimensions. The first snapshot therefore knows the package names available in the full history. Training uses past outcomes and backpropagation. Each snapshot fits from scratch.

## Data and grading

Use the [pinned SWE-bench Parquet](https://huggingface.co/datasets/princeton-nlp/SWE-bench/resolve/e48e2bd1e9fecd5bbd641e9414ac59da9f2e69f6/data/test-00000-of-00001.parquet). This is a custom chronological replay within a published split. The original benchmark evaluates software repair. Here the unit is an issue and the outcome is test-package selection.

- Sort 850 Django cases by creation time and ID. The first 600 yield 561 usable history cases, ending November 4, 2021. The remaining 250 yield 229 evaluation cases from November 14, 2021 through July 17, 2023. Drop empty or repeated normalized excerpts and cases without a parseable failure package.
- Use the first 420 normalized issue characters and up to six Django source paths from the reference patch. This assumes a proposed fix exists. Accuracy with imperfect agent-generated patches is open. Issue timestamps approximate availability of prior fixes.
- Extract package names from the parenthesized dotted identifiers in FAIL_TO_PASS. Count a hit when any chosen name matches any extracted package. Seven evaluation cases have only unseen packages. Some tests were added with the fix. This measures targeting on historical labels, with no claim about actual tests run, runtime saved, or complete regression coverage.
- Rank actions using 2,048 hashed unigram and bigram slots each for text and file paths. Normalize each channel independently. Compare four-neighbor voting, ridge, and a 96-hidden-unit ReLU network. The neural objective distributes target mass uniformly over the matching packages. The artifact carries no raw examples.
- The frozen Qwen2.5-1.5B-Instruct model generates up to ten tokens after a tests/ prefix. Score the first directory identifier, counting empty answers as misses. Measure unpadded prompt tokens and synchronized batch inference time including decoding, excluding model load, feature lookup and prompt assembly. Timing is one local pass, batch size six.
- The initial comparison used plain Qwen, four historical examples and three memory suggestions. After seeing poor free generation we added a full historical catalog, matched ridge and neighbor hints, and a constrained three-way selection diagnostic. These follow-ups reuse the evaluation issues. The early findings are exploratory.

## What the agent received

| Qwen input | Correct first package / 229 | Total prompt tokens |
|---|---:|---:|
| Issue and paths | 3 | 38,318 |
| Four retrieved examples | 16 | 140,496 |
| Three neural suggestions | 12 | 42,050 |
| Three ridge suggestions | 15 | 42,100 |
| Three neighbor suggestions | 10 | 42,201 |
| Full historical package catalog | 5 | 127,857 |

With neural suggestions, Qwen generated one of the three supplied names only 88 times. In an exploratory follow-up we restricted the answer to A/B/C in rank order. With neural suggestions Qwen selected a relevant package 124 times using 39,670 input tokens. Ridge suggestions gave 125 and neighbor suggestions 119. All three direct rankers outscored the corresponding Qwen selections (130, 138 and 127). The constrained prompt differs from the free generation prompt. Qwen selected the first neural candidate 156 times, so this comparison also reflects ordering effects. [Constrained predictions](constrained.json)

The 561-fix neural network selected a relevant package in its first three on 172 cases. Local execution used no LLM tokens. On this machine the full batch of CPU lookups including feature extraction took 151 ms. The network is an ordinary supervised MLP with hashed inputs. The evidence supports delegating this recurring choice locally, with ridge the best measured ranker. Live agent cost, frontier performance and continual updates remain unmeasured.

## Reproduce

Install the project with PyArrow and use the local CUDA Qwen snapshot described in the [quickstart](../../docs/LIBRARY_QUICKSTART.md). Place the pinned file at `artifacts/repo_memory/test.parquet`. Run the following from the repository root. The scripts write to this results directory.

```sh
python -m examples.repo_memory
python -m examples.repo_memory_choices
python -m examples.repo_memory_audit
```

The [protocol](protocol.txt) records the original comparison. The [report](report.json) includes case IDs, expected actions, ranked lists and raw generations. The [audit](audit.json) verifies that the saved artifact reproduces every recorded shortlist and counts paired changes.
