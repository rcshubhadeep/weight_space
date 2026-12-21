# Can a learned memory route the next issue?

Experiment 02 · 14 December 2026 · [Protocol](../../docs/MEMLET_EXPERIMENTS.md)

Given only a bug report, choose one package whose tests a contributor will edit. The strongest cheap strategy was to look for a known package name in the issue itself. Requiring a neural shortlist often removed the correct answer before either language model could choose it.

Consider scikit-learn case `scikit-learn__scikit-learn-15535`. The report included an import from `sklearn.metrics.cluster`. With the full package list, Qwen chose the parent `sklearn/metrics` and Opus picked the exact target `sklearn/metrics/cluster`. The simple rule put that target first and both models got it right. The neural menu offered only `sklearn/linear_model`, `sklearn/metrics` and `sklearn/neighbors`. Both chose the parent, which counts as a miss under exact package scoring.

![Breakdown of package selection errors](routing.png)

## Same menus, different consumers

| Model and menu | SymPy hits | Fixed / broke vs catalog | scikit-learn hits | Fixed / broke vs catalog |
|---|---:|---:|---:|---:|
| Qwen 1.5B, catalog | 21/77 | — | 27/46 | — |
| Qwen, rule shortlist | **43/77** | 31 / 9 | **30/46** | 11 / 8 |
| Qwen, Memlet shortlist | 27/77 | 23 / 17 | 17/46 | 3 / 13 |
| Opus 5.5, catalog | **66/77** | — | **41/46** | — |
| Opus, rule shortlist | 51/77 | 3 / 18 | 28/46 | 1 / 14 |
| Opus, Memlet shortlist | 36/77 | 3 / 33 | 17/46 | 0 / 24 |

The rule menu offered a correct answer on 51 SymPy and 30 scikit-learn cases. The neural menu did so on 36 and 19. On SymPy, Opus got every case right when either shortlist included a correct option. Of the 57 previously correct Opus decisions lost to the neural menu across repositories, 56 became impossible under the restricted choices. This diagnoses a candidate selection failure. The effect of offering optional advice with all options still available remains untested.

On scikit-learn the rule menu improved Qwen by only three net decisions. It answered all 30 solvable cases. Qwen picked the first suggestion on 51/77 and 35/46 rule menus, versus 44/77 and 22/46 neural menus. Opus picked the first suggestion on 54/77 and 28/46 rule menus, versus 43/77 and 14/46 neural menus. The two rule menus include frequency padding even when the standalone literal rule would abstain.

## Costs

| Arm across 123 issues | Qwen input tokens | Opus input tokens | Opus output tokens | Opus billed | Per decision |
|---|---:|---:|---:|---:|---:|
| Catalog | 107,421 | 157,739 | 5,573 | $0.742416 | $0.00604 |
| Rule shortlist | 75,707 | 110,108 | 6,268 | $0.565792 | $0.00460 |
| Memlet shortlist | 75,676 | 110,079 | 9,721 | $0.634736 | $0.00516 |

All 369 Opus requests cost **$1.942944** including the 12-call pilot. Twelve invalid outputs counted as misses. No paid retries. The Memlet reduced Opus input by about 30%, but longer completions limited the savings to 14.5%. The catalog cost about $0.11 more over 123 decisions and produced 54 more correct answers. Local Qwen used no paid API calls.

On CPU the neural fitting and scoring step averaged 424 ms per SymPy decision and 311 ms per scikit-learn decision, against 6.6 and 2.7 ms for ridge. These figures exclude shared feature preparation and appending feedback. Exact timing components are saved per row. The networks occupied 1,590,856 and 1,583,956 bytes before replay.

## Direct ranking

| Top-one hits | SymPy / 77 | scikit-learn / 46 |
|---|---:|---:|
| Historical frequency | 10 | 4 |
| Mentioned package, otherwise abstain | 30 | **26** |
| Mentioned package, otherwise frequency | **34** | **26** |
| One nearest issue | 15 | 5 |
| Four-neighbor vote | 17 | 5 |
| Ridge | 19 | 10 |
| Neural Memlet | 16 | 9 |

Development selected the fallback rule for SymPy and the literal rule for scikit-learn. The literal rule answered 53 and 35 cases respectively. Comparing the Memlet directly against the selected rule, it fixed 11 and broke 29 decisions on SymPy, then fixed 2 and broke 19 on scikit-learn. The predeclared independent replication gate failed. Keep dashboard deployment on hold.

## Did a correction help the next related issue?

After every Memlet error, compare the next ten available decisions with and without that one feedback item. Both branches receive all later feedback. Related means the later target set overlaps the corrected package set, determined only during evaluation. The updated branch uses the original chronological replay. The withheld branch refits independently, so changes can include a difference in available classes.

| Repository and relation | Distinct corrections | Distinct later issues | Pairs | Predictions changed | Fixed | Broke |
|---|---:|---:|---:|---:|---:|---:|
| SymPy, related | 27 | 34 | 46 | 0 | 0 | 0 |
| SymPy, unrelated | 60 | 76 | 517 | 9 | 1 | 2 |
| scikit-learn, related | 11 | 14 | 14 | 2 | 0 | 0 |
| scikit-learn, unrelated | 36 | 45 | 314 | 28 | 0 | 3 |

No related miss became a hit. Both branches scored 15/46 on related SymPy pairs and 6/14 on related scikit-learn pairs. The same later issue can appear in several windows. These descriptive counts cannot establish a general lack of learning. Inspect the [SymPy](sympy_locality.json) and [scikit-learn](scikit-learn_locality.json) pairs.

## What was learned?

[DecisionMemory](../../weight_space/decision_memory.py) records outcomes after each prediction. [ActionMemory](../../weight_space/memory.py) fits the weights locally by supervised backpropagation. The LLMs never write or train these weights. Each issue activates hashed words and adjacent word pairs in 2,048 slots. The remaining 2,048 context inputs are zero. The 96-unit ReLU layer predicts a score for every previously observed package. Training uses 60 AdamW steps with a uniform target over the edited packages and the same initial seed at each refit.

Saving the network alone suffices for ranking. Recreating the update procedure requires the history of feature vectors and outcomes. The two files below capture the state just before each replay. The online runs refit after each observation. Neither snapshot includes later feedback.

```python
from weight_space import ActionMemory, DecisionMemory

snapshot = ActionMemory.load("results/memlet_replay/sympy.safetensors")
print(snapshot.recall("Pretty printing mixes up matrix symbols", limit=3))

memory = DecisionMemory()
memory.observe("Matrix shape error", ["sympy/matrices"])
memory.observe("Incorrect LaTeX rendering", ["sympy/printing"])
alternative = memory.fork()
alternative.observe("Printed matrix misaligned", ["sympy/printing/pretty"])
print(alternative.rank("Typesetting a matrix").choices)
```

## Scope and reproducibility

- The [pinned SWE-bench archive](../repo_memory/README.md) supplies public issue text and later edited test-file destinations. A hit means any directory preceding `/tests/` for a changed `test_*.py` file. This can include newly added tests. We did not run a test suite for each issue or measure successful repairs. Natural mentions of paths and package names in issue text remain visible. Predictors never receive patch paths as inputs.
- Sort by creation time and ID within each repository. Cut before deduplication. One history duplicate per repository and one SymPy replay duplicate were dropped, leaving 230/77/77 and 136/46/46 for history, development and replay. Three SymPy and two scikit-learn issues had only unseen targets. Those count as misses. Earlier path diagnostics used the SymPy suffix. Only scikit-learn was reserved for independent replication. Issue dates approximate feedback availability. Pretraining exposure is unknown.
- Local Qwen2.5-1.5B-Instruct revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` scored the allowed next-token letters. Claude Opus 5.5 generated a letter with low reasoning effort and a 512-token cap. Invalid outputs count as misses. Prompts match by SHA-256 across models. Decoding differs, so compare arms within each model. The catalog gives all previously seen packages in lexical order. Each shortlist gives three ranked choices with historical frequency filling missing slots. The issue text stays intact. Menu order and position bias can influence selections. Full history exceeded Qwen's context and the Opus budget.
- [SymPy](sympy.json) and [scikit-learn](scikit-learn.json) contain IDs, targets, evolving catalogs, rankings and timings. [Qwen](qwen.json) and [Opus](opus.json) record predictions, usage and prompt hashes. [Summary](summary.json) aggregates results. Timings are single passes on shared hardware. Qwen timing excludes tokenization and model loading. Opus request times overlap. Dollar amounts cover OpenRouter usage only.
- From the project root with PyArrow, CUDA and the [local Qwen checkpoint](../../docs/LIBRARY_QUICKSTART.md), run the commands below. The report alone works offline from saved JSON files. The Opus runner uses an existing ledger to avoid duplicate billing. Fresh paid runs require an OpenRouter key and a separate empty output location for the ledger. Results can vary across provider calls.

```sh
python -m examples.memlet_preflight
python -m examples.memlet_replay
python -m examples.memlet_replay --locality
python -m examples.memlet_choices
# Paid only when requests are missing. Inspect pilot usage before continuing.
python -m examples.memlet_opus
python -m examples.memlet_opus --continue-run
python -m examples.memlet_report
```
