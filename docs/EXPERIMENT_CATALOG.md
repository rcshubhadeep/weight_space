# Experiment catalog

[Research overview](../README.md) · [SMS controls](../results/sms_controls/README.md) · [Two-speed memory](../results/two_speed_memory/README.md) · [Online replay](../results/online_routing/README.md)

Can a model write a smaller network that works on its own? Can a small, removable weight edit make a frozen language model better at a task than a good prompt? This project builds a Python library for both questions. We give the original and modified models the same held-out inputs, record what each fixes or breaks, and save the weights so others can switch them on, take them apart, and run the comparison themselves.

## Index

1. [Run a demo](#run-a-demo)
2. [Early edits, preservation and composition](#early-edits-preservation-and-composition)
3. [Standalone children and language-model probes](#standalone-children-and-language-model-probes)
4. [Neural programs, streaming and channels](#neural-programs-streaming-and-channels)
5. [Firefox triage, bridges and block transplants](#firefox-triage-bridges-and-block-transplants)
6. [Library trials on text classification](#library-trials-on-text-classification)
7. [Generation and constraint solving](#generation-and-constraint-solving)
8. [Parent-written ARC children](#parent-written-arc-children)
9. [Database schema experiment](#database-schema-experiment)
10. [Executable repository memory](#executable-repository-memory)
11. [Learning a changing team policy](#learning-a-changing-team-policy)
12. [Reproduction and ongoing research](#reproduction-and-ongoing-research)

## Run a demo

From the repository root, install the project with `uv sync`. The ARC example below runs on CPU using the saved weights. Color 7 moves down one row, although the pilot's worked examples used only colors 1 and 2.

```python
from weight_space import GridChild

child = GridChild.load("results/arc_child/child.safetensors")
print(child.predict([[0, 7, 0], [0, 0, 0], [0, 0, 0]]))
# [[0, 0, 0], [0, 7, 0], [0, 0, 0]]
```

For language models, start with the [frozen Qwen walkthrough](../notebooks/frozen_model_edits.ipynb) or the [few-shot versus edit notebook](../notebooks/should_i_edit_20_newsgroups.ipynb). The [library quickstart](LIBRARY_QUICKSTART.md) covers model downloads, data preparation, fitting, and single-file save/load. The [debug notebook](../notebooks/llml_02_explain_debug.ipynb) traces a small program one input at a time.

## Early edits, preservation and composition

| Experiment | What happened and where it stopped working | Run or inspect |
|---|---|---|
| Hand repair of a paddle policy | One edit repaired both deliberately broken cases and preserved the other two. Four examples establish mechanics. | [Runner](../examples/paddle_repair.py) |
| Spurious feature removal | Accuracy moved from 87.48% to 87.58%. Two of ten random directions did better. | [Runner](../examples/spurious_feature.py) |
| LFM3 synthetic urgency | Novel-phrase accuracy rose from 53.1% to 78.1%. Protected sentiment fell from 100% to 98.4%. Removal restored the original matrix. | [Runner](../examples/lfm_weight_edit.py) |
| BoolQ | Accuracy across both answer-letter mappings rose from 57.0% to 71.6% on 3,270 questions. The direct Yes/No probe gained only one answer in 512. | [Runner](../examples/lfm_boolq_benchmark.py) |
| Document field extraction | Disambiguation on 299 cases from unseen document types rose from 79.8% to 82.9%. A random control rivaled the fitted patch on familiar types. | [Runner](../examples/lfm_extraction_benchmark.py) |
| Deletion masks | Two of 18 independently successful pairs failed when their disjoint masks were combined. | [Runner](../examples/deletion_composition.py) |
| Protecting two LFM edits | Mutual projection preserved all 160 fitted anchor choices. Only 207/320 held-out choices met the tested margin guarantee. | [Runner](../examples/lfm_patch_composition.py) |
| Strength interval proof | Captured tensors certified 280/320 choices across the full strength interval under the idealized suffix calculation. Rounded generation lies outside the guarantee. | [Derivation and executable checks](METHOD.md) |
| SST-2 parent edit | The fixed-letter edit fixed 53 decisions and broke 28 on 872 reviews. Answer wording and scalar calibration affect the interpretation. | [Runner](../examples/lfm_sst2_edit.py) |
| One edit for BoolQ and SST-2 | Calibration yielded 525 extra correct QA prompt decisions and 18 extra correct reviews. The full-strength sum hurt sentiment. | [Experiment](BOOLQ_SST2_COMPOSITION.md) |
| Transfer to GLUE RTE | On 277 new entailment questions the frozen combined patch reduced correct decisions under both letter mappings from 96 to 30. Yes/No moved from 224 to 223. | [Runner](../examples/lfm_rte_transfer.py) · [Scores](../results/2026-11-25/rte_transfer.json) |

![Validation accuracy for the original, specialist and combined patches](figures/composition-validation.png)

## Standalone children and language-model probes

| Experiment | Observation and boundary | Run or inspect |
|---|---|---|
| Family distillation and routing | Sentiment child accuracy was 99.0% on familiar phrases in new templates and 42.2% on unfamiliar phrases. Teacher fallback still missed unfamiliar inputs. | [Runner](../examples/family.py) |
| Embedding-table children | Standalone urgency gained six correct over overlap on 128 messages. Sentiment got 64/128. Additive scores ignored word order. | [Runner](../examples/embedding_children.py) |
| Inherited convolution and LP readout | Fit 36/36, transferred 23/64. Permuting vocabulary features transferred 28/64. | [Runner](../examples/convolution_child.py) |
| Crossed adjective/frame audit | Keeping adjectives and changing frames gave 5/36. Keeping frames and changing adjectives gave 46/64. | [Runner](../examples/convolution_child_audit.py) |
| Manually factored role and sentiment | Role-by-sentiment products gave 64/64 on the service suite. Negation broke the adjacency rule. | [Runner](../examples/factored_child.py) |
| Recovering reversal factors | Eighteen reversal pairs recovered a rank-one interaction. Reused service cases reached 64/64, food 48/72 and negation 12/64. | [Runner and proof](REVERSAL_RECOVERY.md) |
| Frozen role probes | Among 72 conflicting cases the experienced-sentiment probe got 57 right and the expected-sentiment probe 38. Pooled embeddings got 36 each. | [Runner](../examples/role_probe.py) |
| SST-2 standalone benchmark | Calibrated lexical and embedding channels reached 717/872. This method used labeled fitting data and a threshold. | [Experiment](SST2.md) |
| Finite multi-token receipts | Thirteen output rows reproduced all four fitted receipts including EOS and preserved all 12 specified control positions. | [Runner](../examples/protocol_compiler.py) |
| Receipt generalization | New wording alone gave 2/12 exact. New counts alone gave 8/20. Changing both gave 9/60. | [Runner](../examples/protocol_generalization.py) |

## Neural programs, streaming and channels

| Experiment | Observation and boundary | Run or inspect |
|---|---|---|
| Compile beacon and quote state machines | A declared transition table compiled to a recurrent ReLU network. The interpreter and state trace provide input-by-input checks. The alphabet and transition semantics come from the author. | [Lab](../notebooks/llml_01.ipynb) · [Compiler](../examples/llml_state_lab.py) |
| Chunked streaming and debugging | Matched the interpreter on 9,841 streams. The real-data scanner found 117/872 reviews with an unquoted literal “film”. This tests record handling and literal matching. | [Runner](../examples/llml_stream_lab.py) |
| Contrast channel for sentiment | Reweighting the trailing clause moved 717 to 719 correct on 872 reviews. Both fixes and new errors occurred. | [Runner](../examples/llml_review_contrast.py) |
| Written pretrained channels | A shared channel raised correct counts from 69 to 79 on QA and 56 to 61 on sentiment in the recorded samples. Selecting channels by task changed the trade-off. | [Runner](../examples/llml_written_channels.py) · [Evidence](../results/llml_written_channels.json) |
| Shifted memos and experience reports | On 128 decisions the frozen fitted patch scored 80 against 96 intact. Writer-only and mixed arms were also evaluated. The original prompting advantage failed to transfer. | [Protocol](LLML_SHIFT_PROTOCOL.md) · [Runner](../examples/llml_shift_study.py) |
| Source-format replay | Reusing source instructions on the same shifted cases moved intact to 72 and fitted to 81. This was a post hoc prompt diagnostic. | [Run record](../results/llml_shift_source_format.json) |
| Temporal ordering and deadlines | Internal bridge plus date channel got zero complete ordering pairs and three deadline pairs. The standalone parser got nine deadline pairs. | [Runner](../examples/llml_temporal.py) |
| Explicit event/date binding | On 16 new paired passages, explicit binding got all 16 pairs on each question type, two more than the parser. Both measures reuse the same binding. | [Protocol](LLML_TEMPORAL.md) |

## Firefox triage, bridges and block transplants

| Experiment | Observation and boundary | Run or inspect |
|---|---|---|
| Written routing child | A numeric prior over named domain features gave .694 routing macro F1 with 16 labels versus .468 from zero. The authored component assignments encode knowledge. | [Runner](../examples/triage_children.py) |
| Liquid prompting and fitted readouts | Direct routing scored .395 on the 2025 comparison. Ridge scored .364. Priority AUROC rose from .503 to .648 using the ridge readout. | [Liquid baseline](../examples/triage_liquid.py) · [Readout runner](../examples/triage_stage2.py) |
| Qwen internal edit and temporal replay | Routing rose from .514 to .564 in 2025 and improved in the later period. Development selected no priority edit. Logistic readout helped priority separately. | [Results and sample budgets](LLML_QWEN_TRIAGE.md) |
| Priority cutoff and fixed queue | In 100 review slots the child caught 62–79 high-priority reports depending on ties. Qwen logistic caught 67 and raw Qwen 43–44. | [Calibration](../examples/triage_priority_cutoff.py) · [Queue audit](../results/triage_children/review_capacity_2026.json) |
| Replace four Liquid blocks | Intact loss 3.301, skip 4.603, rank-32 bridge 3.694 on 4,096 positions. Repair recovered part of the missing computation. | [Runner](../examples/llml_block_bridge.py) |
| Matched repair across three backbones | Recovered 17.6%, 65.5% and 27.4% of the loss gap for Qwen, Liquid and SmolLM2. Constant offsets alone recovered 13.5%, 43.2% and 8.0%. | [Runner](../examples/bridge_replication.py) |
| Qwen-to-Liquid routing | On 549 titles the bridge fixed 129 and broke 33. Macro F1 was .603 versus .419 for Liquid and .600 for a simple blend. | [Runner](../examples/triage_transfer.py) |
| SmolLM2 donor replication | On 610 titles SmolLM2-to-Liquid reached .605 versus .378 for blending and .530 for the supervised Liquid readout. | [Paired evidence](../results/triage_children/donor_replication_summary.json) |
| Standalone donor controls | On 634 other titles, Qwen alone reached .620 and Liquid correcting itself .608. Both beat the two-backbone alternatives. | [Comparison](../results/triage_children/standalone_2021_summary.json) |
| Whole-block replacement | On 315 titles both donors added 18 correct over matched adapter controls. Intact Liquid got 128 correct versus 64 and 58 for the transplants. | [Runner](../examples/block_transplant.py) |
| Native-block and alignment controls | Compressing Liquid's own entry and exit reduced 128 correct to 60. Actual donor states improved SmolLM2 macro F1 from .127 to .195. Qwen moved from .153 to .156. | [Runner](../examples/block_alignment.py) · [Analysis](LLML_PAPER_DRAFT.md) |

![Routing scores with native and transplanted blocks](figures/llml-native-block-control.png)

## Library trials on text classification

| Experiment | Observation and boundary | Run or inspect |
|---|---|---|
| SMS spam | On 256 balanced test messages, Qwen's fitted answer edit raised macro F1 from .474 to .926. Development chose the written child instead, which scored .808. | [Saved edit demo](../notebooks/sms_saved_edit.ipynb) |
| AG News | The edit fixed 59 and broke 10 of 256 classifications. Macro F1 rose from .427 to .631 and the authored child scored .530. | [Frozen model walkthrough](../notebooks/frozen_model_edits.ipynb) |
| SMS weights-only neural head | Four directly written tensors reached .721 macro F1. Random initialization averaged .405, AdamW .728 and logistic regression .790. The writer saw 24 labeled vectors. | [Runner](../examples/weights_only_sms.py) |
| Literal 20 Newsgroups names | On 2,300 posts the edit fell from 578 to 282 correct. All edited predictions went to the three shortest token sequences. | [Diagnostic notebook](../notebooks/frozen_model_edits_2.ipynb) |
| Length-normalized scoring | On 200 balanced development posts normalization raised edited class coverage from 3 to 11 and reduced correct decisions from 25 to 18. | [Notebook and embedded chart](../notebooks/frozen_model_edits_2.ipynb) |
| Should I edit Qwen? | On 256 reserved posts, four-shot prompting got 80 correct, intact zero-shot 61 and the saved edit 22. Few-shot and edited inference both took about 296 ms/post on the recorded machine. | [Executed comparison](../notebooks/should_i_edit_20_newsgroups.ipynb) |

![Class counts from the 2,300-post evaluation](../results/20_newsgroups/prediction_counts.svg)

## Generation and constraint solving

| Experiment | Observation and boundary | Run or inspect |
|---|---|---|
| XSum generation | The fitted readout changed 159/160 summaries. Its mean ROUGE-L gain over prompted Qwen was 0.03 points, with a paired interval spanning zero. | [Runner](../examples/xsum_rank_one.py) |
| Single-file generation edit replay | Fit on 32 articles, selected strength on 16 and reloaded on 48 fresh articles. All summaries changed. ROUGE-L moved from 20.82 to 20.72. | [Runner](../examples/xsum_weight_edit.py) |
| Hard Sudoku | Adding a second authored channel raised complete solves from 538 to 1,709 of 2,000. Classical search solved every board. | [Runner](../examples/ncm_sudoku.py) · [Protocol](NCM_TASK_TRANSFER.md) |

## Parent-written ARC children

The parent saw worked grid pairs and supplied numeric convolution weights. At prediction time the same 1,020-parameter CPU network receives only a grid. The first hand-selected downward-shift puzzle gave **2/2 test grids** for both parent and written child, **1/2** for a fitted child and **0/2** for zero weights. Those two grids came from one puzzle. [Run the pilot](../results/arc_child/README.md)

For the larger run we froze the selection rule before viewing the worked examples. Among 261 public training puzzles eligible by training-grid shape after excluding the pilot, take the 12 with the fewest training input cells, breaking ties by ID. The parent was Codex in one interactive session, with Python allowed to construct direct grids and expand sparse numeric weights. Children were frozen before the test inputs were used. One attempt per arm, exact whole-task scoring. Public puzzles can be familiar to a pretrained parent, and the small-grid selection limits generalization. [Protocol](../results/arc_cohort/protocol.txt) · [Frozen IDs and hashes](../results/arc_cohort/manifest.json)

| Outcome on the same 12 tasks | Count |
|---|---:|
| Parent solved directly | 12/12 |
| Written child solved all test grids | 3/12 |
| Written child solved, given a direct parent solve | 3/12 (25%) |
| Written child matched every worked example **and** all test grids | 2/12 |

| Puzzle | Parent's inferred transformation | Worked pairs matched by child | Child test exact |
|---|---|---:|---|
| 6150a2bd | Rotate 180 degrees | 0/2 | No |
| e9afcf9a | Alternate the two row colors | 0/2 | No |
| 5582e5ca | Fill with the most frequent color | 0/3 | No |
| d037b0a7 | Extend colors downward | 0/3 | No |
| 0d3d703e | Substitute colors | 4/4 | Yes |
| 25d8a9c8 | Mark uniform rows | 1/4 | Yes |
| 3c9b0459 | Rotate 180 degrees | 0/4 | No |
| 74dd1130 | Transpose | 0/4 | No |
| 9565186b | Keep the modal color and gray the others | 0/4 | No |
| a85d4709 | Map a marker's column to a row color | 2/4 | No |
| ed36ccf7 | Rotate 90 degrees counterclockwise | 0/4 | No |
| d511f180 | Swap two colors | 3/3 | Yes |

The two consistent children implement color substitutions. The uniform-row child passed its single test grid despite missing three demonstrations. A single 3×3 convolution can see a cell's immediate neighborhood. Some transformations require information beyond it. Failed written attempts on these instances do not prove architectural impossibility for each instance. [Per-grid predictions](../results/arc_cohort/report.json) · [Replay program](../examples/arc_cohort.py)

### LLM-written architectures

The repository now calls a writer model itself, through OpenRouter or any OpenAI-compatible endpoint. Put `OPENROUTER_API_KEY` in `.env` and run `python -m weight_space.arc`. The writer picks primitives (rotations, tiling, global and row features, sparse convolutions) and writes every weight from the worked pairs. It may revise after seeing results on those pairs only. Each run compares the written network with gradient descent on the same architecture, a generic conv net, and the writer's own direct answer. In a hand-written pilot on the same 12 tasks, written programs solved 12/12. Gradient descent on the written architectures solved 8.3 on average, and a generic conv net solved 1. Four of those programs need no weights. [Setup, library use and caveats](ARC_WRITER.md)

To replay the cohort, download the [official source archive](https://codeload.github.com/fchollet/ARC-AGI/zip/refs/heads/master) to `artifacts/arc_agi/source.zip` and run `python -m examples.arc_cohort`. The runner checks every selected puzzle against its frozen content hash and verifies that each numeric writer file reconstructs its saved child.

## Database schema experiment

The next objective asks whether a portable weight file can carry database-specific knowledge. We started by measuring how much a schema in the prompt helps frozen Qwen2.5-1.5B-Instruct. On six authored practice questions across two real Spider SQLite databases, Qwen returned the right rows **0/6 without the schema and 4/6 with it**. Both databases contributed two schema-prompt successes. An incorrect column qualification and an invented plural table name caused the other two queries to fail. This is a prompt feasibility check on authored questions. Schema adapters and held-out human-written questions are pending. [Generated SQL and results](../results/spider_schema_baseline/report.json) · [Runner](../examples/spider_schema_baseline.py)

To reproduce, download [concert_singer](https://huggingface.co/datasets/target-benchmark/spider-corpus/blob/main/validation_database/concert_singer/concert_singer.sqlite) and [pets_1](https://huggingface.co/datasets/target-benchmark/spider-corpus/blob/main/validation_database/pets_1/pets_1.sqlite) into `artifacts/spider/`, use the local Qwen snapshot from the [quickstart](LIBRARY_QUICKSTART.md), and run `python -m examples.spider_schema_baseline`.

## Executable repository memory

Which test package should an agent try first after changing Django? We compiled earlier issue excerpts, changed source paths and regression outcomes into a 1.63 MB CPU network. On 229 later SWE-bench issues we credited any package containing an identified fail-to-pass test. The source paths come from reference fixes. This replay measures one agent decision, with actual test execution and end-to-end repair still open.

| Method | First choice hit | Any of three hit |
|---|---:|---:|
| Most frequent packages | 29 | 50 |
| Four nearest historical fixes, by vote | 127 | 165 |
| Neural memory, 200 fixes | 114 | 136 |
| Neural memory, 561 fixes | 130 | 172 |
| Ridge on the same features | **138** | **177** |

The larger memory fixed 29 earlier misses and broke 13. Running it directly took 151 ms total for 229 shortlists. Qwen generated the correct package name 16 times given four historical fixes and 12 times given three neural suggestions. Input tokens fell from 140,496 to 42,050. Delegating the selection directly to the local ranker gave better coverage in this replay. [CPU demo, evaluation and caveats](../results/repo_memory/README.md) · [Memory implementation](../weight_space/memory.py) · [Recorded decisions](../results/repo_memory/report.json)

### Issue-only routing before a patch exists

On SymPy and scikit-learn, a three-package menu from literal name matching and historical frequency helped local Qwen choose which package's tests a contributor would edit. The same restriction hurt Claude Opus 5.5. A neural shortlist hid every correct option in 56 of the 57 cases where Opus lost a previously correct answer.

| Menu | Qwen · SymPy | Qwen · scikit-learn | Opus · SymPy | Opus · scikit-learn |
|---|---:|---:|---:|---:|
| All previously observed packages | 21/77 | 27/46 | **66/77** | **41/46** |
| Rule shortlist | **43/77** | **30/46** | 51/77 | 28/46 |
| Neural shortlist | 27/77 | 17/46 | 36/77 | 17/46 |

The standalone neural ranker also lost to the selected simple rule on both repositories. [Experiment 02 report, chart and CPU demo](../results/memlet_replay/README.md) · [Replay protocol](MEMLET_EXPERIMENTS.md) · [DecisionMemory](../weight_space/decision_memory.py)

## Learning a changing team policy

We paired 240 public Firefox titles with simulated deployment-specific routing decisions. A 3,520-byte Memlet using a shared Qwen encoder scored 110/144 future decisions, compared with 77 for the old hashed network and 115 for ridge fitted per deployment. After one rule changed, the Memlet got just 1/15 affected decisions right. Five proposed corrections were blocked solely by checks enforcing the old rule. The offline gate failed and no paid calls were made.

[Experiment 03 report and chart](../results/memlet_policy/README.md) · [Protocol](MEMLET_POLICY.md) · [PolicyMemlet](../weight_space/policy_memory.py) · [Correction audit](../results/memlet_policy/audit.json)

## Reproduction and ongoing research

- [Environment, checkpoints and frozen-run commands](REPLICATION.md) · [historical result manifests](../results/README.md)
- [Library design and terminology](LLML_API_01.md) · [methods and derivations](METHOD.md)
- [Research manuscript](LLML_PAPER_DRAFT.md) · [evidence index](LLML_EVIDENCE.md) · [related work](RELATED_WORK.md)

Run `python -m unittest discover -s tests -v` for library checks and `python scripts/verify_evidence.py` for the original frozen snapshot. Several reports reuse datasets or prompts. Treat those runs as diagnostics or controls where indicated.
