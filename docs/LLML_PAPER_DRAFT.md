# What transfers when we program model weights?

Working research manuscript · 5 December 2026

**Abstract.** Can a small change to a language model improve two tasks at once? A single calibrated rank-one update to Liquid LFM3-1.7B raised accuracy from 57.0% to 65.0% on passage questions and from 87.4% to 89.4% on movie reviews. An edit to a second model, Qwen2.5-1.5B, improved Firefox bug routing on two time periods, including a fresh sample where macro F1 rose from .541 to .566. We also tested what could run independently of either model. With 16 labeled reports, a CPU router initialized with parent-written weights reached .694 macro F1, compared with .468 when fitted from zero on identical features. Finally, a rank-32 bridge recovered 17.6% of the next-token loss increase caused by removing middle blocks in Qwen, 27.4% in SmolLM2 and 65.5% in Liquid. These results establish gains in joint task performance, low-label routing, and within-model repair. Prompt changes exposed the limits of the joint edit, and likelihood recovery did not restore robust temporal ordering. On 549 previously unused Firefox reports, a supervised bridge from Qwen into Liquid corrected 129 of Liquid’s routing errors and introduced 33. A simpler blend of the models’ answer scores achieved nearly the same macro F1 (.600 versus .603). On 610 previously unused 2022 titles, SmolLM2 routed poorly under the same prompt (.062). Feeding its final representation into Liquid achieved .605, compared with .378 for blending answers and .530 for a supervised Liquid-only correction. On a separate 634-title historical holdout, a fitted Qwen-only classifier scored .620 and a depth-selected Liquid-only correction .608, ahead of both cross-model bridges.

## Main findings

| Achievement | What supports the claim |
|---|---|
| **Two improvements from one always-active edit.** The combined Liquid update produced 525 additional correct BoolQ prompt decisions and 18 additional correct SST-2 reviews. | The coefficient choice used separate calibration examples. Full-strength addition hurt sentiment. The BoolQ specialist alone achieved 71.6%; on a direct Yes/No probe its gain was one answer in 512. [Composition](BOOLQ_SST2_COMPOSITION.md) · [Answer-format control](RESULTS.md) |
| **A parent can write a useful standalone router.** The authored child alone reached .741 macro F1 on 803 later Firefox reports. It shares 4,644 bytes of numeric weights with a priority readout and runs on CPU. | The parent explicitly assigned domain terms to named components. With 16 fitting labels those assignments gave a .226 macro-F1 advantage over the same features fitted from zero, averaged across ten training draws. [Child study](LLML_TRIAGE_CHILDREN.md) |
| **A direct Qwen edit improved on a fresh time window.** Routing macro F1 rose from .514 to .564 on the 2025 benchmark and from .541 to .566 on 382 fresh 2026 reports. | Priority selection favored an edit of strength zero. For the small child, cutoff calibration alone raised recall on the fresh sample from 25% to 90%, while increasing the review queue from 64 to 290 reports. [Fresh triage comparison](LLML_QWEN_TRIAGE.md) |
| **The same repair method helped three model families.** On matched passages the fitted bridge beat a constant offset on 59/64 passages for Qwen, 58/64 for Liquid and 64/64 for SmolLM2. | The constant offset itself recovered 13.5%, 43.2% and 8.0% of the loss gap, respectively. The fitted bridge added 4.1, 22.3 and 19.5 percentage points of recovery above that control. [Matched replication](LLML_BRIDGE_REPLICATION.md) |

## Quantitative results

**Table 1. One always-active Liquid edit improved both benchmark scores.** Each BoolQ question appears under two answer mappings. SST-2 uses one prompt per review. The specialist column applies the individual edit for the task in that row.

| Task | Intact model | Task specialist | Full-strength sum | Calibrated combination | Additional correct decisions vs intact |
|---|---:|---:|---:|---:|---:|
| Passage QA (6,540 prompts) | 57.0% | 71.6% | 63.2% | **65.0%** | **525** |
| Movie sentiment (872 prompts) | 87.4% | 89.8% | 83.3% | **89.4%** | **18** |

**Table 2. The Qwen routing edit improved macro F1 in both evaluation periods.** Each component receives equal weight. The written child used named component cues and ran on CPU.

| Firefox reports | Prompted Qwen | Edited Qwen | Edit gain | Written child |
|---|---:|---:|---:|---:|
| 2025 benchmark (803) | .514 | .564 | +.050 | .741 |
| Fresh 2026 sample (382) | .541 | .566 | +.025 | .632 |

![Routing macro F1 by training budget, comparing authored and fitted children](figures/llml-child-routing.png)

**Figure 1.** Across ten training draws, author initialization raised mean macro F1 from .468 to .694 at 16 labels. At 128 labels the corresponding scores were .601 and .704. All draws used the same 803 later reports. The comparison between the two solid curves with circle and square markers holds the input features fixed.

![Loss recovered by constant offsets and fitted bridges for Qwen, Liquid and SmolLM2](figures/llml-bridge-recovery.png)

**Figure 2.** On matched passages the input-dependent correction added 4.1 percentage points of recovery over the mean offset in Qwen, 22.3 in Liquid and 19.5 in SmolLM2. Each percentage uses the loss gap between the intact and skipped model for its own tokenizer. [Figure-generation script](../scripts/llml_paper_figures.py)

## Motivation

Suppose a passage reader improves after a change to its weights. Can we give the same model a second skill without undoing the first? Would the answer change if one update were estimated from observations and another written down by a model author? These questions motivate a programming interface in which a developer names the signal a component supplies and can separately inspect how its weights were made.

## Questions and experimental unit

We distinguish three claims: a weight edit improves a task on its source distribution; it retains its benefit after a distribution shift; and an additional edit from an independent source provides an incremental benefit. Each claim has a different comparator. A strong source-domain result is insufficient evidence for the other two.

The paired BoolQ/SST-2 edits and the shifted-distribution study use the local LiquidAI LFM3-1.7B checkpoint at revision ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7. Binary tasks score two designated answer tokens. For the new study we use an operational scenario or customer experience as the unit of analysis. Its four prompt variants are dependent measurements. The untouched checkpoint is the reference model.

## Prior experiments in this workbench

**Fitting and composing.** Two individually fitted keys act on the input to the final feed-forward down-projection. Both write in the same output direction, derived from the model's A/B output embeddings. Each fit estimates the local logit response and solves for an input-dependent correction using labeled examples. Because the output directions coincide, the two updates can be added as a single rank-one matrix. A calibration grid selected one-quarter strength for the BoolQ key and full strength for the sentiment key. The full-strength sum damaged sentiment. The selected mixture raised BoolQ from 3,729 to 4,254 correct across 6,540 prompts (3,270 questions asked in two label orders) and SST-2 from 762 to 780 across 872 reviews. The standalone BoolQ patch achieved 4,682 and the standalone sentiment patch 783 on their respective benchmarks. Composition traded specialist performance for improvements on both tasks with one always-active edit. Later direct in-memory weight writes confirmed the direction of the effect on a subset. [Composition protocol](BOOLQ_SST2_COMPOSITION.md) · [Direct-write measurements](../results/llml_written_channels.json)

**Composition at a layer boundary.** Removing blocks 10–13 cost 584 correct next-token predictions on 4,096 positions from held-out passages. A rank-32 bridge fitted to intact activations recovered 288. On a later temporal-order test the bridge nevertheless returned the same letter across all original and swapped questions. A signed date channel attached at the cut failed to repair ordering. Explicit event binding with the intact model followed by a numerical year comparison solved 16/16 fresh document pairs, versus 14/16 for a lexical parser. The tasks were deliberately restricted to two years and the two question types reused the same binding. The result demonstrates how to locate a useful intermediate computation; it also illustrates how little local language-model recovery alone tells us about downstream behavior. [Bridge study](LLML_PROGRESS.md) · [Temporal study](LLML_TEMPORAL.md)

## Can Qwen supply useful evidence to Liquid?

We paired frozen Qwen2.5-1.5B and LFM3-1.7B on Firefox component routing. On 120 labeled 2023 titles we ridge-fitted a map from Qwen's last prompt position to eight corrections for Liquid's answer scores. A fixed projection lifts those corrections into Liquid's residual stream immediately before final normalization. Forty other 2023 titles selected the donor layer (28 of 28) and correction strength. This task-supervised connection links the two models at a single position; it does not exchange whole token sequences. A live forward pass reproduced all 12 audited choices from suffix replay.

**Table 3. Correcting Liquid on 549 previously unused 2024 titles.** Regressions count formerly correct Liquid decisions that became wrong. Each class receives equal weight in macro F1.

| System | Correct / 549 | Macro F1 | Liquid errors fixed | Liquid decisions broken |
|---|---:|---:|---:|---:|
| Liquid alone | 241 | .419 | — | — |
| Qwen alone | 315 | .569 | 121 | 47 |
| Liquid-only supervised correction (layer 12) | 312 | .579 | 109 | 38 |
| Blend of the two models’ final scores | 320 | .600 | 91 | 12 |
| Supervised correction using only Qwen’s eight scores | 247 | .437 | 14 | 8 |
| Bridge with mismatched donor titles | 259 | .455 | 66 | 48 |
| **Bridge with matching Qwen activations** | **337** | **.603** | **129** | **33** |

Of the 121 titles Qwen routed correctly and Liquid missed, the bridge recovered 63. The matched bridge gained 96 correct decisions over Liquid, versus 18 when we rotated donor signals by one title. A simple 50/50 score blend broke fewer correct decisions. The bridge gained 17 correct titles over that blend, but their macro F1 difference was only .003 (descriptive paired 95% percentile bootstrap interval −.044 to +.050, 2,000 title resamples). The evidence supports a useful donor signal under supervision. It leaves a general advantage over score blending open. The single shuffled control and unequal depth searches for the donor and Liquid-only readouts limit mechanistic interpretation.

The public Bugzilla query capped each of eight components at 80 reports, restricted to assigned P1–P5 priorities. Exact normalized title duplicates within the new sample and against the prior years were removed. Reproduce the snapshot with `python -m examples.triage_fetch --transfer`, then run `python -m examples.triage_transfer <qwen-snapshot> <liquid-snapshot>` using the existing research environment. The live data can change. [Runner](../examples/triage_transfer.py) · [Record IDs and per-arm predictions](../results/triage_children/transfer_2024.json)

## New shifted-distribution study

**Materials.** We replaced encyclopedia-style BoolQ questions with sixteen pairs of operational memos about exceptions, revisions, thresholds and commitments. We replaced movie reviews with sixteen pairs of first-person reports about services or products. Within a pair the answer changes, often while much of the wording is retained. For example, an audit requires two distinct signatures. In one version Ana and Bo sign; in the other Ana signs twice. Each text is evaluated in both letter mappings. This yields 64 distinct input texts and 128 prompts. These are author-generated challenge sets with balanced semantic and letter labels. They do not estimate deployment prevalence. The assistant authored the data and the writer proposal, limiting independence. The materials were created after the numerical fits and are checked against the available original corpus text for exact normalized matches. Prompt format changes alongside subject matter, so their separate effects cannot be identified. [Cases](../examples/llml_shift_cases.json) · [Prescoring protocol](LLML_SHIFT_PROTOCOL.md)

**Interventions.** The fitted arm uses the previously selected combined patch unchanged. In the writer arm the assistant supplies eight literal coefficients on four pretrained output directions corresponding to No, Yes, negative and positive. The authored 2×4 matrix transforms those semantic readouts into an additive change to the A and B output rows. This is direct authorship of a small numeric matrix in a declared pretrained basis. It is a one-shot proposal without writer feedback or search. It is also an output-layer intervention, a target excluded by the generative editing rules in DSPy-WSP; the experiments are not head-to-head measurements. We detach the modified output head from the input embedding weights to confine the intervention to decoding. The mixed arm writes the fitted update into the final block and simultaneously installs the alternate output head. The same weights are active for both tasks and mappings. [Runner](../examples/llml_shift_study.py) · [DSPy-WSP comparison and source links](DSPY_WSP_RESEARCH_NOTES.md)

**Outcomes.** The primary measure credits a scenario only if both semantic versions are correct under both letter assignments. Secondary measures are individual accuracy, mapping-specific accuracy, paired gains and losses, and a ten-prompt control for unrelated greedy next-token behavior. Scenario-level percentile bootstrap intervals describe variability under resampling these authored cases; they omit model, author and domain uncertainty.

## Results on shifted data

| Frozen intervention | Memos, all four / 16 | Experiences, all four / 16 | Memo decisions / 64 | Experience decisions / 64 | Unrelated greedy changes / 10 |
|---|---:|---:|---:|---:|---:|
| Original | 3 | 10 | 44 | 52 | 0 |
| Fitted | 0 | 6 | 33 | 47 | 1 |
| Writer | 0 | 0 | 33 | 39 | 0 |
| Both | 0 | 0 | 29 | 33 | 1 |

The fitted edit gained no complete scenario and lost three memo and four experience scenarios relative to base. The paired descriptive 95% interval for the experience difference was −43.75 to −6.25 percentage points. The combined model got 46/64 individual decisions right with standard labels and 16/64 with reversed labels. On both tasks the same output direction was always active even when the desired label-to-letter association flipped. This helps explain the asymmetry; it does not explain all the degradation from fitting alone. The retention criterion passed, but the task criteria failed. The original library implementation gate stays closed. [Per-prompt margins, pair counts and intervals](../results/llml_shift_study.json)

The study used one model checkpoint, one synthetic suite and one writer proposal. The unfavorable result identifies a failure of this authoring strategy and this frozen numerical edit under the tested shift. The eight coefficients form a constrained readout. Neither agent-guided searches over the backbone nor general heterogeneous-channel composition can be judged from this arm.

**Post hoc format diagnostic.** We kept the exact same texts, labels, intervention strengths and assignments and restored the source benchmark instructions and field order. This deliberately retained the original “movie review” wording even for service feedback. Across 128 questions the original model scored 72, fitted 81, writer 65, and both 69. The fitted edit now improved memo accuracy from 34 to 39 of 64 and experience accuracy from 38 to 42 of 64. On the stricter four-version measure it moved from zero to two memo scenarios and tied at one experience scenario. Thus the fitted advantage over base changed from −16 decisions in the primary run to +9 in the source-format run, largely because base accuracy changed from 96 to 72 while fitted accuracy changed from 80 to 81. This is an interaction with prompting: a good unedited prompt remains a competitive baseline. This follow-up used the same cases after inspecting the primary results, and it did not change the gate. [Diagnostic results](../results/llml_shift_source_format.json)

## Repeating the donor comparison on earlier Firefox reports

Can a different model help Liquid assign a bug to the right Firefox team? We kept the 120 fitting titles, 40 development titles, Liquid recipient, eight possible answers and intervention point fixed. Each donor supplied four candidate depths, at quarter-depth intervals. Development macro F1 selected the depth and strength before test scoring. The blend used the same five candidate mixtures for each donor.

The 610 test titles came from 2022, before the 2023 fitting data. We chose this historical holdout before scoring because a second 2024 sample left two components unrepresented after duplicate removal. The 2022 sample covers all eight components, with 68–80 titles each after excluding previously used IDs and normalized titles. Its class frequencies reflect the query cap. Both donors received identical titles. This tests transfer across time on the same task. It does not establish prospective deployment performance or exclude checkpoint pretraining exposure.

| Routing macro F1 on the same 610 titles | Qwen donor | SmolLM2 donor |
|---|---:|---:|
| Liquid alone | .370 | .370 |
| Donor alone | .587 | .062 |
| Blend of final scores | .544 | .378 |
| Supervised correction using eight donor scores | .390 | .434 |
| Supervised correction using Liquid's own layer 12 | .530 | .530 |
| Donor states assigned to the wrong titles | .465 | .456 |
| **Matched donor states injected into Liquid** | **.577** | **.605** |

![Final score and hidden-state comparisons on the historical holdout](figures/llml-donor-routing.png)

**Figure 3.** Prompted SmolLM2 chose the same component for 529 of 610 titles. Yet a fitted readout of its final hidden state supplied useful routing evidence. The bridge corrected 177 Liquid errors and introduced 36, raising the correct count from 231 to 372. Its margin over the score blend was .227 macro F1 (paired 95% bootstrap interval .188 to .265). Its margin over the supervised Liquid-only arm was .075 (.037 to .111). A 12-title live-forward audit reproduced every replayed choice for each donor. Both selected depths were the final model output, after normalization.

Qwen's bridge corrected 166 errors and introduced 38. Its margin over blending was .034 (−.012 to .073), and prompted Qwen alone scored .587. The two bridges differed by .027 in SmolLM2's favor (−.011 to .063). The intervals reflect variation over these titles, with one training split and fixed models. The strongest evidence is that SmolLM2's final representation carries task information its eight answer scores discard under this prompt. This motivated the matched standalone comparison below.

To reproduce, fetch the historical sample with `python -m examples.triage_fetch --replication`. Run `python -m examples.triage_transfer <donor-snapshot> <liquid-snapshot> --name <qwen-or-smollm2> --replication` for each donor. The paired comparison script resamples whole titles, using the same draw for both predictions. [Qwen predictions](../results/triage_children/transfer_replication_qwen.json) · [SmolLM2 predictions](../results/triage_children/transfer_replication_smollm2.json) · [Paired intervals](../results/triage_children/donor_replication_summary.json) · [Comparison script](../scripts/llml_donor_comparison.py)

## Does the second backbone earn its cost?

A fitted bridge can beat a prompt even when a classifier using one model would do just as well. We tested that possibility on previously unused Firefox reports from 2021. The public query capped each of eight components at 80 reports. We excluded previously seen IDs and normalized titles, including those in the 2022 replication. Selection used the same 120 training and 40 development titles from 2023 as before. This is a historical holdout from one project.

Each standalone classifier fits a ridge regression from the final prompt position to an eight-class target. Its 12 candidates combine four quarter-depth representations with three ridge penalties (.025, .1 and .4 times the mean diagonal of the training Gram matrix). The cross-model bridge uses the same four donor depths, a fixed .1 penalty and three correction strengths. The Liquid-only correction also receives the four-depth search in this experiment. Every supervised arm selects on development macro F1. The standalone classifiers require just their own backbone at inference. Capture times measure batched feature extraction over all splits on the local GPU, excluding checkpoint loading and fitting. They include instrumentation and transferring features to the CPU.

| Selected method, macro F1 on 634 titles | SmolLM2 donor | Qwen donor |
|---|---:|---:|
| Prompted donor | .069 | .571 |
| Standalone fitted donor classifier | .339 | **.620** |
| Blend of final answer scores | .433 | .586 |
| Donor bridge into Liquid | .577 | .532 |
| Standalone fitted Liquid classifier | .581 | .581 |
| Liquid correcting itself, with depth selection | .608 | .608 |

The Qwen classifier used the final representation and beat its bridge by .088 macro F1 (paired 95% bootstrap interval .051 to .126). For SmolLM2 the development-selected classifier used layer 6 and scored .742 on development but only .339 on the holdout. Its bridge used the final representation and beat that classifier by .239 (.191 to .284). Against the Liquid-only correction the same bridge was .031 lower (−.066 to .003). This comparison concerns the selected readouts. Forty development cases leave substantial uncertainty about the best layer under a time shift.

The SmolLM2 bridge got 49 titles right that both standalone classifiers missed, and missed 27 that both got right. Those complementary decisions suggest a future routing experiment. They cannot identify when to invoke a second model before seeing the correct answer. For 794 titles including fitting and development, full-depth feature capture took about 21–22 seconds for either donor and another 25 seconds for Liquid. A deployment using an early exit could have a different cost. Both bridges reproduced all 12 live audit choices.

Reproduce with `python -m examples.triage_fetch --standalone`, then run the transfer command above with `--standalone` in place of `--replication` for each donor. Run `python scripts/llml_donor_comparison.py --standalone` for paired intervals and disagreements. [SmolLM2 results](../results/triage_children/standalone_2021_smollm2.json) · [Qwen results](../results/triage_children/standalone_2021_qwen.json) · [Paired comparisons](../results/triage_children/standalone_2021_summary.json)

## Can one frozen donor block replace a Liquid block?

We removed Liquid's middle block (zero-based index 12, sliding attention). At that point each token passes through a rank-32 input adapter, a complete frozen donor decoder block with its own rotary positions and causal attention, and a rank-32 output adapter. The output adapter predicts the missing Liquid residual update, which is added to the original Liquid state. The remaining Liquid layers run normally. Two separate hybrids used SmolLM2 block 12 or Qwen block 14. After fitting, each hybrid needs Liquid's remaining blocks, one donor block and the adapters. The donor tokenizer and earlier donor layers are only needed during calibration.

On the same 120 training titles from 2023, we ran both tokenizers on identical rendered prompt text and paired states at matching character endpoints. The entry map predicts the donor's incoming state. The exit map predicts the native Liquid block's change using the donor block's actual response to the mapped sequence. Each map uses 4,096 sampled positions, a rank-32 target subspace and ridge regression. Fitting uses hidden states and never reads the correct routing label. Prompt instructions repeat across titles. The cut, donor depths, rank and solver were fixed before test scoring.

The primary controls are intact Liquid and a replacement with the same entry map and a separately fitted exit map that sees no donor block. We also test skipping the missing block and bypassing the donor while retaining the hybrid's fitted exit map. The latter measures reliance on the donor after fitting. We score the eight answer tokens in a full, cache-free forward pass on previously unused 2020 Firefox titles, after deduplicating against all prior cohorts.

| Routing on 315 held-out titles | SmolLM2 donor, macro F1 | Qwen donor, macro F1 |
|---|---:|---:|
| Intact Liquid | .406 | .406 |
| Skip the native block | .053 | .053 |
| Adapters only, exit map refitted | .053 | .073 |
| Donor bypassed, hybrid exit map retained | .052 | .119 |
| Whole-block transplant | .127 | .153 |

Intact Liquid correctly routed 128 reports. The SmolLM2 hybrid routed 58 and the Qwen hybrid 64. Each hybrid gained 18 correct decisions over its respective refitted adapter-only control. The macro F1 gains were .074 for SmolLM2 (paired 95% bootstrap interval .036 to .110) and .080 for Qwen (.040 to .118). Qwen's advantage over bypassing the block with its exit map held fixed was smaller, .035 (−.005 to .073). Both transplants recovered some routing performance lost at the cut. Both fell far short of the original. This comparison uses one cut, one adapter rank and one domain. The following control repeats the protocol with the native Liquid block to measure the loss when the model family stays fixed. [Paired comparisons](../results/block_transplant/comparison.json)

To reproduce, use the repository research environment with the three pinned snapshots. Run `python -m examples.triage_fetch --transplant`, then `python -m examples.block_transplant <liquid-snapshot> <donor-snapshot> <smollm2-or-qwen>` for each donor. Run `python -m scripts.llml_transplant_comparison` for the paired ticket bootstrap. [Runner](../examples/block_transplant.py) · [Per-ticket outcomes and adapter tensors](../results/block_transplant)

### How much of the transplant loss appears with Liquid's own block?

We repeated the fixed cut and calibration protocol with Liquid as its own donor. The entry map predicts Liquid's block input from that same input under the rank-32 constraint. The exit map predicts the native residual update from the block's response to the compressed input. Both maps retain the earlier ridge penalty and 4,096-position budget. We also compressed one interface at a time. With entry compression alone, we added the native block's update on the compressed input to the original residual stream. With exit compression alone, we gave the block its original input and fitted the exit map on its native outputs. An identity wrapper passed the original masks and rotary positions through the same call site.

For each donor we measured entry-state reconstruction at shared character boundaries and reconstruction of Liquid's residual update at all recipient positions. Relative RMSE divides the pooled error norm by the pooled target norm. We recorded the final prompt position separately because instruction text repeats across titles. A further intervention replaced the fitted entry predictions at matching boundaries with the donor's actual states on the same text. Other positions, the donor block, the recipient suffix and the fitted exit map were held fixed. This diagnostic requires executing the donor prefix and changes the inputs seen by an exit map trained on fitted entries. All comparisons reuse the previous 315 test reports to isolate the change on the same cases.

![Routing scores for native and donor block controls](figures/llml-native-block-control.png)

**Figure 4.** The identity wrapper reproduced all 315 intact predictions and routed 128 titles correctly. Entry-only compression reduced that count to 78. Exit-only compression yielded 59, and compressing both interfaces yielded 60. Relative to the native two-adapter score of .140, Qwen differed by +.014 (paired 95% ticket bootstrap interval −.009 to .037) and SmolLM2 by −.013 (−.033 to .004). Both intervals include zero. The native experiment reproduces the large performance loss without changing model families.

| Held-out reconstruction, relative RMSE (lower is closer) | Liquid | Qwen | SmolLM2 |
|---|---:|---:|---:|
| Entry state at shared token boundaries | .402 | .420 | .431 |
| Liquid residual update across all 31,183 positions | .430 | .446 | .442 |
| Liquid residual update at the 315 answer positions | .274 | .335 | .285 |

The shared-boundary entry comparison covers 31,183 Liquid positions, 28,515 Qwen positions and 29,522 SmolLM2 positions, each measured against its own donor state. The residual-update comparisons use identical Liquid targets. At the answer position mean update cosine ranged from .950 to .963, even though all three fitted replacements lost most of the intact routing score. Directional similarity alone was a poor indicator of preserved decisions in this setting.

Supplying actual SmolLM2 states at shared boundaries raised macro F1 from .127 to .195, correcting 18 decisions and breaking one (paired gain .068, 95% interval .037 to .100). For Qwen the change was .153 to .156, with six fixes and seven regressions (gain .002, interval −.024 to .029). Thus improving entry fidelity can recover some SmolLM2 routing performance. The native control shows that a substantial deficit persists independently of cross-model alignment. Rank, shrinkage and the hidden-state fitting objective remain confounded. A rank sweep on the native exit map would isolate one of those factors.

Reproduce from the frozen transplant reports and adapters with `python -m examples.block_alignment <liquid-snapshot> <qwen-snapshot> <smollm2-snapshot>`. The runner checks that the calibration and test IDs match, the identity wrapper preserves every intact prediction and reloading both donor adapters reproduces every original hybrid prediction. [Diagnostic runner](../examples/block_alignment.py) · [Metrics and paired predictions](../results/block_transplant/alignment.json)

## Transfer to open-ended generation and constraint solving

A fitted rank-one vocabulary edit changed 159 of 160 held-out XSum summaries. Mean ROUGE-L moved from 20.13 to 20.16, a paired difference of +0.03 (95% interval −1.10 to +1.13). On the NCM Sudoku release, composing two authored constraint channels increased exact hard-board solves from 538 to 1,709 of 2,000, with zero incorrectly filled cells. Conventional backtracking solved all 2,000. The Sudoku result demonstrates the contribution of a known constraint rule. The XSum result leaves improvement over prompted generation open. [Benchmarks, methods, tables and reproduction](NCM_TASK_TRANSFER.md)

## Can a writer supply only the weights of a small neural network?

The earlier SMS child let the writer name keywords and assign numerical contributions. To isolate numerical authorship, we fixed a byte-level encoder and an 8-input, 4-hidden-unit ReLU network with two outputs. The encoder counts hashed byte sequences of length one to three, normalizes the counts, and projects them onto eight whitened principal components learned from 1,500 separate messages without labels. The 46 head parameters comprise 32 input weights, four hidden biases, eight output weights and two output biases. The stored encoder is also required at inference.

The Codex assistant saw 24 training vectors rounded to two decimals with their class indices. It supplied four literal tensors in one attempt before test scoring. Numerical baselines received the same vectors, precision and labels. Earlier benchmark messages and variants with the same case-, whitespace- and digit-normalized text were excluded. A seeded split reserved 128 messages of each class for testing. On those 256 messages the written network reached .721 macro F1, versus .405 averaged over ten random initializations, .728 averaged over ten AdamW fits of the same architecture, and .790 for regularized logistic regression. The earlier keyword child scored .866 on these same cases using its own representation. The written network caught 122 spam messages but flagged 62 legitimate messages. This establishes a functioning weights-only head on one representation, writer attempt and split. It leaves superiority to ordinary fitting unestablished. [Four writer tensors](../results/weights_only_sms/writer.json) · [Per-message results and split identifiers](../results/weights_only_sms/report.json) · [Experiment and inference runner](../examples/weights_only_sms.py)

## Library design rationale

The first installable milestone exposes direct numeric child authorship, fitting from zero or from an authored prior, and reversible edits to a causal LM's answer rows. We exercised the same public runner on UCI SMS spam detection and four-way AG News classification. Each task used 64 fitting examples, 32 development examples and 256 class-balanced test examples. The authored children reached .808 and .530 macro F1. Development-selected Qwen edits raised held-out macro F1 from .474 to .926 on SMS and from .427 to .631 on AG News. The overall development choice was the written child for SMS and edited Qwen for news. These results concern one prompt, label mapping and sample per task. They also show the uncertainty of choosing a deployment from 32 development records. [Public API, data sources and predictions](LIBRARY_QUICKSTART.md)

The experimental unit suggests three distinct API objects. A **channel** declares the signal, its shape, position and consumer. A **weight origin** records the source: named checkpoint tensors, fitted observations and solver settings, or exact writer-generated values and the basis in which they were expressed. A **composition** declares where the contributions enter, which parameters are shared, and how to attach, compare and restore the original computation. Distinguishing these objects prevents an externally computed date comparison from being reported as a learned internal weight edit. It also makes locking a fitted artifact and testing it on fresh data a natural operation. A first library would need a checkpoint-bound manifest, explicit label semantics, and an evaluation runner with paired evidence; these are design requirements under investigation. [Existing API sketch](LLML_API_01.md)

## Open questions

The first cross-model routing test found a gain over Liquid alone and a near tie with a final-score blend on macro F1. The SmolLM2 replication found a larger gain over blending. On the 2021 holdout the selected SmolLM2 bridge beat the donor-only classifier, while the strongest observed routing score came from a standalone Qwen classifier. Can development data predict the particular cases where adding a donor pays off? [Pilot measurements](../results/triage_children/transfer_2024.json)

How much of an A/B gain is label calibration, how much is evidence use, and how much survives native-language answers? Can a writer supply a direction that adds information after controlling for a simple calibrated readout? Can the same intervention survive different label mappings, prompt formats, document sources and independent authors? Can interventions retain unrelated behavior beyond the first generated token? A stronger study would independently source materials, hold domain and prompt changes apart, give writer and numerical baselines explicit development budgets, and reserve sealed documents for final scoring. The mixed-origin edit study covers one checkpoint; the matched bridge study covers three. This work does not establish priority or general effectiveness across architectures. [Prior art and attribution](RELATED_WORK.md)

## Reproducing the four arms

Use the research environment with the local checkpoint, both dataset snapshots, and the original combined patch in place. The runner checks the checkpoint revision, target weight digest, value direction, and dataset overlap. It saves the case-file digest, patch digest, margins in data-file order, and paired summaries. The alternate output head and fitted block weight are restored after each arm. The model on disk is unchanged.

```powershell
$env:HF_MODULES_CACHE = (Resolve-Path .venv/hf-modules).Path
$env:HF_HUB_OFFLINE = '1'
$model = "$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
.\.venv\Scripts\python.exe -m examples.llml_shift_study --model $model
.\.venv\Scripts\python.exe -m examples.llml_shift_study --model $model --source-format
```
