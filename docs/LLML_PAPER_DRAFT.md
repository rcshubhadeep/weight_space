# Can independently sourced weight edits improve the same language model?

Working research manuscript · 3 December 2026

**Abstract.** Two numerically fitted updates to one pretrained language model can improve both source benchmarks when their relative strength is calibrated. We tested the frozen mixture on new operational memos and customer experiences, then composed it with a one-shot writer-authored update to the model's answer readout. Under a new question format the fitted update reduced accuracy from 96 to 80 of 128 individual decisions; adding the writer update reduced it further to 62. Across the 32 scenarios the base model solved all four variants of 13, the fitted model solved six, and the mixed model solved zero. These findings identify response format and independent evaluation as design constraints for an API that composes edits. They leave the value of adaptive writer search and other weight origins open.

## Motivation

Suppose a passage reader improves after a change to its weights. Can we give the same model a second skill without undoing the first? Would the answer change if one update were estimated from observations and another written down by a model author? These questions motivate a programming interface in which a developer names the signal a component supplies and can separately inspect how its weights were made.

## Questions and experimental unit

We distinguish three claims: a weight edit improves a task on its source distribution; it retains its benefit after a distribution shift; and an additional edit from an independent source provides an incremental benefit. Each claim has a different comparator. A strong source-domain result is insufficient evidence for the other two.

All model-edit results discussed here use the local LiquidAI LFM3-1.7B checkpoint at revision ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7. Binary tasks score two designated answer tokens. For the new study we use an operational scenario or customer experience as the unit of analysis. Its four prompt variants are dependent measurements. The untouched checkpoint is the reference model.

## Prior experiments in this workbench

**Fitting and composing.** Two individually fitted keys act on the input to the final feed-forward down-projection. Both write in the same output direction, derived from the model's A/B output embeddings. Each fit estimates the local logit response and solves for an input-dependent correction using labeled examples. Because the output directions coincide, the two updates can be added as a single rank-one matrix. A calibration grid selected one-quarter strength for the BoolQ key and full strength for the sentiment key. The full-strength sum damaged sentiment. The selected mixture raised BoolQ from 3,729 to 4,254 correct across 6,540 prompts (3,270 questions asked in two label orders) and SST-2 from 762 to 780 across 872 reviews. The standalone BoolQ patch achieved 4,682 and the standalone sentiment patch 783 on their respective benchmarks. Composition traded specialist performance for improvements on both tasks with one always-active edit. Later direct in-memory weight writes confirmed the direction of the effect on a subset. [Composition protocol](BOOLQ_SST2_COMPOSITION.md) · [Direct-write measurements](../results/llml_written_channels.json)

**Composition at a layer boundary.** Removing blocks 10–13 cost 584 correct next-token predictions on 4,096 positions from held-out passages. A rank-32 bridge fitted to intact activations recovered 288. On a later temporal-order test the bridge nevertheless returned the same letter across all original and swapped questions. A signed date channel attached at the cut failed to repair ordering. Explicit event binding with the intact model followed by a numerical year comparison solved 16/16 fresh document pairs, versus 14/16 for a lexical parser. The tasks were deliberately restricted to two years and the two question types reused the same binding. The result demonstrates how to locate a useful intermediate computation; it also illustrates how little local language-model recovery alone tells us about downstream behavior. [Bridge study](LLML_PROGRESS.md) · [Temporal study](LLML_TEMPORAL.md)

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

## Library design rationale

The experimental unit suggests three distinct API objects. A **channel** declares the signal, its shape, position and consumer. A **weight origin** records the source: named checkpoint tensors, fitted observations and solver settings, or exact writer-generated values and the basis in which they were expressed. A **composition** declares where the contributions enter, which parameters are shared, and how to attach, compare and restore the original computation. Distinguishing these objects prevents an externally computed date comparison from being reported as a learned internal weight edit. It also makes locking a fitted artifact and testing it on fresh data a natural operation. A first library would need a checkpoint-bound manifest, explicit label semantics, and an evaluation runner with paired evidence; these are design requirements under investigation. [Existing API sketch](LLML_API_01.md)

## Open questions

A matched within-model replication on Qwen and Liquid found that a rank-32 bridge recovered 17.6% and 65.5% of the respective next-token loss increases. A mean offset alone recovered 13.5% and 43.2%. Neither full bridge solved a complete date-swap ordering pair. Model-specific effect sizes and simple repair controls belong in the paper alongside the successful fits. [Replication](LLML_BRIDGE_REPLICATION.md) · [Evidence index and headline notes](LLML_EVIDENCE.md)

On Firefox triage, a direct last-layer edit improved Qwen routing, whereas development selection retained the unedited model for priority. Linear fits to frozen representations improved priority ranking for both Qwen and Liquid. Calibrating only the stage-one child's threshold subsequently recovered high-priority recall on a new time window, at substantial review workload. These are distinct interventions with different costs in labeled data. [Qwen and Liquid triage methods and results](LLML_QWEN_TRIAGE.md)

A subsequent experiment tested the standalone-child track on 803 later Firefox bug reports. Parent-authored lexical weights improved low-budget routing over matched fitting from zero; the unfitted authored router was strongest. Priority recall was poor. These are CPU readouts trained or authored separately from the LFM weight-edit arms. [Triage child results and provenance](LLML_TRIAGE_CHILDREN.md)

How much of an A/B gain is label calibration, how much is evidence use, and how much survives native-language answers? Can a writer supply a direction that adds information after controlling for a simple calibrated readout? Can the same intervention survive different label mappings, prompt formats, document sources and independent authors? Can interventions retain unrelated behavior beyond the first generated token? A stronger study would independently source materials, hold domain and prompt changes apart, give writer and numerical baselines explicit development budgets, and reserve sealed documents for final scoring. The observed improvements concern a single checkpoint. This work does not establish priority or general effectiveness across architectures. [Prior art and attribution](RELATED_WORK.md)

## Reproducing the four arms

Use the research environment with the local checkpoint, both dataset snapshots, and the original combined patch in place. The runner checks the checkpoint revision, target weight digest, value direction, and dataset overlap. It saves the case-file digest, patch digest, margins in data-file order, and paired summaries. The alternate output head and fitted block weight are restored after each arm. The model on disk is unchanged.

```powershell
$env:HF_MODULES_CACHE = (Resolve-Path .venv/hf-modules).Path
$env:HF_HUB_OFFLINE = '1'
$model = "$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
.\.venv\Scripts\python.exe -m examples.llml_shift_study --model $model
.\.venv\Scripts\python.exe -m examples.llml_shift_study --model $model --source-format
```
