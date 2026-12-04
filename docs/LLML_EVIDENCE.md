# Evidence index for the LLML manuscript

Record the claim, comparison and boundary together. Keep machine-readable scores and negative controls beside each experiment. These entries are candidates for the manuscript, not independent replications of one another.

| Claim worth preserving | Comparator or limitation | Evidence |
|---|---|---|
| Fitted LFM edits can improve a particular answer protocol. | BoolQ A/B rose from 57.0% to 71.6%; the direct Yes/No probe gained only one answer in 512. | [BoolQ](RESULTS.md) |
| Two numerical edits can help two tasks in one model. | Calibration mattered. Full-strength addition hurt sentiment, and a shifted prompt could favor the intact model. | [Composition](BOOLQ_SST2_COMPOSITION.md), [shifted prompts](../results/llml_shift_study.json) |
| Written numeric priors can help a tiny CPU router. | The named features encode substantial component knowledge. Priority performance changes markedly with cutoff and label budget. | [Child experiment](LLML_TRIAGE_CHILDREN.md), [calibration](../results/triage_children/stage2_child_cutoff.json) |
| Internal Qwen weight fitting improved routing across two evaluation periods. | The same procedure selected no priority edit. Separate task-specific weights were used. | [Qwen results](LLML_QWEN_TRIAGE.md) |
| Fixed workload changes the interpretation of priority scores. | In 100 review slots on 382 later reports, the child catches 62–79 high-priority reports depending on ties, the Qwen logistic readout catches 67, and raw Qwen catches 43–44. Seventeen child slots are tied across 117 candidates. An actual queue needs a declared tie-breaking policy. | [Capacity audit](../results/triage_children/review_capacity_2026.json) |

## Paper and library working notes

The [matched bridge replication](LLML_BRIDGE_REPLICATION.md) recovered 17.6% of Qwen's next-token loss increase and 65.5% of Liquid's. A constant offset recovered 13.5% and 43.2%, respectively. The temporal task provided no evidence of recovery. [Qwen data](../results/bridge_replication/qwen.json) · [Liquid data](../results/bridge_replication/liquid.json)

**Working headline:** *What transfers when we program model weights?* The paper can open with an edit that improved A/B accuracy substantially and barely moved direct-answer accuracy. That example motivates evaluating the claimed capability independently of the metric used to fit the edit. The child is a standalone use case; the layer bridge tests reuse inside a pretrained model. Report the label budget, weight origin, compute at use time, and stronger baseline separately for each claim. Keep the current [manuscript](LLML_PAPER_DRAFT.md) as the working draft.

**First library candidate:** a bridge needs an identified checkpoint and cut, activation capture, fit-data identity, a serialized transform and a reversible installation. A paired evaluation should retain per-passage results and at least intact, skipped and mean-offset controls. Let the model adapter own the block layout, tokenizer and state contract. Two working backends justify sharing these operations; they do not establish support for cached generation or cross-model transfer. Keep runnable experiments as callers and regression references. [API sketch](LLML_API_01.md)
