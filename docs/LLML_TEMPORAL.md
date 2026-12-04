# Does changing the evidence change the answer?

A passage says the Houston Astros moved to the American League in 2013 and began playing home games at Minute Maid Park in 2000. Ask which happened earlier. Now exchange just the two years and ask again. The team, events, vocabulary and question are identical. A system that understands the dates in front of it must change its answer.

## First experiment

I selected English BoolQ passages containing exactly two distinct four-digit years and wrote short descriptions of the corresponding events. The runner generated an original, a year swap, and an unchanged-answer control with a neutral sentence appended. Half the answer lists (up to rounding) reverse the order in which events appear. The source text is natural. Questions, counterfactuals and neutral edits are constructed, and a swap can contradict ordinary world knowledge or the natural order implied by the prose. The instruction gives the written dates priority. Annotations were checked by the experiment author. There was no independent human adjudication.

Sixteen training and eighteen validation passages were selected before scoring. Only ordering questions provided fitting labels. The frozen transfer test asked whether one event occurred strictly before a cutoff between the two years. It uses the same eighteen documents, so it measures changing the question on familiar evaluation material. One point requires the correct answer on both original and swap.

| System | Ordering pairs / 18 | Deadline pairs / 18 |
|---|---:|---:|
| Lexical event binding and arithmetic | 13 | 9 |
| Intact LFM3-1.7B | 4 | 0 |
| Four blocks skipped | 0 | 0 |
| Mean offset alone | 0 | 0 |
| Rank-32 general bridge alone | 0 | 0 |
| Date channel alone at the cut | 2 | 1 |
| Bridge and date channel | 0 | 3 |
| Bridge and unsigned date locations | 0 | 0 |
| Bridge and equally sized learned diagonal update | 1 | 0 |
| Bridge and scrambled earlier/later signal | 0 | 1 |

The intact model answered 22/36 individual ordering questions correctly. The general bridge answered A on all 36, earning 18/36 individually. Adding the signed channel changed some answers but yielded zero fully correct ordering pairs. On deadline questions the combination got three pairs right. The standalone parser got nine. The original internal-composition hypothesis failed its primary comparison.

**Implementation.** Blocks 10–13 were replaced in the frozen LFM3 checkpoint. The rank-32 bridge used intact activations on the earlier 64-passage protocol. The date extractor marks tokens overlapping the earlier year +1 and the later year −1, with zero everywhere else. It operates on the complete visible passage and supplies no event-to-option binding. A 2,048-entry direction projects those marks into the residual stream. Adam fitted it on 32 ordering questions for three epochs, four examples per batch, learning rate 0.01. The unsigned control receives only date locations. The diagonal comparison uses the same 2,048 trainable scalars, task examples and update budget on top of the same general bridge. The suffix chooses between A and B. The parser binds event descriptions to nearby years using content-word matches. Ambiguous bindings use a deterministic tie break.

**Retention.** On a separate sample of 64 natural passages with two distinct years in the 64-token prefix, we checked the next token once per passage. Mean negative log likelihood was 2.153 intact, 2.476 with the bridge, 2.507 with the bridge and date channel, and 2.495 with the learned diagonal update. Lower is better. This small check suggests a slight cost on date-bearing prose. It does not measure free generation. Per-item predictions including the neutral edits are in the [run record](../results/llml_temporal_pilot.json).

## Follow-up on 16 fresh documents

After seeing the first failure, I kept the model intact and gave it a narrower question. Replace the two years with X and Y and ask which marker belongs to the named event. A deterministic channel retains the actual years, looks up the chosen marker and compares the numbers. The same binding can answer an ordering question and a before-deadline question. Binding is invariant under a year swap by construction. Correct binding still requires reading the passage. This pilot assumes exactly two different years and two distinct events, one per year.

I chose 16 additional passages and wrote the event descriptions before running this follow-up. None of the 16 documents supplied a fitting label. The direct model and lexical parser were evaluated on those same passages.

| Complete original/swap pairs | Ordering / 16 | Deadline / 16 |
|---|---:|---:|
| Intact model answering directly | 2 | 0 |
| Lexical parser and year comparison | 14 | 14 |
| Frozen model binding events, then year comparison | 16 | 16 |

The added value over the parser is two documents on each question type. A paired percentile bootstrap (10,000 resamples of the 16 documents, seed 317) gives a 95% interval of 0 to 31.25 percentage points for the ordering gain over the parser. The perfect result reuses the same successful binding for the two tasks, so the task totals should not be pooled as independent evidence. All 16 neutral variants also scored correctly with explicit binding. Some passages give strong language cues, such as “first” and “sixth”. More than two candidates, repeated dates, ambiguous references, distractors and independently annotated documents would test the harder claim.

This is an early end-to-end gain from assigning meaning and arithmetic to different components. It uses ordinary pretrained inference and a rule; it introduces no writer or newly edited model weights. The internal weight-composition result above remains a failure on ordering. [Follow-up predictions](../results/llml_temporal_binding.json)

## Reproduction

Use the repository environment, local LFM3 snapshot and BoolQ Parquet files. Run from the repository root. The source includes the exact row IDs, event descriptions, model interventions, fitting procedure and evaluation logic. GPU floating-point operations can vary slightly between runs. [Experiment](../examples/llml_temporal.py)

```powershell
$env:HF_MODULES_CACHE = (Resolve-Path .venv/hf-modules).Path
$model = "$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
.\.venv\Scripts\python.exe -m examples.llml_temporal --model $model --out results/llml_temporal_pilot.json
.\.venv\Scripts\python.exe -m examples.llml_temporal --binding-only --model $model --out results/llml_temporal_binding.json
```
