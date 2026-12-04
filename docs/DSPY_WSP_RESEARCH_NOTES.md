# DSPy-WSP research notes for LLML

Reviewed 3 December 2026. The checkout was v0.2.0, commit `81b2d1c`, dated 13 November. Results below are the authors’ runs. I inspected their source and run documentation without independently replaying the experiments. [Reviewed snapshot](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/README.md)

## The question they answered

Suppose a model repeatedly assigns a support ticket to the wrong team. DSPy-WSP gives a second model practice records, feedback, and access to the first model’s tensors. The second model can inspect the internal features for the choices, propose an edit, and check whether the actual program routes tickets better. The output is an edited student that can run on its own. Their strongest evidence is for improving decisions from a pretrained representation with a task-specific metric. Their Seaquest pilot also shows that edits to a small policy can change behavior across an episode. [Optimizer](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/optimizer.py) · [Seaquest pilot](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-05-seaquest-gepa-pilot/README.md)

## What happens during compilation

The task author supplies a DSPy program, student backend, examples and metric. A writer alternates Python inspection with budgeted requests to run the student. For a decision model, the writer can inspect logits and head inputs. Under the default protocol it can also simulate the head locally and numerically fit an edit. Thus “gradient-free” still permits supervised fitting. One pass can cover a batch, and a fixed pass count does not equal a fixed amount of fitting or compute. The optimizer can reserve practice examples for aggregate validation feedback. Its final paired check uses a separate supplied evaluation set. It exports a patch with base and edited tensor hashes. The model adapter determines which tensors and activations make sense for that architecture. [Optimizer](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/optimizer.py) · [Patch implementation](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/patch.py) · [Backend contracts](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/backends)

## What worked, and under which comparisons

Five Typed Decisions models were evaluated on the same 400 held-out workflow records. Each record has multiple decisions. The table scores answers returned by the program, averaged across decisions; interpreting the entries as the percentage of whole records with every field correct would give the wrong conclusion. ReAnchor separately calibrates how model probabilities turn into returned answers. The reported edits used one 25-pass writer conversation per model. [Three-model comparison](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-07-typed-decisions-astra/README.md) · [Two-model comparison](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-11-typed-decisions-clef-strands/README.md)

| Returned-answer accuracy | Original | Calibration only | Edit only | Both |
|---|---:|---:|---:|---:|
| d1-omni-600M | 50.9% | 60.2% | 66.9% | 69.1% |
| NanoJev | 39.2% | 50.7% | 52.4% | 56.4% |
| d1-2B | 60.6% | 70.1% | 74.0% | 77.9% |
| Strands Decider 2B | 53.0% | 66.7% | 63.4% | 73.0% |
| Clef-Flash | 68.8% | 70.3% | 70.7% | 75.3% |

Three details matter for LLML:

- **Where the change landed.** NanoJev’s edit touched 1,024 head weights. On d1-2B, which lacks a separate decision head, the writer produced a rank-nine change to the final block’s feed-forward output matrix. It changed all 15.7 million entries. Rank, parameter count and number of changed entries describe different costs. The latter run publishes the manifest but omits the 25 MB patch payload. [Edit inventory](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-07-typed-decisions-astra/README.md)
- **What the writer was allowed to fit.** On d1-omni the edit gained 16.1 points with local head simulation and 2.8 points under the stricter protocol. Under that stricter protocol, adding the edit to ReAnchor produced the same rounded accuracy as ReAnchor alone. These are individual writer runs. The comparison motivates a deterministic solver baseline and repeated runs before attributing the difference to the writer. [Strict comparison](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-07-typed-decisions-astra/README.md)
- **Whether the input matters.** On generated, balanced procedural decisions, the two models gained 20.0 and 23.1 points on 400 test cases. An option-preference-only control failed to improve either. This is evidence the fitted readouts used record-dependent information. It leaves open whether an edit transfers to a different workflow. [Procedural results](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-04-procedural-decisions/README.md)

**Beyond classifiers.** Seaquest started from an already capable handwritten policy. A validation-selected edit changed 457 weights and raised mean score from 53.3 to 85.6 over 1,000 paired test episodes. The authors also report 135.6 from a continuous writer conversation under the same episode budget in a separate harness. That conversation repaired an earlier failed edit. There was one search seed, so the 1,000 evaluation episodes do not establish repeatability across searches. [Seaquest pilot](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-05-seaquest-gepa-pilot/README.md)

**Generative math remains open for this implementation.** The often-cited MATH-500 increase from 7.9% to 48.1% belongs to the antecedent paper. In the repository’s one-hour, eight-pass GPU pilot the writer retained the original weights. The paired check on 250 problems scored the same weights at 8.4% and 8.8%. That is a useful noise control. [GPU run](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/results/2026-11-04-math500-qwen-vllm-1h/README.md)

## Patterns to implement in LLML

| Pattern | Concrete first application |
|---|---|
| Give each adapter an executable acceptance check | Verify the chosen LFM boundary against the intact model, compare single and batched outputs, attach a channel, detach it, and check restoration. |
| Make candidate changes replayable | Store checkpoint and tensor hashes, cut indices, tokenizer revision, channel origin, calibration document IDs, fitted tensors and the expected replay scores. A recipe and a seed alone leave room for solver and hardware drift. |
| Score internal repair and user-visible behavior independently | For a bridge, record next-token loss, actual task answers, and paired corrections/regressions. Give the baseline the same opportunity to calibrate its answers. |
| Keep the failed attempts | Save the parent, edit, evaluation scope and failing examples. A later proposal can repair a specific regression. Compare a single iterative search against population search at equal forward, token and monetary budgets. |

The first two build on their adapter checks and patch machinery. The last two follow from their calibration comparisons and Seaquest search history. [Adapter checks and run layout](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/README.md) · [Search implementation](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/search.py)

## A research bet we can actually lose

Our bridge pilot already showed partial behavioral recovery after removing four blocks from LFM3. Across 64 held-out passages it recovered 288 of 584 lost correct next-token predictions. We have yet to establish which information it recovered or whether separately sourced channels improve on a single bridge at equal capacity. DSPy-WSP already combines weight edits with output calibration and searches over edit programs. Simply assembling several components would be a weak novelty claim. [Our bridge pilot](LLML_PROGRESS.md) · [Their edit search](https://github.com/cmpnd-ai/dspy-wsp/blob/81b2d1c6ccceb57e6fb7789f31b7e39e57ceaa84/src/dspy_wsp/edit_gepa)

**Proposed test: can two independently built channels restore evidence-sensitive answers after the same four-block cut?** Use naturally occurring passages with two dated events and ask which happened first. Have a reviewer verify the answer, the supporting spans, and a minimally changed companion passage with the dates swapped. Keep each document and its companion in the same split. Include unrelated edits where the correct answer stays fixed. Feed the full passage and question to every system. Gold spans are for evaluation only.

One channel is our fitted residual bridge. A second, rule-derived channel extracts explicit dates and aligns them to token positions. Fit a small projection on training documents to inject that signal at the cut. Require the suffix to produce the answer. Score a standalone parser with event-to-date binding as a baseline in its own right. Otherwise the experiment could reward handing a solved task back to the LLM.

Compare intact model, skipped blocks, mean offset, bridge alone, date channel alone, both channels, and one learned bridge with a matched parameter and fitting budget. Shuffle the date channel across passages as a negative control. Freeze the cut and selection rule before the final document split. Report paired correctness on **both** members of each evidence swap, behavior on unchanged-answer pairs, and general next-token loss on unrelated passages. Bootstrap by source document.

A win requires a paired benefit over the best matched single channel, disappearance of that benefit with shuffled evidence, and acceptable retention on unrelated text under a bound set before evaluation. If a standalone parser solves the supported cases just as well, that favors the parser for those cases. If the channels help only on clean date swaps, the claim is limited to explicit temporal evidence. Transfer to a second task with the evidence channel frozen would be the stronger result. This is a proposed experiment and a distinction from the runs reviewed here. A field-wide novelty claim needs a separate comparison with model stitching, adapters, and modular networks.

