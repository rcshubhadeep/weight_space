# Can a small network show us where it went wrong?

Imagine an inbox that should flag a new alert. One message says **The screen said "alert" yesterday.** Another says **The screen was clear yesterday. Alert!** Both contain the same word. In the first, someone is quoting it. In the second, someone is raising it. For this lab we chose a small, precise task: tell us whether the word appears inside quotes, outside quotes, or in both places.

We built a network that remembers whether a quotation is open. We can watch that memory change as it reads. Then we deliberately broke one rule: the closing quote leaves the quotation open. The network still looks fine when it reads the first quote. It goes wrong at the second quote. Only later, when it sees the alert, does it give the wrong answer. **We can point to the moment the mistake began, even when the answer looks wrong several words later.**

That is the achievement behind the notebook. The inbox is an illustration. The actual experiment gives the network three kinds of input: a quote, a match, or something else. Recognizing urgency in ordinary messages would require its own evidence.

## How a rule becomes weights

The author supplies a transition table. For each current state and incoming event, the table names the next state. The compiler gives every pair a unit computing `ReLU(state[i] + token[j] - 1)`. The state and token each have one active entry, so exactly one pair fires. A second matrix routes it to the specified destination. The weights stay fixed while the state changes. Starting in the declared initial state, repeating this step follows the table for every finite stream under that encoding. The notebook decodes the destinations from the actual weight matrix. [Compiler and derivation](LLML_LAB_01.md)

## How two decisions share one piece of knowledge

The quotation channel emits one Boolean after each token. A second channel tests whether the same token is a match. The scanner combines those two values and remembers whether it has ever seen a match in each context. A record can therefore set both flags. When a record arrives in chunks, the scanner carries its state across them. Starting another record resets the state. [Streaming implementation](../examples/llml_stream_lab.py)

| Check | Result | What it establishes |
|---|---|---|
| Compare the unquoted flag with an independent table interpreter | Agreement on all 9,841 possible streams of lengths zero through eight | The composed output reproduces the reference on that entire finite suite. |
| Split the notebook’s five-token example at every boundary, including an empty chunk | All six splits produce the same two flags | A transport boundary can fall between the quote and its match in this example. |
| Read 872 SST-2 movie reviews in bounded Parquet batches | 117 reviews contain an unquoted literal “film”, zero contain a quoted match | The scanner consumes real records. These are occurrence counts under an ASCII double-quote encoder. |

## What we can explain and debug today

For one short record, the notebook displays the current quote state, match signal, and both accumulated decisions. It uses the real cell step for the state and replays each prefix through the real scanner for the flags. This makes a trace easy to audit at quadratic cost in record length. For the deliberately broken machine, a search ordered by length finds **QUOTE QUOTE MATCH**. Its second state and its third-token decision expose the faulty transition. [Executed notebook](../notebooks/llml_02_explain_debug.ipynb)

The general Neural Program builder, a one-pass trace interface, graph-wide weight provenance, and adapters for executing selected pretrained blocks remain design work. The labs demonstrate their foundations on concrete programs. [API sketch](LLML_API_01.md)

## Moving from exact rules to judgments

A movie review can praise the actors and still pan the film. Our next question is whether paying extra attention to what follows “but” helps a classifier recognize the reviewer's overall opinion. Earlier project work already produced two reusable signals: word and phrase frequencies from labeled reviews, and a sentiment direction fitted to pretrained token embeddings. Together they scored 717 of 872 validation reviews correctly. We can reuse those weights, add one explicit language rule, and count exactly which decisions it fixes or breaks. [Earlier sentiment benchmark](SST2.md)

## Experiment 3 · Did the reviewer like the movie?

Consider this invented review: **“The opening dragged, but I loved the ending.”** A reader might give extra weight to the second thought. We tested that intuition on real reviews with a fixed rule. Score the whole review. If a standalone “but” occurs and a word follows it, also score everything after the last “but”. Average those two scores. A positive margin predicts a positive review. For all other reviews, use the original score.

| Signal | Where the weights came from | What runs on a review |
|---|---|---|
| Lexical sentiment | Smoothed class frequencies of individual tokenizer IDs and adjacent pairs in labeled training text | Look up the terms present and aggregate their evidence. |
| Embedding sentiment | Frozen LFM3 input embeddings followed by a ridge direction fitted on training labels | Look up the exported scalar for each token and take the mean. |
| Whole-review sentiment | The earlier calibration split selected a 75% lexical mixture after scaling the component scores | Combine the two signals and subtract the saved threshold. |
| Contrast | An authored text rule and a fixed 50/50 average, chosen before running this comparison | Reuse the same frozen scorer on the trailing clause. |

| On the same reviews | Whole review | With contrast |
|---|---:|---:|
| All 872 reviews | 717 correct (82.2%) | 719 correct (82.5%) |
| 108 reviews where the rule applied | 83 correct | 85 correct |
| 764 remaining reviews | 634 correct | 634 correct |

The small aggregate change hides **eight corrections and six regressions**. Two examples show how to read that result. The numbers below are signed decision margins, with zero as the cutoff.

| Validation row | What the reviewer says | Whole | After “but” | Combined | Outcome |
|---|---|---:|---:|---:|---|
| 280 | The work is good enough to survive weak productions and even this movie adaptation. | −0.106 | +0.615 | +0.254 | Corrected to positive |
| 96 | The critic mocks the script and guesses that spray cheese and underarm noises helped produce it. | −0.108 | +0.302 | +0.097 | Changed to positive in error |

Row 280 uses the construction “not only … but even …”. The rule helped despite that being a different construction from the imagined change of opinion. In row 96, the trailing clause continues the mockery. The trace identifies the positive clause score that reversed the decision. It leaves open which words made the scorer miss the sarcasm.

This run reused the existing model and its previously evaluated validation split, with no new fitting. It isolates the effect of adding the rule to that scorer. Two more correct decisions on one familiar split give little basis for expecting a gain elsewhere. A follow-up could label the role of “but” on development reviews, then compare the fixed rule and a selective version on fresh documents.

To reproduce the paired counts and the first correction and regression, run the following from the repository root with the saved SST-2 benchmark artifacts and the local validation Parquet. The earlier benchmark documents how to generate those inputs. [Experiment code](../examples/llml_review_contrast.py) · [Artifact preparation](SST2.md)

```powershell
.\.venv\Scripts\python.exe -m examples.llml_review_contrast
```

## Experiment 4 · Can we remove four layers from a language model and repair the gap?

We took out four consecutive blocks in the middle of LiquidAI LFM3-1.7B. The rest of the model still had to predict the next token of real passages. Simply passing the signal across the gap cost the model 584 correct predictions. A small fitted replacement won back 288 of them.

| Model | Correct next token / 4,096 | Same first choice as intact | Mean negative log likelihood (lower is better) |
|---|---:|---:|---:|
| Intact, 24 blocks | 1,675 | 4,096 | 3.3013 |
| Skip blocks 10–13 (zero-based) | 1,091 | 1,842 | 4.6032 |
| Replace the four blocks with a rank-32 residual bridge | 1,379 | 2,439 | 3.6941 |

We kept the prefix, suffix, and vocabulary head frozen. On 64 distinct BoolQ training passages we observed the input and output of the missing span. We centered the difference, estimated its dominant directions with randomized PCA, and ridge-fitted a map from the input to 32 residual coefficients. At inference each token's state crosses the gap through an identity path plus the predicted correction and mean offset. The replacement can reuse context already present in that state. Its own computation mixes no information across positions.

We compared all three models on the first 65 tokens of 64 distinct validation passages, scoring 64 next-token predictions per passage under the same true prefix. Exact validation passages were excluded from the fitting pool. Sampling used seed 317 and required at least 65 tokens. No test answers or question labels entered the fit. Relative to the skip, the bridge lowered mean negative log likelihood on all 64 passages and recovered 70% of the average loss increase. It still disagreed with the intact model's first choice at 1,657 positions.

This is one cut, one checkpoint, and short prefixes with the cache disabled. It demonstrates partial recovery of next-token prediction. Speed, long-form generation and passage-based question answering require separate measurements. A mean-offset-only control would distinguish the contribution of the learned token-dependent map from that of its constant correction.

The script prints the checkpoint revision and metrics. Run it from the repository root in the project environment with the local LFM3 snapshot and BoolQ files available. [Experiment code](../examples/llml_block_bridge.py)

```powershell
$env:HF_MODULES_CACHE = (Resolve-Path .venv/hf-modules).Path
$snapshot = "$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
.\.venv\Scripts\python.exe -m examples.llml_block_bridge --model $snapshot
```
