# LLML API sketch 01 · Composing two knowledge channels

Design proposal, 2 December 2026. The code below is proposed Python syntax. Lab 01 remains the runnable starting point.

The installable classification library now supports written child weights, numerical fitting, development-set strategy selection and reversible answer-row edits. Its quickstart includes working examples for your own data. [First milestone](LIBRARY_QUICKSTART.md)

## The first user story

I want to recognize an ALERT outside quotes. I also want to see which token caused the decision, and reuse the quotation channel in another program. Start with symbolic tokens so we can check composition independently of tokenization and language understanding.

```python
p = NeuralProgram("unquoted_alert")
tokens = p.input("tokens", alphabet=("QUOTE", "ALERT", "OTHER"))

inside = p.channel("inside_quote", Toggle(on="QUOTE"), inputs=tokens)
alert = p.channel("is_alert", Equals("ALERT"), inputs=tokens)
p.output("flag", any_token(alert & ~inside))

model = p.compile()
model.run(["QUOTE", "ALERT", "QUOTE"])           # {"flag": False}
model.run(["QUOTE", "QUOTE", "ALERT"])           # {"flag": True}
model.explain(["QUOTE", "ALERT", "QUOTE"])       # per-token trace below
```

Toggle starts false and emits its state **after** consuming each token. Equals emits a Boolean at the same token position. Both outputs retain the input's time axis. Boolean operations combine corresponding positions and any_token reduces the sequence to one Boolean. Empty input yields false. An unmatched quote keeps the remaining tokens inside. Each run starts with fresh state. Unknown tokens raise an error.

| Token | inside_quote | is_alert | is_alert & ~inside_quote |
|---|---:|---:|---:|
| QUOTE | true | false | false |
| ALERT | true | true | false |
| QUOTE | false | false | false |

## Boundaries of the API

- **NeuralProgram** declares named data flow. Channel declarations return references to their outputs. Passing one reference into another channel establishes a dependency. Recurrence lives inside the stateful channel.
- **compile** resolves the graph, checks compatible token alphabets, element types and time axes, and produces the executable. A sequence of Booleans and a scalar decision have distinct types.
- **run** computes named outputs. **explain(input)** exposes intermediate values from that same computation. **explain()** describes graph wiring and the origin of weights.
- **test(cases)** compares named outputs against supplied expectations. A failure includes a reproducing input. Test labels are invisible to compilation.
- **Weight origin** belongs to the implementation behind a channel. Rule compilation, corpus counts, pretrained weights, numerical fits, and direct LLM authorship can supply implementations. A future refinement operation should name its target channel and fitting inputs and record both stages. Every implementation promising the same output contract can be compared under the same consumer.

## First implementation test

Use the existing MENTION state machine as the independent reference. Lab 01 exposes its final decision; a composable quotation channel needs a per-token state readout. Reuse the existing transition step for that readout. Compare the composed decision with MENTION on all 9,841 streams through length eight, then reuse the identical scope channel for a second output: whether an alert occurred **inside** quotes. A stream with alerts in both contexts must set both flags. Verify reset between calls and compare trace and run outputs. This tests reuse and alignment before adding a solver, author model or orchestrator.

[Runnable first lab](LLML_LAB_01.md)
## Revision 2 · Streaming, model adapters and evaluation

### Vocabulary for the API

| Term | Definition |
|---|---|
| Neural Program | Named graph of inputs, knowledge channels and outputs, with a declared execution contract. |
| Input | Schema for one or more fields of a logical record. A source supplies records matching the schema. |
| Source | Iterator of records or bounded record batches, such as Arrow RecordBatches from Parquet. |
| Alphabet | Stable mapping from symbolic events to integer IDs. Finite rule machines need this mapping. Raw text and pretrained tokenizer IDs have their own schemas. |
| Encoder | Transforms an input into events or tensors. Declares token boundaries, alignment, unknown-event policy and tokenizer revision where relevant. |
| Knowledge channel | Named computation emitting a typed signal, scoped to a token or record. Multiple consumers can reuse the same output. |
| State | Per-record memory carried across time, reset at the next record. A chunk is a transport boundary within a record. |
| Weight origin | Provenance of a tensor or reused block. A refinement records an ordered chain of origins. |
| Model adapter | Architecture-specific code that exposes compatible pretrained components under explicit tensor and state contracts. |
| Calibration | Choosing a layer, bridge, threshold or mixture on a development split. A fitted bridge records its own solver or training provenance. |
| Trace | Observed intermediate values and their positions from an execution. An explanation combines a trace with static wiring and weight provenance. |

### Input contract

Declare the schema once. Keep corpus access outside the compiled graph. A Parquet source can iterate bounded Arrow batches; a notebook can supply a generator. Each record has a boundary. Splitting its already-encoded event stream into chunks must preserve its output, including at an empty chunk. Fresh records start with fresh state. A future batched runner needs stable record identifiers or explicit reset masks if it interleaves streams. A full text encoder consuming byte chunks must buffer incomplete words and UTF-8 characters. Lab 02 tokenizes complete record strings. It tests chunking after tokenization.

Trace only selected records or stream trace rows to a sink. Collecting every activation would defeat bounded input consumption. A symbolic alphabet can reject unknown IDs or map raw input to an explicit OTHER event. A pretrained channel owns its tokenizer vocabulary. Combining its subword scores with word-level rules requires a declared alignment, such as character offsets and a pooling policy.

### Sixth weight origin: pretrained block composition

An imported embedding table uses pretrained tensors. A composed channel also specifies **which executable layers run, in what order, and how their states pass between them**. Record checkpoint revisions, ordered blocks, pooling and any bridge. A design example is an LFM prefix followed by an independently fitted sentiment readout. Locating a useful layer by probing and successfully transplanting it into a new network are separate experiments.

Start with one LFM adapter exposing a contiguous prefix, known hidden width, attention mask, token positions, cache semantics, precision and tokenizer. First check parity against the same cut in the intact model. For layer selection, compare candidate representations with identical probe budget and data splits. Select on calibration, freeze the choice, and score new records against simple lexical features and the intact backbone. The existing [role probe](ROLE_PROBE.md) can inform candidate depths. For cross-checkpoint composition, equal hidden widths alone say little about the meanings of their coordinates. Require an explicit bridge and independent checks before claiming compatibility. The generic graph should know tensor contracts; only the adapter should know model-specific layer names.

### Real data belongs in the research loop

For supervised routing, the common unit is a named representation at a specified checkpoint, depth and token position. A fitted classifier can consume that representation directly. A fitted bridge can instead supply a correction to a declared position in another model. The experiment runner can compare both against the recipient's own fitted correction on identical records. Training estimates weights, development selects depth and solver settings, and an independent test measures the selected program. The result should identify the backbones required at inference, the evaluation split, corrections and regressions. A layer replacement would additionally need a contract for every token crossing the cut, including positions, masks and any generation cache. The late routing bridge consumes only the last prompt position. The [whole-block prototype](LLML_PAPER_DRAFT.md#can-one-frozen-donor-block-replace-a-liquid-block) instead passes every Liquid position through a donor decoder block. Its current execution contract covers causal full-sequence scoring with right padding, native donor rotary positions and caching disabled. [Standalone and bridge comparison](LLML_PAPER_DRAFT.md#does-the-second-backbone-earn-its-cost)

[Lab 02](../examples/llml_stream_lab.py) is a streaming prototype and a first corpus check. It reuses quotation state to count reviews with a literal match inside and outside ASCII double quotes, scanning the SST-2 validation Parquet one bounded batch at a time. This is a test of data handling and tokenizer assumptions. Sentiment labels do not measure quotation accuracy. The lab uses symbolic rules and a direct equality channel. The general NeuralProgram builder, model adapters and automatic layer selection are proposed interfaces.

For a semantic pilot, hand-label naturally occurring sentences with cue spans, speaker and expected decision before selecting thresholds. Keep related documents together when splitting. Compare lexical, pretrained-layer and composed variants on identical examples. Record per-item corrections and regressions, throughput, peak memory, and a trace for errors. Release shareable examples or dataset identifiers with the evaluation. A channel earns its place by helping on held-out natural data and remaining understandable on the small deterministic suite.

Run `python -m examples.llml_stream_lab` with PyTorch CUDA, PyArrow (pinned in requirements/research.txt), and the local SST-2 validation file. The 872-review scan counted 117 records with an unquoted literal “film” and zero with a quoted match under this ASCII-quote encoder. Quote conventions and the literal cue determine these counts. The exhaustive symbolic suite checked 9,841 streams.
