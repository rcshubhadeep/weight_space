# LLML lab 01 · From a program to a small network

**Question.** Can a task author change a declarative rule and get an executable neural network whose behavior follows the change on previously unseen streams? This lab isolates the compiler backend. The input is a stream of known token classes. The output is a binary decision after the last token.

## Run and inspect

From the repository root in the project's GPU environment:

```powershell
.\.venv\Scripts\python.exe -m examples.llml_state_lab
```

In a Jupyter kernel using that environment, with the repository root on the Python path:

```python
import torch
from examples.llml_state_lab import Program, BEACON, MENTION, CompiledCell, lab

cell = CompiledCell(MENTION).cuda()
ids = {t: i for i, t in enumerate(MENTION.tokens)}
streams = [["QUOTE", "ALERT", "QUOTE"], ["QUOTE", "QUOTE", "ALERT"]]
print(cell(torch.tensor([[ids[t] for t in row] for row in streams], device="cuda")))
# Expected: False, True
print(cell.gates, cell.destinations)
```

## Derive the weights

For each pair (current state i, input token j), emit one unit that computes ReLU(state[i] + input[j] - 1). With one-hot state and one-hot input, exactly one unit fires. The second matrix maps that unit to the destination named by the source program. Starting from a one-hot state, each step yields another one-hot state. Induction gives equality with the transition table for every finite sequence, including the empty sequence. All active values are zero or one. The network's inference loop only passes the state and next token through fixed tensor operations. The table interpreter is a separate correctness oracle.

The dense implementation allocates one gate per state-token pair. A direct table lookup is simpler and more economical for a standalone deterministic state machine. The engineering reason to explore a tensor implementation is composition with other tensor components.

## Your experiment

Add a third token called `reset` to BEACON. On a reset, both states should go dark. First predict the answer on `pulse, reset, pulse` and on `pulse, pulse, reset`. Define a new Program in your notebook and call `lab(your_program, "cuda")`. Change only the source declaration and leave the compiler alone. Inspect which columns of the destination matrix encode the reset. Then deliberately swap one of those destinations in the compiled cell and find the shortest stream on which it disagrees with the interpreter.

## What to test after the backend

Feed the quotation program actual sentences through an explicit lexical front end. Start with ASCII quotes and the literal word “alert”, define token boundaries, and score paired sentences that move “alert” inside or outside a quotation. Replace the literal trigger with a contextual category only once you have examples where literal matching fails. Measure lexical grounding errors separately from state-tracking errors. Disclose whether each component came from authored rules, corpus counts, fitted labels, or pretrained weights. This makes the meaning of “training-free” inspectable.

[Runnable lab](../examples/llml_state_lab.py)

## Design note for future LLML experiments

A **Neural Program** describes a computation with named inputs and outputs. A **knowledge channel** contributes a signal to that computation. Its **weight origin** records how the tensors behind that signal were produced. Lab 01 implements the rule compiler. The wider interface below is a design sketch.

| Weight origin | What produces the tensors | What to record |
|---|---|---|
| Rule-derived | A compiler translates an explicit rule into weights | Rule, compiler version, assumptions for exact behavior |
| Corpus-derived | A program counts or aggregates observations | Corpus, statistic, encoding |
| Pretrained | A component imports weights from an existing model | Checkpoint and selected tensors |
| Solver-fitted | A numerical solver estimates weights from constraints or examples | Objective, fit inputs, preservation constraints |
| Directly LLM-authored | A larger model emits the numeric weights for a specified architecture and task | Task description, architecture, author model, generated tensors, evaluation inputs and any feedback shown to the author |
| Pretrained block composition | An adapter assembles ordered layers of existing models and optional bridges | Revisions, block order, shapes, tokenizer, calibration and bridge provenance |

A rule or solver whose source code was written by an LLM still has rule-derived or solver-fitted weights. A directly authored tensor later refined by a solver has two recorded stages. Repeated feedback to the author makes those evaluation examples development data. Reserve fresh cases for the final test.

For a first composition, have an urgency scorer emit one score per token and a compiled quotation rule emit one Boolean per token. A decision can require an above-threshold score outside quotation marks. The trace for a missed alert can then show whether the phrase scored too low or the quotation rule excluded it. If a solver changes the rule weights themselves, recheck the transition contract before claiming the original guarantee.
