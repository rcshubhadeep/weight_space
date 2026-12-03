# Compiling exact finite responses into LFM3

## Contract and result

Specify four literal beacon prompts, two receipt strings, and the EOS token. Preserve the original first four greedy tokens on three designated prompts. The compiler reads Liquid's hidden states and writes a removable update to 13 output-head rows. At inference the branch applies the same linear map to every hidden state. It has no string matcher, decoding constraint or task router. The frozen input embedding remains independent of the output-only branch, including when the base checkpoint ties its embedding and head weights.

The unedited model matched zero receipts. The exported and reloaded 106,744-byte update generated all four complete receipts including EOS through the model's greedy generation API. Across the 30 prescribed next-token positions, the smallest measured target lead over any vocabulary competitor was 3.9921875 logits. All 12 designated preservation positions reproduced the base choices. Removing the branch restored the four original output prefixes. The prefix constraints are the fitting examples. This is a finite behavior specification, with no accuracy or paraphrase-generalization claim.

## Why it works

For each prescribed response prefix, store the final hidden state h obtained by running the frozen backbone on the prompt followed by the specified prefix. Include the EOS decision. Stack these hidden states as the rows of H. At a target prefix with desired token t and base logits z, set D[i,t] to max(0, 4 + max_{j != t} z[j] - z[t]). All other requested logit changes at that prefix are zero. For protected prefixes set the entire row of D to zero. Only vocabulary columns targeted at least once need storage.

When H has full row rank, choose the head correction W such that W-transpose = H-pseudoinverse times D. Multiplying by H gives H W-transpose = D. Every alternative solution differs by a component in the null space of H, orthogonal to the pseudoinverse solution, so this is the unique minimum-Frobenius-norm update for those exact shifts. The solver rejects a rank-deficient matrix. In this run its condition number was 64.55.

At the initial prefix the target wins the full-vocabulary argmax. If every previous target won, the next input is exactly the next prescribed prefix. Because the edit is output-only, the hidden state for that prefix is unchanged and the next target also wins. Induction carries the guarantee through EOS. This real-arithmetic argument assumes deterministic greedy decoding without score-changing decoding rules. Separately, live finite-precision generation verified these four trajectories. Bounds on unlisted inputs and minimum norm among all possible margin-satisfying edits are open.

## Replication

Use the existing LFM3 research environment. From the repository root:

```powershell
$model="$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
$env:HF_HUB_OFFLINE='1'
$env:HF_MODULES_CACHE=Join-Path (Get-Location) '.venv/hf-modules'
.\.venv\Scripts\python.exe -m examples.protocol_compiler --model $model
```

[Compiler and literal specification](../examples/protocol_compiler.py) · [Frozen token-level results](../results/2026-11-25/protocol_compiler.json)
## Does the beacon rule transfer?

A frozen-patch audit scored all combinations of two initial states, pulse counts one to twelve, and four sentence frames. We defined the intended extension as toggling the state on every pulse. All four fitted examples agree with this rule, although many other rules also fit four examples. Every target must be generated exactly and terminate with EOS. Greedy decoding allows at most twelve new tokens. The four-example prompt control prepends the original instructions and replies to the unedited model. It uses the same exact-match criterion.

| Suite | Inputs | Base exact | Four-example prompt exact | Patch exact | Patch emitted opposite receipt |
|---|---:|---:|---:|---:|---:|
| Fitted | 4 | 0 | 0 | 4 | 0 |
| New wording only | 12 | 0 | 1 | 2 | 2 |
| New count only | 20 | 0 | 0 | 8 | 6 |
| Both changes | 60 | 0 | 1 | 9 | 9 |

On the 92 new prompts, the patch produced an exact receipt on 36, with the correct one on 19. A constant valid receipt would score 46/92 because the test is balanced. The base model without examples lacked the arbitrary codebook. All ten unrelated prompts retained their original generated prefixes up to twelve tokens. This checks local spillover and leaves general capabilities unmeasured. Different prompts reuse the same underlying cases and their outcomes should not be treated as independent trials.

Replicate with `python -m examples.protocol_generalization --model $model` in the same environment. [Per-prompt outputs and controls](../results/2026-11-25/protocol_generalization.json)
