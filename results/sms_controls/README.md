# Reproducing the SMS edit and adding controls

The [original experiment](../library_milestone/sms/report.json) used Qwen2.5-1.5B-Instruct on deduplicated UCI SMS. The [control run](report.json) checked the SHA-256 digests for all three splits and the order of the test labels. Refitting produced a maximum absolute difference of zero from the stored FP32 delta. The measured rank was one.

| Method | Labeled data used to adapt | Held-out macro F1 | Correct | Ham flagged | Spam missed | Mean input tokens |
|---|---|---:|---:|---:|---:|---:|
| Zero-shot | None | 47.40 | 132/256 | 98 | 26 | 84.7 |
| Four-shot | 4 per prompt, 12 across candidate sets | 74.37 | 192/256 | 52 | 12 | 226.7 |
| Q/V LoRA | 64 | 88.67 | 227/256 | 14 | 15 | 84.7 |
| Two output rows | 64 | **92.57** | **237/256** | **5** | 14 | 84.7 |

All adapted methods also used the same 32 development messages for selection. Each split has equal numbers of spam and ham. A production inbox could have a very different mix. Four-shot and LoRA are follow-up experiments on the same historical test split, so treat comparisons as exploratory. The historical standalone child with 20 hand-authored features got 80.78 macro F1 and was the original overall development winner. The 92.57 result belongs to the best development-selected **language-model edit**.

## What changed

1. [Format each message](../../weight_space/language.py) with the instruction `Classify the text. A = ham, B = spam. Answer with one letter.` and the text. After the assistant prefix and `Answer:`, compare only the logits for ` A` (362) and ` B` (425).
2. Collect the 1,536-dimensional final state and both logits on 32 ham and 32 spam messages. Subtract the mean of each logit pair. Target +1.5 for the right answer and −1.5 for the other. Subtract the centered logits from those targets to get the desired corrections R.
3. Set s to the root mean square of the 64 state norms and X to the states divided by s. [Solve ridge regression](../../weight_space/strategies.py) once. The stored delta is the transpose of `X.T @ solve(X @ X.T + 0.1 * I, R) / s`. The two rows point in opposite directions. This is a supervised linear readout correction with a frozen feature extractor.
4. Choose the multiplier from 0, 0.25, 1 and 2 on 16 ham plus 16 spam. The winner was 2. Install `original rows + 2 * delta` on an independent output head so tied input embeddings stay untouched. The delta has 3,072 FP32 entries (12 KiB), and the demonstration installer temporarily clones the whole head. Qwen still runs per message.

## Comparison details

The [runner](../../examples/sms_controls.py) selected the third of three disjoint balanced demo sets and epoch three of three for LoRA. LoRA had 1,089,536 trainable parameters across query and value projections in all 28 layers, rank 8, alpha 16, batch 4, AdamW at 0.0002. We used cross-entropy over the same two answer tokens. We did not run full-model fine-tuning.

The edit fixed 117 baseline mistakes and introduced 12. Against four-shot the counts were 56 and 11. Against LoRA they were 15 and 5. Nine of the ten net additional correct answers over LoRA were legitimate messages spared from the spam folder. This single seed does not establish a general advantage. A competitive follow-up should include a bias-only calibration, a standalone linear probe on exactly the same hidden states, several prompt and LoRA settings, and fresh splits with natural prevalence.

Run from the repository root with the local model, splits, CUDA, and a fresh output directory.

```sh
python -m examples.sms_controls results/sms_controls_repeat
```
