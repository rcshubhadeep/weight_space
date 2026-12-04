# Mixed-origin weight study: protocol before scoring

Use LFM3-1.7B at ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7. Freeze the existing combined final-block patch at the original 0.25 BoolQ + 1.0 SST-2 setting. No new examples enter its solve. Test on newly authored operational memos with altered facts and experience reports about services/products with altered outcomes. Each scenario has a positive and negative version. Evaluate both A/B assignments for every version. These are new task-author materials; novelty relative to foundation-model pretraining is unverifiable.

The independent writer is the Codex assistant in this session. Before seeing student outputs it specifies the following numeric 2-by-4 tensor in a fixed vocabulary basis (No, Yes, negative, positive; all with leading spaces). Rows correspond to A and B:

    [+0.50, -0.50, +0.50, -0.50]
    [-0.50, +0.50, -0.50, +0.50]

Multiply by the four pretrained output rows and add the resulting two updates only to the output rows for A and B. Use a separate output weight when embeddings are tied. The hypothesis is that the model's latent semantic preferences can help its letter decisions even after fitting the final feed-forward layer. The sign convention favors the original label assignment, making reversal a deliberately adverse control. Report the tensor as directly authored coefficients in a pretrained basis. No practice feedback, optimization, routing, or fitted tensor values enter the writer edit.

Run original, fitted only, writer only and both, with the same prompts. Primary outcome: per task, count scenarios where the model handles both text versions under both answer assignments (four decisions). Also report original/reversed accuracies and all-item accuracy. Compare paired gains/losses against base and the better single edit. Resample scenarios within task for descriptive uncertainty. Protect the base checkpoint and measure an unrelated next-token control. Check exact normalized text overlap against the available BoolQ and SST-2 training and validation text.

Proceed to library implementation and additional applications only if the fitted edit beats base on the primary outcome in each shifted task, the combined edit beats both singles on the primary outcome in each, and unrelated greedy predictions change on at most one of ten fixed control prompts. Small positive counts would justify replication before claims of generality. This protocol and cases were fixed locally before running inference; there is no external preregistration.
