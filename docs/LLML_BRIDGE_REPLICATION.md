# Can the same bridge repair Qwen, Liquid and SmolLM2?

The experiment asks two questions. Does a fitted bridge recover next-token likelihood after removing a contiguous span of blocks? Does it also recover correct answers when the evidence in a passage changes?

| Backbone | Intact loss | Skip | Mean offset | Fitted bridge | Loss increase recovered by offset / fitted |
|---|---:|---:|---:|---:|---:|
| Qwen, 4,329 scored tokens | 2.117 | 2.507 | 2.455 | 2.439 | 13.5% / 17.6% |
| Liquid, 4,243 scored tokens | 3.104 | 4.388 | 3.833 | 3.547 | 43.2% / 65.5% |
| SmolLM2, 4,434 scored tokens | 2.029 | 2.573 | 2.530 | 2.424 | 8.0% / 27.4% |

The fitted correction beat the mean offset on 59/64 Qwen passages and 58/64 Liquid passages. Its incremental effect over that simple control was 4.1 percentage points of the original loss gap on Qwen and 22.3 points on Liquid. Intact Qwen solved 1/18 complete original/swap ordering pairs; intact Liquid solved 4/18. Both fitted bridges solved zero, as did both skip and offset controls. Both intact models and all repair conditions scored zero complete deadline pairs. These task floors make the deadline result uninformative about repair. On SmolLM2 the fitted bridge beat the offset on all 64 passages and added 19.5 percentage points of recovery. Every SmolLM2 condition, including intact, solved zero complete pairs on both temporal tasks. [SmolLM2 measurements](../results/bridge_replication/smollm2.json)

We removed five of Qwen2.5-1.5B-Instruct's 28 blocks (zero-based 11–15) and four of LFM3-1.7B's 24 (10–13). SmolLM2-1.7B-Instruct also has 24 blocks and used the same cut as Liquid. All three backbones stayed frozen. On the same 64 BoolQ training passages we observed 4,096 token positions per model. We estimated 32 principal directions of the missing change in hidden state, then ridge-fitted their coefficients from the input to the cut. The offset control adds only the average missing change. The fitted bridge adds that same offset plus the input-dependent correction. Rank and fitting budget are shared; the different hidden widths imply different parameter counts.

The evaluation uses the first 48 whitespace-separated words of the same 64 validation passages. Model-specific tokenization means position counts differ. We compare the share of each model's own loss increase recovered, computed as (skip − fitted)/(skip − intact). Next-token losses are in nats per native token. Training excludes all exact validation passages. The next-token test also excludes the 18 passages used for the separate temporal task. No test passage was used to choose rank, cut or solver settings. The temporal questions are the earlier controlled ordering and deadline tasks, each scored on both the original passage and a version with the two years exchanged. Weak intact performance limits what that test can establish.

Run from the repository root with local model snapshots, the repository research environment and the local BoolQ files:

```powershell
$env:HF_MODULES_CACHE = (Resolve-Path .venv/hf-modules).Path
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -m examples.bridge_replication qwen artifacts/qwen2.5-1.5b-instruct
$snapshot = "$env:USERPROFILE/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/ac2586a34f1a1c03329dbdcdefabd8b6478ddaa7"
.\.venv\Scripts\python.exe -m examples.bridge_replication liquid $snapshot
.\.venv\Scripts\python.exe -m examples.bridge_replication smollm2 artifacts/smollm2-1.7b-instruct
```

The [runner](../examples/bridge_replication.py) records checkpoint revisions, source-passage digests, per-passage loss sums, per-question choices and fitted tensors for all three models. Runs use FP16 backbones, float32 fitting, seed 407, and disabled caches. One cut and seed per model support a comparison of these three configurations only.
