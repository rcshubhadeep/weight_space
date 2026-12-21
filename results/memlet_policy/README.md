# When a memory protects yesterday's policy

A team changes where it sends PDF bugs on managed devices. The agent continues to recommend yesterday's queue. When corrected, its own safeguards sometimes reject the new answer because they still require the old one.

Experiment 03 simulated that change with 240 real Firefox bug titles and synthetic queue decisions. The new Memlet correctly routed **110 of 144** future issues, up from 77 with our earlier network. A simpler ridge model fitted separately by deployment got **115**. On the changed rule, the Memlet got **1 of 15**. The [offline gate](../../docs/MEMLET_POLICY.md) failed. No paid calls or private data were used.

![Comparison on all cases, stable policies and the changed policy](policy.png)

## What the agent could see

Each case supplied a title and a simulated deployment flag. Four opaque queue IDs never appeared in the input. The correct destination depended on the original Firefox component and deployment. Managed devices exchanged the address bar and bookmarks assignments. After 120 cases, only the managed PDF destination switched, from Q2XR to Q9VT. The hidden routing key and switch date were unavailable at prediction time.

We used 64 history cases, 32 development cases and 144 scored decisions with subsequent feedback. The last 120 issues came from a later year, so the shift coincides with different titles as well as a policy change. The 105 unaffected cases help interpret this difference. A literal queue matcher always abstains. A constant queue got 36/144. The expected rate under random queue permutations is 25% for a history-blind predictor. We did not measure frontier zero-shot accuracy. One synthetic policy and 15 affected cases cannot establish general behavior on real teams.

## Paired results

| Method | Total /144 | Before /24 | Stable after /105 | Changed after /15 |
|---|---:|---:|---:|---:|
| Constant | 36 | 6 | 30 | 0 |
| Frequency | 43 | 2 | 26 | 15 |
| Hashed ActionMemory | 77 | 10 | 60 | 7 |
| Nearest history item | 105 | 19 | 82 | 4 |
| Four-neighbor vote | 107 | 21 | 81 | 5 |
| Shared linear ridge | 89 | 18 | 69 | 2 |
| Ridge per deployment | **115** | 23 | 86 | 6 |
| Frozen initial Memlet | 108 | 22 | 85 | 1 |
| Updated with centroids alone | 113 | 23 | 87 | 3 |
| Updated with Qwen descriptions | 110 | 22 | 87 | 1 |

Relative to the hashed MLP, the new program fixed 47 and broke 14. Several components changed together. This gain cannot be attributed to Qwen's descriptions. Removing the descriptions while keeping Qwen embeddings improved the score by three. Against context-specific ridge, the full Memlet fixed six and broke eleven. The frequency control followed the most common action, which happened to be the new destination for every changed case.

## Why the gate failed

- **Accuracy.** The Memlet lost to context-specific ridge by five. All five net misses were accounted for by the changed subset. The other 129 cases were tied in aggregate.
- **Locality.** After each error we withheld that correction in a parallel replay for up to ten later decisions. None of the 32 related or 283 unrelated comparisons changed the winning action. These windows overlap. The gate required a positive net gain on related cases. Zero unrelated losses alone is insufficient.
- **Preservation.** Of 34 proposed corrections, 17 passed. Of the 14 misses on the changed policy, ten were blocked. Five were blocked solely by outdated managed-PDF validation examples, two by both outdated and other examples, and three by other examples only. All four accepted updates on this rule still fixed the exact original example at the end. This shows retention of specific corrections, with no observed short-window transfer. The [audit](audit.json) identifies each veto without modifying any decision. Removing the safeguard has not been tested.
- **Advice.** A median development margin threshold of 0.5072 returned optional advice on 78/144 decisions. Of these 68 were right. Outside the changed subset it was right 68/71 times. On the changed subset it spoke seven times and was wrong all seven times. A margin alone is an unreliable signal when the policy changes. This is selective prediction, without probability calibration or a downstream LLM test.

## Who wrote the weights?

Local Qwen2.5-1.5B-Instruct encoded the title at the last token of a feature prompt and wrote [eight short descriptions](encoder.json), one per deployment and observed action, using only the 64 initial examples. It never saw the hidden policy. A shared PCA projection fitted on those 64 titles reduced the normalized representation to 48 coordinates after centering and projection.

[PolicyMemlet](../../weight_space/policy_memory.py) combines each normalized group centroid with its encoded description and normalizes the sum. These eight directions are ReLU detector weights. Only the current deployment's four detectors and 48 residual inputs activate. An identity mapping supplies the initial output weights for those detectors. A unit-penalty ridge solve fits a residual around that prior. On each mistake, a rank-one edit raises the target score after projecting the input away from eight recent correct anchors. Overlarge updates and regressions on the fixed validation bank are rejected. The compiler generated language once. The solver wrote the numeric weights. The earlier hashed MLP alone was retrained by backpropagation.

The saved [initial replay](start.safetensors) and [final](end.safetensors) programs are 3,520 bytes each. The CPU readout averaged 0.15 ms on cached vectors. Inference from text also requires the 301,280-byte [projection](projection.safetensors) and roughly 3.09 GB of shared Qwen weights. Batched title and phrase encoding took 2.39 seconds locally, excluding model loading. Updating requires separate anchors and validation examples. Compact weights do not establish privacy.

## Run it

From the repository root with the [local Qwen checkpoint](../../docs/LIBRARY_QUICKSTART.md) and CUDA, try the final program. A return value of None means abstain. The caller keeps the complete action list.

```python
from examples.policy_encode import advise_titles

print(advise_titles(["PDF viewer shows blank pages",
                     "Bookmarks missing after restarting Firefox"], "managed"))
```

The [episode manifest](episodes.json) uses zero-based indices, component order from [the generator](../../examples/policy_data.py) and action order from the [summary](summary.json). The [predictions](predictions.json) contain predicted action indices, margins and update status. The [paired history](locality.json) records the correction comparisons. The guard [audit runner](../../examples/policy_audit.py) verifies exact final weights. Reproduction needs the pinned local Bugzilla snapshot. The public data fetcher can return changed records, so the generator checks its hash. Rerunning these commands writes fresh results in this directory.

```sh
python -m examples.policy_encode
python -m examples.policy_hashed
python -m examples.policy_replay
python -m examples.policy_audit
python -m examples.policy_chart
```

A follow-up should compare timestamped policy replacement and recurring exception detection against simple recency-aware ridge on a fresh stream. Separate explicit policy changes from isolated corrections before retiring earlier protections.
