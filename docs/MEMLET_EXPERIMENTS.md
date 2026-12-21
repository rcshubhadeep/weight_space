# When should an agent execute a learned memory?

Revised protocol for Internal-dashboard, 14 December 2026. Run **02 first**. A **Memlet** is a separately executable learned function. The **temporal memory graph** holds scoped, dated evidence and relationships, including links to Memlets. Keep exact values in access-controlled records. Let learned functions compete for decisions such as which records merit attention.

## 01 · Can an agent read less history and still answer correctly?

Prediction recorded before evaluation — structured recall will match or beat structured recall with a neural reranker on exact updates. We expect lower prompt volume than full history. One query per history may make compilation more expensive overall. Equal observed scores alone cannot establish equivalence.

Use all 78 knowledge-update cases from [LongMemEval Oracle](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned), including six abstentions. Each independent history contains two relevant sessions. This isolates update handling under oracle retrieval. It cannot measure long-term user learning or search through unrelated sessions.

1. Sort by SHA-256 of the UTF-8 question ID. Meter the first eight paired cases before scaling. Freeze prompt templates, compiler, scorer and model revisions before seeing answers. If changed, report pilot separately and reserve the remaining 70 for confirmation.
2. Compile once from chronological dates, roles and message bodies only. Exclude questions, answers, answer markers and original identifiers. Keep histories isolated. Save evidence pointers, valid times and supersession edges. Freeze records before questions become available. No test labels for fitting or threshold selection.
3. Label the arms **no history**, **full history**, **structured + BM25** and **structured + frozen neural reranker**. Use identical time and access filters, candidate records, rendering and maximum evidence budget for both structured arms. Pin the pretrained scorer before running. Rank question and record text. Return up to three records within 256 evidence tokens, with deterministic ties. Neither scorer writes facts. Next to each consumer's accuracy report the paired counts and denominators for changed top-three order, changed selected set and changed rendered evidence. Identical evidence gives the consumer no opportunity to benefit from reranking. This tests neural selection only. Neither arm compiles a Memlet from experience.
4. Run frozen local Qwen2.5-1.5B-Instruct and a paired metered frontier sample. Compare each consumer against its own baseline. This measures downstream utility and portability. Hidden-state transfer would require a separate experiment.
5. Report paired correctness changes, stale answers, abstentions, input and output tokens, latency, exposure of source text and measured compilation and inference costs. Use normalized exact answers plus blinded review of ambiguous alternatives against the reference. Publish disagreements. Report cost for one query and the break-even reuse count where savings cover compilation. Separate local runtime from API charges.

Use public data only. Reserve worst-case cost before each paid request, including reasoning, retries and compilation. Check live pricing and reconcile actual usage. Stop if unknown or if projected spend exceeds the remaining $14 working cap within the authorized $15 ceiling. Preserve complete paired cases and report coverage. Weights, metadata, prompts and traces can disclose information. Reduced exposure does not establish confidentiality.

## 02 · Does a correction improve the next decision?

Dashboard target — given a new task and permitted notes, rank which note the user would want surfaced. After a correction, test later related tasks and unrelated decisions. A public proxy can justify a dashboard replay, never deployment.

### Public proxy and prior exposure

Predict one package whose tests a contributor will edit, using the issue as filed. This is a routing proxy. A patch can introduce new tests, so it cannot establish which existing test would fail. SymPy failure names often lack a module. Use the same test-patch definition for both repositories in the [pinned SWE-bench archive](../results/repo_memory/README.md).

The earlier SymPy diagnostic already examined the final 78 outcomes. Guessing the directory of the first changed Python source file in patch order hit 68 packages and guessing its sibling test file hit 56 files. Allowing every changed source file gave 72 and 62 respectively. Those are different prediction budgets. Treat SymPy as exploratory. The Django path heuristic hit 49/229 at top one. Its [best direct ranker was ridge](../results/repo_memory/README.md), so delegation alone gives no evidence of neural superiority.

Register scikit-learn as the independent replication before scoring any issue-only method. Run separate histories, with no cross-repository label sharing. Run `python -m examples.memlet_preflight` from the repository root with PyArrow installed to verify the archive, history counts and power estimates. Recurring means observed on at least two distinct history rows before exclusions.

| Repository | Raw history | Development | Replay | History packages | Recurring |
|---|---:|---:|---:|---:|---:|
| SymPy | 231 | 77 | 78 | 39 | 29 |
| scikit-learn | 137 | 46 | 46 | 22 | 20 |

### Replay contract

1. Sort by creation time then instance ID. Cut at floor(0.6 N) and floor(0.8 N) before exclusions. Collapse whitespace in the full problem statement. Drop empty issues and later case-insensitive duplicates, then exclude cases with no parseable target. Report all exclusions. Creation order approximates feedback availability.
2. Give predictors **only issue text** and permitted history. Preserve filenames naturally present in the report. Exclude patch-derived paths, test patches, identifiers, hints and failure lists from inputs. In the evaluator, extract unique directories preceding `/tests/` from changed destination files named `test_*.py` in test_patch. See [parser](../examples/memlet_preflight.py). A hit requires the single prediction to belong to that set. Abstentions and all-unseen targets count as misses. Only previously revealed packages are eligible.
3. Compare historical frequency, [literal package rule](../weight_space/routing.py), the rule with frequency fallback, retrieval, kNN, ridge and a learned Memlet. The rule matches complete token sequences from known package suffixes after removing the repository prefix. Prefer longer matches, earlier mentions, then lexical order. Report coverage. Use the same accessible history and text features for learned rankers. Freeze feature settings, seeds and update methods on development. Select the best simple comparator per repository by development top-one accuracy, breaking ties in listed order. Separately report LLM controls with no history, full history where feasible and matched shortlists. Record truncation and costs.
4. Predict before revealing each outcome, then append feedback for the next decision. Report per-repository paired wins, losses, hits, unseen labels, update time, storage and total cost per decision. Keep the replication result separate. Neither a pooled score nor a subset may rescue a failed replication.
5. For each Memlet error, compare an updated branch against one withholding only that correction. Replay the next ten eligible decisions or the remaining suffix, with identical subsequent feedback. Use overlap with the corrected target package set to define related cases **only in offline scoring**. Report related fixes and regressions, unrelated prediction changes and regressions, distinct corrections and distinct later issues. Overlapping windows reuse observations. With at most 124 replay rows, locality is descriptive even if there are many pairs.

### Run settings fixed before issue-only scoring

Use ActionMemory's 2,048 hashed issue unigram/bigram slots with an empty context channel, normalized per issue. Refit its 96-unit ReLU network with seed 41, AdamW and 60 epochs after each new item. Refit both branches from the same seed. Compare with unit-penalty dual ridge, nearest-example retrieval and four-neighbor voting on the same features. Prefer earlier neighbors on ties and lexical package order for tied scores. A correction supplies all edited packages. Withholding it may also withhold a new class. This measures the marginal effect of one example under refitting, without claiming cheap incremental edits.

For both Qwen2.5-1.5B-Instruct and Claude Opus 5.5 compare the full alphabetical known package list, the development winner's first three and the Memlet's first three. Show shortlists in rank order without scores. Fill any missing shortlist slots by historical frequency. Ask for one option code, counting invalid responses as misses. Use Qwen's best allowed next-token logit and Opus low reasoning with up to 512 generated tokens. No retry on invalid answers. Compare on paired rows and report first-choice adherence. Exclude full history because the opening contexts exceed 100k tokens on each repository before formatting. Qwen has a 32,768-token window. Set a $6 Opus cap and meter two cases per repository before scaling.

## Proposed dashboard gate

Require positive top-one gain on the independent replication over the development-selected simple comparator before requesting an authorized shadow replay. No private logs enter the public pilot. Select and freeze the dashboard comparator on separate development users. Compare both systems on the same future tasks with independently recorded relevance judgments. Neither shadow prediction affects the user's experience.

**Proposed minimum of 120 independent users with 20 paired decisions each** (2,400 decisions). Use each user's first 20 eligible decisions in a fixed collection window. Report incomplete clusters and limit claims to users with this activity level. Shared workspaces may violate independence. If so, redesign around independent workspaces before collecting outcomes.

Planning assumptions are a five percentage point gain, 25% discordant decisions, two-sided 5% significance, 80% power and within-user correlation 0.10 for paired correctness differences. These are assumptions, not measured dashboard rates. Let D be Memlet correctness minus comparator correctness. Its variance is discordance minus squared gain. For m decisions per user, the normal approximation requires

```text
ceil((1.960 + 0.842)^2 × Var(D) × (1 + (m − 1) × correlation) / (m × gain²))
```

This gives 113 users, rounded up to 120 for planning. At correlations 0.05 and 0.20 the estimates are 76 and 187. Before shadow collection, use a separate pilot to check assumptions and raise the minimum if necessary. Freeze the final sample size before evaluation. No interim stopping for success. This powers the primary accuracy comparison only.

For adoption require a positive lower bound on the paired 95% interval for mean top-one gain, resampling whole users together with both predictions. Require no observed increase in unrelated error rate, zero cross-scope disclosures in isolation tests and no higher cost per decision including updates. These checks cannot establish absence of harm. Insufficient evidence means defer.

## Prior art and naming

[Zep/Graphiti](https://arxiv.org/abs/2501.13956) already covers temporal agent memory. [Parametric RAG](https://arxiv.org/abs/2501.15915) and [Doc-to-LoRA](https://arxiv.org/abs/2602.15902) put context inside model parameters. Our proposed comparison asks when an external, independently updatable decision function helps beyond a temporal store and conventional rankers. Avoid a novelty claim until a broader review. Use descriptive graph terminology given [Memory Networks](https://arxiv.org/abs/1410.3916) and [MemNet](https://arxiv.org/abs/1708.02209).
