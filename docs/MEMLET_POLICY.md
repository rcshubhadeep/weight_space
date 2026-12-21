# Experiment 03 · Can a memory learn an unpublished team policy?

Offline pilot, 14 December 2026. Freeze before scoring. No dashboard logs, OpenRouter or adoption decision. This is a semi-synthetic routing stress test. It cannot validate real personalization.

## Data and isolation

Use the cached [Firefox Bugzilla snapshot](../examples/triage_fetch.py), SHA-256 3565674a9ba07dbd13175257bd31476c1acc578f30268ba8e8adc1627405dc1b. Take 30 unique titles per year (2023, 2025) from each of Address Bar, Bookmarks & History, PDF Viewer and Session Restore. Deduplicate normalized titles. Seed 314159. Randomize within year in stratified phases, 8 examples per topic/context for history, 4 for development, 3 for first replay and 15 for later replay. This is a simulated stream, not original event order.

The visible inputs are a real title and a simulated consumer or managed deployment flag. Four opaque queue IDs. No component, issue ID, dates, priorities, rule keys or shift marker reach the learner. Randomly permute queue assignment for the four topics. Under managed deployments exchange the first two assignments. From episode 121 on, managed PDF reports switch to the fourth topic's destination. Seven cells stay unchanged. Related means the same topic and deployment, evaluated only after predictions. Use phase-specific reporting for the switched cell.

No queue name may occur in the titles. A literal matcher abstains. A history-blind decision has expected accuracy 25% over uniformly permuted queue codes independent of the predictor. A single realized mapping can depart from that value. Report a constant-code control. The policy is synthetic and reproducible, not secret after publication.

## Learners

Freeze local Qwen2.5-1.5B-Instruct. Encode each title independently at the final token of a topic prompt. Center and project to 48 principal directions fitted on the first 64 only, then normalize. Use the same vectors for all semantic controls. The shared encoder and PCA are prerequisites. Report their sizes separately from the portable weights.

Qwen summarizes the eight history groups (deployment, observed action) in short topic phrases. Only the first 64 labeled examples go to the compiler. A deterministic solver combines each encoded phrase with its group centroid to write a ReLU detector gated by deployment. A one-hot mapping from detector to corresponding action supplies the prior. Fit the residual with ridge penalty 1. Freeze the concepts for this pilot. The LLM authors descriptions, not floating-point arrays. Include a centroid-only ablation and the initial frozen program.

For a miss, propose a rank-one correction to the output layer to win by 0.1. Project out the last eight previously correct feature rows. Reject near-singular or large proposals (update norm above 2) and changes that lose a previously correct validation example. Use the final 16 development examples as a fixed validation bank during replay. Log outcomes. The first 16 development cases plus history initialize the bank of past correct anchors through chronological observation. Use development margins to set a median cutoff for optional advice, preserving the entire action set. Report coverage and conditional accuracy. This is a selective rule, not a calibrated probability.

Score every case before revealing feedback. Controls are constant, historical frequency, 1-NN, 4-NN and ridge (unit penalty) on shared semantic inputs with context, context-specific ridge, and the original hashed ActionMemory refitted from scratch with deployment in its context channel. All receive the same history. Fit ridge and retrieval on all prior outcomes. Report misses, wins and regressions against controls. After each Memlet error compare the next ten decisions under identical subsequent feedback with and without this one correction. Count overlapping comparisons descriptively.

## Gate before considering any paid follow-up

On 144 replay items, require more correct predictions than **both** ridge controls and the strongest other non-neural control, positive net related fixes, and no excess unrelated regressions over fixes. Report how often the changed cell and stable cells are correct. A pass warrants independent replication only. A miss means no frontier calls. No post-score tuning on this stream.
