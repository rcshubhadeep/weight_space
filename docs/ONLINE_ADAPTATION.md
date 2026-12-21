# Weight Space as an online adaptation library

Can a small local model use a few corrections to write a better classifier than a fast numerical update alone? The main measure is how many mistakes users experience while the system recovers. Include the cost of waiting for labels and generating proposals.

## First runnable loop

```text
incoming event ──► active classifier ──► served prediction
                         │                         │
                  candidate predictions       later feedback
                         └─────────────┬───────────┘
                                  score by ID
                                       │
             high error over a block ──► request labeled examples
                                       │
                       fit only / local writer / writer + fit
                                       │
                         shadow on fresh events
                                       │
                   keep current or promote a new version
```

[OnlineAdapter](../weight_space/online.py) owns one active CPU classifier, a bounded set of pending predictions, and one rollback copy. A [WrittenChild](../weight_space/strategies.py) sums the weight rows for matching substrings and a bias. The local model runs only when proposing a change. The [SMS answer edit](../results/sms_controls/README.md) is a different deployment option that still needs Qwen for every prediction.

The caller serializes state changes on one thread. Log served predictions and actual labels externally, including events during adaptation. Call `predict(id, text)` before observing truth. Feed back `feedback(id, label)` in arrival order or expire unlabeled events. Thresholds count mistakes on disjoint labeled blocks. Only ground truth or an agreed outcome measures error. A change in confidence or input distribution can request additional labels. It cannot establish that a new policy is better.

A returned request contains only the completed block. Send it to a worker while the active classifier stays available. Call `stage(request, candidates)` with validated programs on the owner thread, or pass an empty mapping on failure or timeout. Stale requests fail. Feedback on earlier cohorts cannot qualify a candidate. Compare correct counts on the next fresh block, keep the active model unless the improvement reaches the margin, and break challenger ties in insertion order. Use `rollback()` to undo the last promotion.

The [replay](../examples/online_routing.py) uses synchronous proposals and immediate labels. It simulates event order, with no elapsed-time model. Run `python -m examples.online_routing` to reuse the recorded local reply or `python -m examples.online_routing --generate results/routing_new` to generate in a new directory using CUDA. The example starts with a two-cue seed for invoice and password tickets. It tests adaptation after a vocabulary change. Initial bootstrapping from an empty classifier remains a separate test.

Prototype limits include selective labeling bias, manual rollback, a fixed threshold, and in-memory state. Caller responsibilities include timeouts, candidate size limits, retention, unique event IDs and worker scheduling. Events while a proposal is pending are served but excluded from the promotion decision. The 16-event decision block is a demonstration setting. Production promotion needs enough evidence per class, explicit limits on costly errors and a separate audit sample.

## Next stream experiment

Use the [Firefox replay](../results/two_speed_memory/README.md) with real tickets and constructed routing changes. Freeze the protocol before inspecting a new stream. Provide the same raw tickets, task description, initial labeled prefix, label schedule and candidate budget to each arm.

1. Compare frozen, recency-weighted ridge on word and character features, writer only, writer plus numerical fit, and the gated competition. Include a rule that always chooses the best numeric candidate on the same shadow block. Charge the cost of every rejected proposal.
2. Separate new wording under the same policy, a policy reversal, rare exceptions, returning policies, and a stationary control. Repeat with 8, 16, 32 and 64 labels available per update. Vary delay and random sampling of feedback. Reserve full truth for the evaluator.
3. Report cumulative served mistakes, per-class recall, time and labels to recover, false promotions during stable periods, inference latency, writer calls and update cost. Draw a timeline with the mistakes, actual change points hidden from the learner, observed labels and version changes. Clicking a version should show added and removed cues and the exact changed predictions.

Prioritize the writer if it reduces cumulative errors over a matched numerical strategy across unseen shifts, especially on newly worded inputs. If both tie, ship the simpler update and retain the writer as an experimental proposer.

## Separate MoLT-inspired benchmark

The [MoLT results](https://github.com/hustvl/MoLT#results) compare pretrained architectures after 400B tokens. Our edits use task labels. Keep the published table as context. A controlled comparison requires matching checkpoints or backbones, label access, prompt, scoring, and held-out split. Test the same adaptation methods on each available backbone before making architecture claims.

Start with BoolQ, SciQ and ARC-Easy. Then add ARC-Challenge, PIQA, HellaSwag, WinoGrande, OpenBookQA, COPA and the paper's MMLU variant. Use only designated training data for supervised edits and selection. Skip supervised adaptation for tasks without eligible data, or report a separately defined split.

- Compare intact, few-shot, calibrated logits, a frozen-state linear probe, answer-row edit, internal edit and Q/V LoRA. Match **total** labels including development labels. Record adaptation time, bytes and inference tokens. Report at least five sample seeds and paired intervals by question or shared passage.
- For BoolQ score direct Yes/No and both A/B mappings. For multiple choice rotate the option order and score answer text as another control. Count each underlying question once. The [prior BoolQ experiment](RESULTS.md) shows why answer-token gains alone are insufficient.
- Report separate task-specific patches and one shared patch as distinct experiments. For transfer, leave one task out when fitting the shared patch. Record regressions on unedited tasks. An advantage that survives direct answers and reordered options is stronger evidence of improved task performance.
