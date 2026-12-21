# A first replay with a local writer

Run `python -m examples.online_routing` from the repository root. This loads the [stored prompt and response](signed/author.json) and runs the current parser. [Replay results](signed/replay.json) and [library design](../../docs/ONLINE_ADAPTATION.md) describe the measured behavior and proposed next test.

The [synthetic stream](../../examples/online_routing.py) contains 96 tickets. Every prediction precedes the label. The seeded classifier got all 16 initial tickets right and then missed 8 of 16 when new vocabulary arrived. That exceeded the trigger of 6 errors. The next 16 tickets determined promotion.

| Candidate | Correct on the 16 fresh tickets |
|---|---:|
| Active two-cue classifier | 8 |
| Local Qwen2.5-1.5B-Instruct signed cues | 10 |
| Qwen cues plus ridge correction | 10 |
| Ridge on observed words | 12 |

Qwen proposed charge, fee and cost for billing, and login, sign-in and authentication for access. It omitted verification, and the literal substring sign-in did not match sign in. Ridge won and served 36/48 correct afterward. Including detection and selection, both adaptive runs served 68/96 versus 56/96 frozen. Repeated templates and immediate labels make this a functional test. It gives no evidence that the writer improved deployed accuracy.

## Why there are three reports

1. The initial [JSON reply](author.json) was nested instead of a simple weight mapping. The [fallback](report.json) still ran the numerical challenger.
2. The [signed reply](signed/author.json) gave two rows then echoed the input. The [strict parser](signed/report.json) initially rejected the extra lines.
3. The current parser removes an exact, blank-line-separated copy of the labeled input. [Replaying](signed/replay.json) the same reply produced the candidate scores above. This was a post-hoc parser repair. Neither the signs nor the keywords were manually changed.
