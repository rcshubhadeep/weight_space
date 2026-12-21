# Experiment 04 · Two-Speed Procedural Memory Across Exceptions, Shifts & Quiet Periods

14 December 2026 · Offline benchmark (`$0` API spend) · [Implementation](../../weight_space/two_speed_memory.py) · [Runner](../../examples/two_speed_replay.py)

Can a compact weight-space memory beat linear sufficient-statistic Ridge, recency-weighted Ridge, kNN retrieval, and lexical rules when **no explicit `context` integer is handed to the learner** and the stream combines conditional exceptions, isolated 1-off overrides, a 150-turn quiet period, and a permanent policy shift?

![Experiment 04 comparison across longitudinal regimes](two_speed_comparison.png)

## 1. Protocol

- **Real tickets, unseen split:** 320 unique Firefox Bugzilla reports across 2022, 2024, and 2026 from four components completely disjoint from Experiment 03 (`New Tab Page`, `PDF Viewer`, `Downloads Panel`, `Toolbars and Customization`), prefixed with varied natural-language channel descriptions (Consumer vs. Enterprise fleet—with 50% held-out unseen phrasings during replay).
- **No external context flag:** Learners receive only the single 48-D frozen local `Qwen2.5-1.5B-Instruct` vector (two text probes reduced via warmup-only SVD on the first 64 items) or raw text (`Lexical`).
- **320 chronological episodes:** `64` warmup + `32` development (for median-margin selective advice calibration) + `224` scored replay episodes (`218` clean policy decisions + `6` isolated 1-off anomalies):
  1. **In-text XOR conditional exceptions (`132` items):** `New Tab` and `PDF Viewer` swap target queues under Enterprise phrasing.
  2. **Stable pre-shift (`22` items) → Permanent policy shift (`40` items):** `Toolbars` routes to `A_3` for warmup/dev/Era 1, then permanently shifts to `A_0` in Era 2 & 3.
  3. **Quiet skill (`24` items after `150` silent turns):** `Downloads Panel` owns dedicated queue `A_2`, goes completely absent for 150 consecutive turns (`Era 1 + Era 2`), then returns in Era 3.
  4. **Isolated 1-off anomalies (`6` items):** Single-ticket executive overrides that do not alter the underlying rule.

## 2. Accuracy across regimes

| Method | All `/224` | Clean Policy `/218` | In-Text XOR `/132` | Novel-Phrasing XOR `/61` | Pre-Shift `/22` | Shifted Policy `/40` | Quiet Return `/24` | Next-Turn Post-Outlier `/6` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TwoSpeedMemory (Ours)** | **123 (54.9%)** | **122 (56.0%)** | **68 (51.5%)** | **30 (49.2%)** | 17 (77.3%) | 25 (62.5%) | 12 (50.0%) | **6 (100.0%)** |
| Recency Ridge (`γ=0.985`) | 116 (51.8%) | 116 (53.2%) | 64 (48.5%) | 29 (47.5%) | 14 (63.6%) | 27 (67.5%) | 11 (45.8%) | 4 (66.7%) |
| Explicit Lexical Rules | 116 (51.8%) | 116 (53.2%) | 56 (42.4%) | 27 (44.3%) | **21 (95.5%)** | 24 (60.0%) | 15 (62.5%) | 2 (33.3%) |
| Recency Ridge (`γ=0.95`) | 115 (51.3%) | 113 (51.8%) | 54 (40.9%) | 24 (39.3%) | 13 (59.1%) | **35 (87.5%)** | 11 (45.8%) | 4 (66.7%) |
| TwoSpeed (Linear ablation) | 115 (51.3%) | 113 (51.8%) | 65 (49.2%) | 28 (45.9%) | 17 (77.3%) | 18 (45.0%) | 13 (54.2%) | 4 (66.7%) |
| Incremental Ridge (1.5 KB) | 112 (50.0%) | 111 (50.9%) | 61 (46.2%) | 29 (47.5%) | 17 (77.3%) | 17 (42.5%) | **16 (66.7%)** | 3 (50.0%) |
| Full-History 4-NN | 108 (48.2%) | 107 (49.1%) | 64 (48.5%) | **30 (49.2%)** | 16 (72.7%) | 15 (37.5%) | 12 (50.0%) | 3 (50.0%) |
| Static PolicyMemlet (v2) | 89 (39.7%) | 88 (40.4%) | 48 (36.4%) | 23 (37.7%) | 16 (72.7%) | 9 (22.5%) | 15 (62.5%) | 2 (33.3%) |

## 3. Selective advice & stale-advice safety

| Method | Advice Precision | Coverage | Confidently Wrong on Shifted Policy |
|---|---:|---:|---:|
| **TwoSpeedMemory (Ours)** | **66.2%** | 35.3% | **4** / 40 |
| Full-History 4-NN | 65.0% | 45.9% | 13 / 40 |
| Explicit Lexical Rules | 63.2% | 43.6% | 9 / 40 |
| TwoSpeed (Linear ablation) | 62.7% | 46.8% | 10 / 40 |
| Recency Ridge (`γ=0.95`) | 57.9% | 66.5% | **3** / 40 |
| Recency Ridge (`γ=0.985`) | 56.5% | 70.6% | 8 / 40 |
| Static PolicyMemlet (v2) | 51.0% | 47.7% | 19 / 40 |
| Incremental Ridge | 50.9% | 53.2% | 17 / 40 |

- **Compiled artifact (`two_speed_end.safetensors`):** `8,792` bytes (`36` dual-threshold ReLU detectors, version `9` after `7` confirmed supersessions), `0.43 ms` CPU readout per decision.

## 4. Reproduce

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m examples.two_speed_replay
```
