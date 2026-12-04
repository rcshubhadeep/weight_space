# A parent-written child routes real Firefox bug reports

A bug arrives with a one-line title. Which Firefox component should receive it? Is its recorded priority P1 or P2? We built two small readouts that answer those questions on CPU. Routing benefited from the parent's vocabulary of Firefox components. Priority prediction was poor.

## Data and protocol

The [public Mozilla Bugzilla API](https://bugzilla.mozilla.org/rest/bug) supplied 2023 fitting and 2025 evaluation reports across eight components. For each year and component we requested up to the first 150 bugs by ID with P1–P5 priority. Exact normalized titles were deduplicated in ID order. That left 788 fitting candidates and 803 later test cases, including 382 high-priority cases. The input is the summary in the downloaded snapshot. Summaries, components and priorities can change after filing. This pilot predicts recorded triage from snapshot titles rather than reconstructing intake-time decisions. The component cap and requirement for an assigned priority make the sample unsuitable for estimating overall Firefox queue prevalence. The source snapshot lives in `artifacts/triage_children/bugs.json`; its digest and test IDs are in the report.

The assistant defined 14 substring features per named component plus 16 cross-component priority cues, and wrote the 129-by-9 weight matrix directly, including biases. Routing weights explicitly link each vocabulary group to its named component. This is substantial domain knowledge: zero fitting labels does not mean zero supervision. Every matched fitting arm saw the same named features. The child outputs eight component scores and one priority score. It selects the highest routing score and predicts high priority above zero. A routing tie goes to the first listed component; 250 test titles matched no routing vocabulary at all.

We compared the written weights, ridge regression from zero, and ridge correction to the written weights. Both fits used fixed penalty 2. A conventional comparison used hashed word unigrams/bigrams and ridge with the same labels. At each budget we sampled equal numbers per component, with ten nested training draws. All arms used the same 803 test reports. The averages measure sensitivity to which fitting examples were available; they are not ten independent test sets. Codex served as parent, and the exported artifact needs no parent call or backpropagation.

| Total fitting labels | Routing macro F1, fitted | Routing macro F1, authored + fit | Routing macro F1, word/phrase baseline |
|---:|---:|---:|---:|
| 16 | .468 | .694 | .231 |
| 32 | .535 | .697 | .292 |
| 64 | .565 | .700 | .377 |
| 128 | .601 | .704 | .432 |

The authored router alone scored **.741 macro F1 and 70.2% accuracy**, ahead of every fitted arm in the table. On the 761 titles that did not literally contain the complete gold component name, it still scored .728 macro F1. The result supports the value of explicitly assigning cues to known classes at low label budgets. It leaves open whether an LLM writes better weights than a domain engineer assigning the same vocabulary. Fitting corrections helped relative to fitting from zero but degraded the original router.

For priority, the authored child had .137 F1 and .079 recall. At 128 labels the corrected child averaged .246 F1 and .161 recall. Simply flagging every title as high gives .645 F1 and perfect recall on this selected sample. Title-only priority prediction should not be deployed from these results.

Unedited local LFM3-1.7B scored .395 routing macro F1 and 38.5% routing accuracy on the same 803 titles with one fixed zero-shot eight-letter prompt. On priority it selected high for every title. This is one prompted baseline. A different prompt, calibration, or richer context could change the comparison.

## Running the child

The two readouts together contain 1,161 float32 values (4,644 raw bytes). The compressed 128-label artifact including the feature dictionary and class names is 3,661 bytes. Warm median CPU time on this machine was about 28 microseconds per title including normalization, feature extraction and both decisions. Python, NumPy, inference code and startup are separate. The exported 128-label artifact uses seed 317; its routing macro F1 was .678. The table averages ten seeds. The authored-only weights are exported separately and performed better for routing.

```powershell
.\.venv\Scripts\python.exe -m examples.triage_children --weights results/triage_children/authored.npz --title "PDF annotations disappear after saving a document"
```

To reproduce with the locally saved snapshot, run `python -m examples.triage_children`. To refresh the public snapshot, run `python -m examples.triage_fetch` first; the live service can change. The Liquid comparator uses `python -m examples.triage_liquid --model <local-snapshot>` in the existing research environment. [Child source](../examples/triage_children.py) · [Learning curves and metrics](../results/triage_children/report.json) · [Liquid results](../results/triage_children/liquid.json)
