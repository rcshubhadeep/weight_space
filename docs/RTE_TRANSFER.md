# Replaying the frozen patch on GLUE RTE

The audit runs LFM3-1.7B on every public validation item in nyu-mll/glue, configuration rte, with the frozen BoolQ/SST-2 patch disabled and enabled. It checks the patch SHA-256 before model loading. The fixed question is “Does the premise entail the hypothesis?” The direct prompt requests Yes or No. Two letter prompts specify A = No, B = Yes and A = Yes, B = No. Each uses the two candidate word or letter logits at the answer position, from live full-head FP16 forwards at batch size eight. Ties select the first candidate. No RTE labels enter any fit, threshold selection or patch-strength choice. The per-item correctness arrays retain the original question IDs for paired checks.

Use the existing project research environment and the model path from the [composition protocol](BOOLQ_SST2_COMPOSITION.md):

```powershell
.\.venv\Scripts\hf.exe download nyu-mll/glue rte/validation-00000-of-00001.parquet --repo-type dataset --revision bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c --local-dir artifacts/glue
$env:HF_HUB_OFFLINE='1'
$env:HF_MODULES_CACHE=Join-Path (Get-Location) '.venv/hf-modules'
.\.venv\Scripts\python.exe -m examples.lfm_rte_transfer --model $model
```

The exact frozen patch is required for this audit. The [composition script](../examples/lfm_boolq_sst2_composition.py) regenerates it in the recorded environment. Numerical differences from other hardware or libraries can produce different binary hashes. The local run writes to artifacts/rte_transfer/report.json.
