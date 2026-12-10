# Hand-written pilot

Writer: Claude (Opus 5.5) in a Claude Code session, acting once as the writer to test the pipeline. One reply per task, no revisions, worked pairs only. These are the same 12 public ARC-AGI-1 training tasks as [the fixed-architecture cohort](../../arc_cohort/protocol.txt), and the writer may know them. The `manifest.json` writer path points to the temporary folder the replies were first read from; every reply is also saved in each task's `transcript.jsonl`.

Reproduce from the saved replies, without API calls:

```powershell
python -m weight_space.arc --source artifacts/arc_agi/source.zip --split training --writer replay:results/arc_writer/pilot_handwritten --rounds 1 --out results/arc_writer/pilot_replay --tasks 6150a2bd e9afcf9a 5582e5ca d037b0a7 0d3d703e 25d8a9c8 3c9b0459 74dd1130 9565186b a85d4709 ed36ccf7 d511f180
```

Results and interpretation: [docs/ARC_WRITER.md](../../../docs/ARC_WRITER.md#hand-written-pilot-not-the-llm-pipeline).
