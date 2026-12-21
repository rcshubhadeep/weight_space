# Hand-written pilot

Writer: Claude (Opus 5.5) in a Claude Code session, acting once as the writer to test the pipeline. One reply per task, no revisions, worked pairs only. These are the same 12 public ARC-AGI-1 training tasks as [the fixed-architecture cohort](../../arc_cohort/protocol.txt), and the writer may know them. The programs, with the reasoning behind each weight, are in [examples/arc_handwritten_pilot.py](../../../examples/arc_handwritten_pilot.py). Every reply is also saved in each task's `transcript.jsonl`.

Regenerate with `python -m examples.arc_handwritten_pilot`, or replay the saved replies:

```powershell
python -m weight_space.arc --source artifacts/arc_agi/source.zip --split training --writer replay:results/arc_writer/pilot_handwritten --rounds 1 --out results/arc_writer/pilot_replay --tasks 6150a2bd e9afcf9a 5582e5ca d037b0a7 0d3d703e 25d8a9c8 3c9b0459 74dd1130 9565186b a85d4709 ed36ccf7 d511f180
```

Results and interpretation: [docs/ARC_WRITER.md](../../../docs/ARC_WRITER.md#hand-written-pilot-not-the-llm-pipeline).
