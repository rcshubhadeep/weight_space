# API cost probe: one task

First real writer run, made to measure cost. Writer: `anthropic/claude-opus-5.5` on OpenRouter at reasoning effort `high`. Task `ecaa0ec1` has the median prompt size in the public ARC-AGI-1 evaluation split; the writer may know public puzzles.

| Call | Prompt tokens | Completion tokens (reasoning) | Cost |
|---|---:|---:|---:|
| Writer, round 1 | 3,944 | 15,110 (9,300) | $0.318 |
| Direct answer | 2,190 | 1,681 (806) | $0.042 |
| **Total** | | | **$0.36** (143 s) |

The first reply matched all 4 worked pairs, so no revisions were used. The written program has five convolutions (3×3, 7×7, 1×1, 5×5, 1×1) and one `global_max` feature step: 36,194 dense parameters, about 400 of them nonzero. It uses no geometric primitive even though the task involves rotating a block. Written and written+fine-tuned solve the test grid. Gradient descent on the same architecture (3 seeds) and the generic conv net do not. The writer's direct answer is also correct.
