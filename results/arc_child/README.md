# Parent-written ARC grid child

The Codex assistant in the interactive chat supplied the numeric entries in `writer.json` after viewing the four worked pairs. The weights were compiled before displaying the two test inputs. The assistant supplied `parent_direct.json` before executing the grader. This is a hand-selected public training puzzle with a local transformation. Prior exposure by the parent is possible.

From the repository root, using the project Python environment:

```powershell
python -m examples.arc_child prompt artifacts/arc_agi/25ff71a9.json
python -m examples.arc_child compile results/arc_child/writer.json results/arc_child/child.safetensors
python -m examples.arc_child evaluate results/arc_child/child.safetensors artifacts/arc_agi/25ff71a9.json --direct results/arc_child/parent_direct.json
```

The task file is available from the [official ARC-AGI training set](https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data/training/25ff71a9.json). Prediction alone takes a saved child and a JSON array of grid rows via `python -m examples.arc_child predict CHILD GRID`.

The written child solved both test inputs, the zero-weight control solved neither, and the identical CNN trained with Adam for 300 steps (seed 42) solved one. The direct parent solved both. The two inputs belong to a single task. Writer and architecture selection were exploratory.
