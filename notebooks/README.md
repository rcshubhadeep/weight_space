# Notebooks

Start Jupyter from the repository root after installing the [project](../README.md). See the [quickstart](../docs/LIBRARY_QUICKSTART.md) for local model and data requirements.

| Question | Notebook |
|---|---|
| How do I apply a saved edit? | [SMS replay](sms_saved_edit.ipynb) |
| How do I fit an edit? | [Frozen Qwen](frozen_model_edits.ipynb) |
| When does prompting beat editing? | [20 Newsgroups](should_i_edit_20_newsgroups.ipynb) |
| What goes wrong with multi-token labels? | [Length bias](frozen_model_edits_2.ipynb) |
| How do I compile a state machine? | [State lab](llml_01.ipynb) |
| How do I inspect individual transitions? | [Trace and debug](llml_02_explain_debug.ipynb) |

## Early explorations

- [base_explore.ipynb](base_explore.ipynb) explores hand-designed small networks and the paddle policy.
- [model_test.ipynb](model_test.ipynb) explores a classifier with a misleading feature.

Use the commands in the [replication guide](../docs/REPLICATION.md) for the archived results. These two notebooks predate the LFM3 benchmark pipeline.
