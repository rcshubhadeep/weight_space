"""Small tools for specifying and testing edits to neural networks."""

from .workbench import Case, compare, evaluate, set_parameter
from .strategies import (
    Record,
    WrittenChild,
    evaluate_labels,
    logistic_weights,
    read_jsonl,
    ridge_weights,
    select_strategy,
)
from .language import AnswerEdit, answer_tokens, capture_choices, classification_prompt
from .layers import FittedMap, LowRankMap, replace_layers
from .generation import GenerationEdit
from .grid_child import GridChild
from .edit_io import load_edit
from .literal_answers import fit_label_edit, label_prompt_ids, score_labels

__all__ = [
    "Case",
    "compare",
    "evaluate",
    "set_parameter",
    "Record",
    "WrittenChild",
    "evaluate_labels",
    "logistic_weights",
    "read_jsonl",
    "ridge_weights",
    "select_strategy",
    "AnswerEdit",
    "GenerationEdit",
    "GridChild",
    "load_edit",
    "fit_label_edit",
    "label_prompt_ids",
    "score_labels",
    "answer_tokens",
    "capture_choices",
    "classification_prompt",
    "FittedMap",
    "LowRankMap",
    "replace_layers",
]
