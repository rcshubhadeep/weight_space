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
from .memory import ActionMemory
from .decision_memory import DecisionMemory
from .policy_memory import PolicyMemlet
from .two_speed_memory import TwoSpeedMemory, TwoSpeedProgram
from .grid_program import GENERIC_CONV, GridProgram, architecture, fit, score
from .llm import ChatClient, LLMError, Reply, load_env_file
from .arc_writer import ReplayWriter, direct_answers, manual_writer, parse_reply, task_prompt, write_program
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
    "ActionMemory",
    "DecisionMemory",
    "PolicyMemlet",
    "TwoSpeedMemory",
    "TwoSpeedProgram",
    "GridProgram",
    "GENERIC_CONV",
    "architecture",
    "fit",
    "score",
    "ChatClient",
    "LLMError",
    "Reply",
    "load_env_file",
    "ReplayWriter",
    "direct_answers",
    "manual_writer",
    "parse_reply",
    "task_prompt",
    "write_program",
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
