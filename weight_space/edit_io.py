"""Publish a complete edit artifact and identify its format on load."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors import safe_open
from safetensors.torch import save_file


def save_tensors(path, tensors, metadata):
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        save_file(tensors, str(staging), metadata=metadata)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def load_edit(path):
    """Load a classification or generation edit, including legacy answer edits."""
    from .generation import GenerationEdit
    from .language import AnswerEdit

    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") == "generation-edit-v1":
            return GenerationEdit._from_file(f)
        if meta.get("format") in ("answer-edit-v1", "literal-answer-edit-v1") or (
            "format" not in meta and {"checkpoint", "source_digest", "token_ids"} <= meta.keys()
        ):
            return AnswerEdit._from_file(f)
        raise ValueError("Unrecognized weight edit format")
