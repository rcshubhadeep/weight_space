"""A small client for OpenAI-compatible chat endpoints, OpenRouter by default.

Configuration comes from the environment (or a ``.env`` file loaded by the CLI):

- ``OPENROUTER_API_KEY`` (or ``WEIGHT_SPACE_LLM_API_KEY`` for another endpoint)
- ``WEIGHT_SPACE_WRITER_MODEL``: model slug, default ``anthropic/claude-opus-5.5``
- ``WEIGHT_SPACE_LLM_BASE_URL``: default ``https://openrouter.ai/api/v1``
- ``WEIGHT_SPACE_REASONING_EFFORT``: ``low``/``medium``/``high``/``xhigh``/``max``/``none``

Uses only the standard library so the research environment needs no new packages.
"""

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "anthropic/claude-opus-5.5"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def load_env_file(path=".env"):
    """Set variables from KEY=VALUE lines without overriding ones already set."""
    path = Path(path)
    if not path.is_file():
        return False
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key.strip(), value)
    return True


class LLMError(RuntimeError):
    pass


@dataclass
class Reply:
    text: str
    model: str
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    id: str | None = None


class ChatClient:
    """Call ``client(messages)`` with OpenAI-style messages; returns a :class:`Reply`."""

    def __init__(self, model=None, *, api_key=None, base_url=None, reasoning_effort=None,
                 max_tokens=32000, timeout=900, retries=4):
        self.model = model or os.environ.get("WEIGHT_SPACE_WRITER_MODEL") or DEFAULT_MODEL
        self.base_url = (base_url or os.environ.get("WEIGHT_SPACE_LLM_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("WEIGHT_SPACE_LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not self.api_key:
            raise LLMError(
                "No API key. Set OPENROUTER_API_KEY in the environment or in a .env file at the "
                "repository root (or WEIGHT_SPACE_LLM_API_KEY for another OpenAI-compatible endpoint)."
            )
        effort = reasoning_effort or os.environ.get("WEIGHT_SPACE_REASONING_EFFORT") or "high"
        self.reasoning_effort = None if effort == "none" else effort
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries

    def describe(self):
        return {"model": self.model, "base_url": self.base_url,
                "reasoning_effort": self.reasoning_effort, "max_tokens": self.max_tokens}

    def __call__(self, messages):
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if "openrouter.ai" in self.base_url:
            body["usage"] = {"include": True}
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "X-Title": "weight-space",
            },
            method="POST",
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:2000]
                if error.code not in RETRY_STATUS or attempt == self.retries:
                    raise LLMError(f"HTTP {error.code} from {self.base_url}: {detail}") from None
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == self.retries:
                    raise LLMError(f"Request to {self.base_url} failed: {error}") from None
            time.sleep(min(60, 5 * 2 ** attempt))
        if "error" in data and not data.get("choices"):
            raise LLMError(f"Endpoint error: {json.dumps(data['error'])[:2000]}")
        choice = data["choices"][0]
        content = choice["message"].get("content") or ""
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        return Reply(text=content, model=data.get("model", self.model),
                     finish_reason=choice.get("finish_reason"), usage=data.get("usage") or {},
                     id=data.get("id"))
