"""OpenAI-compatible explainer.

Any endpoint that speaks the ``/chat/completions`` shape works: OpenAI itself,
a local vLLM or llama.cpp server, Azure's compatibility layer, OpenRouter, and
so on. The explainer is constructed only when its environment variables are
set. There is no offline stub pretending to be an LLM: if the call fails, the
error is raised with the status code and body, and the pipeline falls back to
the template explainer while recording why.

Environment:
    PDM_LLM_MODEL       model name (required to activate)
    PDM_LLM_API_KEY     bearer token (or OPENAI_API_KEY)
    PDM_LLM_BASE_URL    default https://api.openai.com/v1
    PDM_LLM_TIMEOUT     seconds, default 30
    PDM_LLM_TEMPERATURE default 0.2
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .base import BriefContext, ExplainerUnavailable, LLMExplainerError

DEFAULT_BASE_URL = "https://api.openai.com/v1"

SYSTEM_PROMPT = (
    "You are a reliability engineer writing a short maintenance brief for a "
    "plant technician. You are given sensor readings, a model probability, the "
    "decision threshold and the failure-mode scores. Write 120-180 words in "
    "plain prose: what the readings say, which failure mechanism is most "
    "likely, and the single next inspection step. Do not invent readings that "
    "were not given, do not restate the whole table, and do not claim more "
    "certainty than the probability supports. Close with one sentence on what "
    "this prediction cannot tell the technician."
)


def llm_status() -> dict:
    """What is configured, without making a network call."""
    model = os.environ.get("PDM_LLM_MODEL", "").strip()
    api_key = os.environ.get("PDM_LLM_API_KEY", "").strip() or os.environ.get(
        "OPENAI_API_KEY", ""
    ).strip()
    base_url = os.environ.get("PDM_LLM_BASE_URL", DEFAULT_BASE_URL).strip()
    missing = []
    if not model:
        missing.append("PDM_LLM_MODEL")
    if not api_key:
        missing.append("PDM_LLM_API_KEY or OPENAI_API_KEY")
    return {
        "configured": not missing,
        "missing": missing,
        "model": model or None,
        "base_url": base_url,
        "api_key_present": bool(api_key),
    }


def build_prompt(context: BriefContext) -> list[dict]:
    """Chat messages for one brief."""
    payload = json.dumps(context.as_prompt_payload(), indent=2, sort_keys=True)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Write the maintenance brief for this machine.\n\n"
                f"```json\n{payload}\n```"
            ),
        },
    ]


def _urllib_transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network path
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise LLMExplainerError(f"LLM endpoint returned {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network path
        raise LLMExplainerError(f"could not reach the LLM endpoint: {exc.reason}") from exc


class OpenAICompatibleExplainer:
    """Calls a chat-completions endpoint and returns its text."""

    name = "llm"

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        *,
        timeout: float = 30.0,
        temperature: float = 0.2,
        transport=None,
    ):
        if not model:
            raise ExplainerUnavailable("no model configured")
        if not api_key:
            raise ExplainerUnavailable("no API key configured")
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self._transport = transport or _urllib_transport

    @classmethod
    def from_env(cls) -> "OpenAICompatibleExplainer | None":
        status = llm_status()
        if not status["configured"]:
            return None
        api_key = os.environ.get("PDM_LLM_API_KEY", "").strip() or os.environ.get(
            "OPENAI_API_KEY", ""
        ).strip()
        return cls(
            model=status["model"],
            api_key=api_key,
            base_url=status["base_url"],
            timeout=float(os.environ.get("PDM_LLM_TIMEOUT", "30")),
            temperature=float(os.environ.get("PDM_LLM_TEMPERATURE", "0.2")),
        )

    def available(self) -> bool:
        return True

    def explain(self, context: BriefContext) -> str:
        payload = {
            "model": self.model,
            "messages": build_prompt(context),
            "temperature": self.temperature,
            "max_tokens": 400,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = self._transport(
            f"{self.base_url}/chat/completions", payload, headers, self.timeout
        )
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMExplainerError(
                f"unexpected response shape from LLM endpoint: {str(data)[:300]}"
            ) from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMExplainerError("LLM endpoint returned an empty completion")
        return text.strip() + "\n"
