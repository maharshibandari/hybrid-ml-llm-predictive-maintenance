"""Explainers: the template, the LLM client, and the fallback between them."""

from __future__ import annotations

import json

import pytest

from pdmaint.explain import (
    BriefContext,
    LLMExplainerError,
    OpenAICompatibleExplainer,
    TemplateExplainer,
    llm_status,
)
from pdmaint.explain.llm import build_prompt


@pytest.fixture
def context() -> BriefContext:
    return BriefContext(
        machine_id="M12345",
        product_type="L",
        sensors={"air temperature": 297.2, "process temperature": 307.9},
        derived={"shaft power": 10469.9, "process-air gap": 10.7},
        probability=0.87,
        threshold=0.056,
        decision="flag",
        mode_probabilities={"OSF": 0.71, "PWF": 0.12, "HDF": 0.02},
        drivers=[
            {
                "feature": "wear_torque",
                "value": 12968.8,
                "reference": 3934.8,
                "z": 3.2,
                "direction": "above",
                "importance_weight": 1.0,
                "cost_increase": 266.0,
            }
        ],
        model_name="test_gbm",
    )


def test_template_brief_states_the_decision_and_the_threshold(context):
    text = TemplateExplainer().explain(context)
    assert "M12345" in text
    assert "INSPECT BEFORE NEXT RUN" in text
    assert "5.6%" in text  # threshold rendered as a percentage
    assert "87.0%" in text


def test_template_brief_names_the_likely_mechanism_and_an_action(context):
    text = TemplateExplainer().explain(context)
    assert "OSF" in text
    assert "tool or insert change" in text


def test_template_brief_carries_the_limits_section(context):
    text = TemplateExplainer().explain(context)
    assert "Limits of this brief" in text
    assert "simulated dataset" in text


def test_template_is_deterministic(context):
    assert TemplateExplainer().explain(context) == TemplateExplainer().explain(context)


def test_llm_status_reports_missing_variables_when_unset(monkeypatch):
    for name in ("PDM_LLM_MODEL", "PDM_LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    status = llm_status()
    assert status["configured"] is False
    assert "PDM_LLM_MODEL" in status["missing"]


def test_llm_status_accepts_the_openai_key_alias(monkeypatch):
    monkeypatch.setenv("PDM_LLM_MODEL", "gpt-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("PDM_LLM_API_KEY", raising=False)
    status = llm_status()
    assert status["configured"] is True
    assert status["model"] == "gpt-test"


def test_from_env_returns_none_without_configuration(monkeypatch):
    for name in ("PDM_LLM_MODEL", "PDM_LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert OpenAICompatibleExplainer.from_env() is None


def test_llm_explainer_posts_and_returns_the_completion(context):
    captured = {}

    def transport(url, payload, headers, timeout):
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers
        return {"choices": [{"message": {"content": "  Replace the insert.  "}}]}

    explainer = OpenAICompatibleExplainer(
        model="gpt-test",
        api_key="sk-test",
        base_url="https://example.invalid/v1",
        transport=transport,
    )
    text = explainer.explain(context)
    assert text.strip() == "Replace the insert."
    assert captured["url"].endswith("/chat/completions")
    assert captured["payload"]["model"] == "gpt-test"
    assert captured["headers"]["Authorization"] == "Bearer sk-test"


def test_llm_prompt_includes_the_sensor_payload(context):
    messages = build_prompt(context)
    assert messages[0]["role"] == "system"
    payload = json.loads(messages[1]["content"].split("```json")[1].split("```")[0])
    assert payload["machine_id"] == "M12345"
    assert payload["decision"] == "flag"


def test_llm_explainer_raises_on_an_unexpected_shape(context):
    explainer = OpenAICompatibleExplainer(
        model="gpt-test",
        api_key="sk-test",
        transport=lambda url, payload, headers, timeout: {"unexpected": True},
    )
    with pytest.raises(LLMExplainerError):
        explainer.explain(context)


def test_llm_explainer_rejects_an_empty_completion(context):
    explainer = OpenAICompatibleExplainer(
        model="gpt-test",
        api_key="sk-test",
        transport=lambda url, payload, headers, timeout: {
            "choices": [{"message": {"content": "   "}}]
        },
    )
    with pytest.raises(LLMExplainerError):
        explainer.explain(context)


def test_render_brief_falls_back_to_the_template_when_the_llm_fails(context):
    from pdmaint.brief import render_brief

    explainer = OpenAICompatibleExplainer(
        model="gpt-test",
        api_key="sk-test",
        transport=lambda url, payload, headers, timeout: (_ for _ in ()).throw(
            LLMExplainerError("endpoint down")
        ),
    )
    text, used = render_brief(context, explainer)
    assert used == "template"
    assert "endpoint down" in text
    assert "Maintenance brief" in text


def test_explainer_for_run_reports_the_template_when_unconfigured(monkeypatch):
    from pdmaint.brief import explainer_for_run

    for name in ("PDM_LLM_MODEL", "PDM_LLM_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    explainer, status = explainer_for_run(prefer_llm=True)
    assert explainer.name == "template"
    assert status["llm_configured"] is False
    assert "PDM_LLM_MODEL" in status["fallback_reason"]
