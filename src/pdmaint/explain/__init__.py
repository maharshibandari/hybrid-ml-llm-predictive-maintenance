"""Explainer implementations behind one interface.

The template explainer is the default and needs nothing but the numbers. The
LLM explainer is a real OpenAI-compatible client that only switches on when its
environment variables are present; when they are not, the pipeline records that
it is unavailable and says so in the brief footer instead of inventing text.
"""

from .base import BriefContext, Explainer, ExplainerUnavailable, LLMExplainerError
from .llm import OpenAICompatibleExplainer, llm_status
from .template import TemplateExplainer, default_explainer

__all__ = [
    "BriefContext",
    "Explainer",
    "ExplainerUnavailable",
    "LLMExplainerError",
    "OpenAICompatibleExplainer",
    "TemplateExplainer",
    "default_explainer",
    "llm_status",
]
