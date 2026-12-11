"""The interface every explainer implements, plus its input record."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class ExplainerUnavailable(RuntimeError):
    """The explainer was asked for but is not configured."""


class LLMExplainerError(RuntimeError):
    """The remote endpoint failed. Never silently replaced with canned text."""


@dataclass
class BriefContext:
    """Everything an explainer is allowed to know about one machine.

    Passed as a plain record so the template renderer and the LLM prompt are
    working from the same facts.
    """

    machine_id: str
    product_type: str
    sensors: dict[str, float]
    derived: dict[str, float]
    probability: float
    threshold: float
    decision: str
    mode_probabilities: dict[str, float]
    drivers: list[dict] = field(default_factory=list)
    model_name: str = "final_gbm_physics"
    cost_false_negative: float = 10.0
    cost_false_positive: float = 1.0
    dataset_note: str = ""

    def as_prompt_payload(self) -> dict:
        return {
            "machine_id": self.machine_id,
            "product_type": self.product_type,
            "sensors": {k: round(v, 3) for k, v in self.sensors.items()},
            "derived": {k: round(v, 3) for k, v in self.derived.items()},
            "failure_probability": round(self.probability, 4),
            "decision_threshold": self.threshold,
            "decision": self.decision,
            "mode_probabilities": {
                k: round(v, 4) for k, v in self.mode_probabilities.items()
            },
            "top_drivers": self.drivers[:5],
            "cost_ratio": self.cost_false_negative / self.cost_false_positive,
        }


class Explainer(Protocol):
    name: str

    def available(self) -> bool: ...

    def explain(self, context: BriefContext) -> str: ...
