"""Predictive maintenance on the UCI AI4I 2020 dataset.

A gradient-boosting failure model with a cost-based decision threshold,
per-failure-mode heads, an honest baseline comparison, and a maintenance
brief explainer that runs on a template by default and through an
OpenAI-compatible endpoint when one is configured.
"""

__version__ = "1.0.0"

from .config import ExperimentConfig  # noqa: F401
