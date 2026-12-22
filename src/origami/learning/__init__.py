"""Adaptive relational training for binary decisions and full-text generation."""

from .core import Settings, Controller, Frame, capability_map
from .trainer import AdaptiveTrainer, export_update, questions

__all__ = [
    "Settings",
    "Controller",
    "Frame",
    "capability_map",
    "AdaptiveTrainer",
    "export_update",
    "questions",
]

from .generative import GenerationSettings, GenerativeTrainer

__all__ += ["GenerationSettings", "GenerativeTrainer"]

from .preservation import Preservation

__all__ += ["Preservation"]
