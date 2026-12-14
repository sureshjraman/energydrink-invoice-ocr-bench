"""Engine registry. To add a model: write an Engine subclass and list it in ENGINE_TYPES."""
from __future__ import annotations

from .base import ConfigField, Engine, ExtractionResult
from .claude import ClaudeEngine
from .ocr_rules import OcrRulesEngine
from .vlm import OllamaEngine, OpenAICompatibleEngine

ENGINE_TYPES: dict[str, type[Engine]] = {
    e.type: e for e in (OcrRulesEngine, OllamaEngine, OpenAICompatibleEngine, ClaudeEngine)
}


def build_engine(spec: dict) -> Engine:
    """spec = {"type": ..., "name": ..., <config fields>} as in engines.yaml."""
    spec = dict(spec)
    etype = spec.pop("type")
    spec.pop("enabled", None)
    if etype not in ENGINE_TYPES:
        raise ValueError(f"Unknown engine type {etype!r}; known: {', '.join(ENGINE_TYPES)}")
    return ENGINE_TYPES[etype](**spec)


__all__ = ["ConfigField", "Engine", "ExtractionResult", "ENGINE_TYPES", "build_engine"]
