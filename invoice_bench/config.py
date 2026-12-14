"""Load engines.yaml, substituting ${ENV_VAR} references (keys stay out of the file)."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "engines.yaml"
_ENV = re.compile(r"\$\{([A-Z0-9_]+)\}")


def _expand(v):
    if isinstance(v, str):
        return _ENV.sub(lambda m: os.environ.get(m.group(1), ""), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_engine_specs(path: str | Path | None = None, include_disabled: bool = True) -> list[dict]:
    load_dotenv(ROOT / ".env")
    p = Path(path) if path else DEFAULT_CONFIG
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    specs = [_expand(s) for s in data.get("engines", [])]
    return [s for s in specs if include_disabled or s.get("enabled", True)]
