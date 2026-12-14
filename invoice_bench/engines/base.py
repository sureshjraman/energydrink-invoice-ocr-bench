"""Engine interface. Add a new OCR/extraction model by subclassing `Engine`."""
from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Optional

from pydantic import ValidationError

from ..document import Document
from ..schema import Invoice


@dataclass
class ConfigField:
    """One setting an engine needs; the UI renders a widget for each."""

    key: str
    label: str
    default: Any = ""
    secret: bool = False          # rendered as a password box, never logged or saved
    help: str = ""
    options: Optional[list] = None  # renders a select box when set
    kind: str = "text"            # text | int | float | bool


@dataclass
class ExtractionResult:
    engine_name: str
    engine_type: str
    model: str
    invoice: Optional[Invoice] = None
    raw_text: str = ""            # OCR text or raw model reply, for inspection
    latency_s: float = 0.0
    cost_usd: Optional[float] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    error: Optional[str] = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.invoice is not None and self.error is None


class Engine(ABC):
    type: ClassVar[str]
    label: ClassVar[str]
    description: ClassVar[str] = ""
    config_fields: ClassVar[list[ConfigField]] = []

    def __init__(self, name: str | None = None, **config: Any):
        self.name = name or self.label
        self.config = {f.key: f.default for f in self.config_fields}
        self.config.update({k: v for k, v in config.items() if v not in (None, "")})

    @property
    def model(self) -> str:
        return str(self.config.get("model") or self.config.get("backend") or self.type)

    def run(self, doc: Document) -> ExtractionResult:
        """Times `extract` and turns exceptions into an error result, so one engine never stops the others."""
        res = ExtractionResult(engine_name=self.name, engine_type=self.type, model=self.model)
        t0 = time.perf_counter()
        try:
            self.extract(doc, res)
        except Exception as e:  # noqa: BLE001 - surfaced in the UI per engine
            res.error = f"{type(e).__name__}: {e}"
        res.latency_s = time.perf_counter() - t0
        return res

    @abstractmethod
    def extract(self, doc: Document, res: ExtractionResult) -> None:
        """Fill `res.invoice` (and raw_text/cost/notes) for the document."""


# ---------- helpers shared by LLM / VLM engines ----------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_invoice_json(text: str) -> Invoice:
    """Parse a model's JSON reply into an Invoice, tolerating code fences and leading prose."""
    t = _FENCE.sub("", text.strip())
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("model reply contains no JSON object")
    data = json.loads(t[start : end + 1])
    data = _coerce(data)
    try:
        return Invoice.model_validate(data)
    except ValidationError as e:
        raise ValueError(f"reply JSON does not match the invoice schema: {e.errors()[:3]}") from e


def _num(v: Any) -> Any:
    if isinstance(v, str):
        s = v.replace("$", "").replace(",", "").strip()
        if s.startswith("(") and s.endswith(")"):
            s = "-" + s[1:-1]
        try:
            return float(s)
        except ValueError:
            return None if s == "" else v
    return v


def _coerce(d: dict) -> dict:
    """Small repairs for open models that return '1,234.50' strings or miss optional keys."""
    for k in ("subtotal", "tax", "total"):
        d[k] = _num(d.get(k))
    for k in ("invoice_date", "bill_to", "currency", "subtotal", "tax"):
        d.setdefault(k, None)
    if d.get("total") is None:
        d["total"] = 0.0
    for k in ("vendor_name", "invoice_number"):
        d[k] = "" if d.get(k) is None else str(d[k])
    lines = []
    for ln in d.get("lines") or []:
        if not isinstance(ln, dict):
            continue
        for k in ("units", "rate", "amount"):
            ln[k] = _num(ln.get(k))
        for k in ("program_type", "period_from", "period_to"):
            ln.setdefault(k, None)
        ln["retailer"] = str(ln.get("retailer") or "")
        ln["description"] = str(ln.get("description") or "")
        if ln.get("amount") is None:
            continue
        if isinstance(ln.get("program_type"), str):
            ln["program_type"] = ln["program_type"].strip().upper() or None
        lines.append(ln)
    d["lines"] = lines
    return d
