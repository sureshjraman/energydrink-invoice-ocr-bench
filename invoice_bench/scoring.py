"""Accuracy scoring against a ground-truth invoice, plus checks that need no ground truth.

Field rules
- money / numbers: equal within 0.01 (amounts) or 0.0001 (rates)
- dates: same ISO date
- invoice number: same after removing spaces, case and punctuation
- names (vendor, retailer, bill-to): fuzzy token similarity >= 0.85
- program type: same code

Lines are matched one-to-one between prediction and truth (greedy on a similarity
score) before their fields are compared; a missing line counts every field wrong.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

from rapidfuzz import fuzz

from .schema import HEADER_FIELDS, LINE_FIELDS, Invoice, InvoiceLine

NAME_THRESHOLD = 85


def _norm_id(s: Any) -> str:
    return re.sub(r"[^A-Z0-9]", "", str(s or "").upper())


def _norm_name(s: Any) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower())
    s = re.sub(r"\b(inc|llc|ltd|co|corp|corporation|company|the)\b", " ", s)
    return " ".join(s.split())


def field_equal(name: str, pred: Any, truth: Any) -> bool:
    if truth is None or truth == "":
        return pred is None or pred == ""
    if pred is None or pred == "":
        return False
    if name in ("total", "subtotal", "tax", "amount", "units"):
        try:
            return abs(float(pred) - float(truth)) <= 0.011
        except (TypeError, ValueError):
            return False
    if name == "rate":
        try:
            return abs(float(pred) - float(truth)) <= 0.0001 + 1e-9
        except (TypeError, ValueError):
            return False
    if name in ("invoice_date", "period_from", "period_to"):
        return str(pred)[:10] == str(truth)[:10]
    if name == "invoice_number":
        return _norm_id(pred) == _norm_id(truth)
    if name == "program_type":
        return str(pred).upper().strip() == str(truth).upper().strip()
    if name in ("vendor_name", "retailer", "bill_to"):
        a, b = _norm_name(pred), _norm_name(truth)
        # OCR often drops spaces ("NorthstarPharmacy"); compare with and without them
        return max(fuzz.token_set_ratio(a, b), fuzz.ratio(a.replace(" ", ""), b.replace(" ", ""))) >= NAME_THRESHOLD
    return str(pred).strip().lower() == str(truth).strip().lower()


def _line_similarity(p: InvoiceLine, t: InvoiceLine) -> float:
    """Pairing score; 0 when neither the amount nor the retailer matches (then it is a missing + an extra line)."""
    amt_ok = field_equal("amount", p.amount, t.amount)
    a, b = _norm_name(p.retailer), _norm_name(t.retailer)
    ret = max(fuzz.token_set_ratio(a, b), fuzz.ratio(a.replace(" ", ""), b.replace(" ", ""))) / 100
    if not amt_ok and ret < 0.7:
        return 0.0
    s = 3.0 if amt_ok else 0.0
    s += ret * 2
    s += field_equal("period_from", p.period_from, t.period_from) + field_equal("program_type", p.program_type, t.program_type)
    return s


def align_lines(pred: list[InvoiceLine], truth: list[InvoiceLine]) -> list[tuple[Optional[int], Optional[int]]]:
    """Greedy one-to-one alignment. Returns (pred_idx, truth_idx) pairs; None = unmatched."""
    pairs = sorted(((_line_similarity(p, t), i, j) for i, p in enumerate(pred) for j, t in enumerate(truth)), reverse=True)
    used_p, used_t, out = set(), set(), []
    for s, i, j in pairs:
        if s < 1.5 or i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        out.append((i, j))
    out += [(None, j) for j in range(len(truth)) if j not in used_t]
    out += [(i, None) for i in range(len(pred)) if i not in used_p]
    return out


@dataclass
class Score:
    field_accuracy: float            # all header + line fields
    header_accuracy: float
    line_field_accuracy: float
    line_amount_accuracy: float      # spec AC1: share of truth line amounts read correctly
    line_precision: float
    line_recall: float
    lines_pred: int
    lines_truth: int
    total_correct: bool
    per_field: dict[str, tuple[int, int]] = field(default_factory=dict)  # field -> (correct, total)
    header_detail: dict[str, bool] = field(default_factory=dict)
    line_detail: list[dict] = field(default_factory=list)  # per truth line: {field: bool}, plus "_pred" index


def score(pred: Optional[Invoice], truth: Invoice) -> Score:
    per_field: dict[str, list[int]] = {f: [0, 0] for f in HEADER_FIELDS + LINE_FIELDS}
    header_detail = {}
    for f in HEADER_FIELDS:
        ok = pred is not None and field_equal(f, getattr(pred, f), getattr(truth, f))
        header_detail[f] = ok
        per_field[f][0] += ok
        per_field[f][1] += 1

    pred_lines = pred.lines if pred else []
    pairs = align_lines(pred_lines, truth.lines)
    line_detail: list[dict] = [None] * len(truth.lines)  # type: ignore[list-item]
    matched = 0
    for i, j in pairs:
        if j is None:
            continue
        t = truth.lines[j]
        p = pred_lines[i] if i is not None else None
        d = {"_pred": i}
        for f in LINE_FIELDS:
            ok = p is not None and field_equal(f, getattr(p, f), getattr(t, f))
            d[f] = ok
            per_field[f][0] += ok
            per_field[f][1] += 1
        line_detail[j] = d
        matched += i is not None

    hc = sum(header_detail.values())
    lc = sum(per_field[f][0] for f in LINE_FIELDS)
    lt = sum(per_field[f][1] for f in LINE_FIELDS)
    # extra (hallucinated / split) lines cost precision and also count against field accuracy
    extra = sum(1 for i, j in pairs if j is None) * len(LINE_FIELDS)
    all_c, all_t = hc + lc, len(HEADER_FIELDS) + lt + extra
    amt_c, amt_t = per_field["amount"]
    return Score(
        field_accuracy=all_c / all_t if all_t else 1.0,
        header_accuracy=hc / len(HEADER_FIELDS),
        line_field_accuracy=lc / lt if lt else 1.0,
        line_amount_accuracy=amt_c / amt_t if amt_t else 1.0,
        line_precision=matched / len(pred_lines) if pred_lines else (1.0 if not truth.lines else 0.0),
        line_recall=matched / len(truth.lines) if truth.lines else 1.0,
        lines_pred=len(pred_lines),
        lines_truth=len(truth.lines),
        total_correct=header_detail["total"],
        per_field={k: (v[0], v[1]) for k, v in per_field.items()},
        header_detail=header_detail,
        line_detail=line_detail,
    )


# ---------------- checks without ground truth ----------------

def lines_sum_to_total(inv: Optional[Invoice]) -> Optional[bool]:
    """Spec RD-04: the lines (plus tax) must sum to the invoice total."""
    if inv is None or not inv.lines:
        return None
    s = sum(l.amount for l in inv.lines) + (inv.tax or 0)
    return abs(s - inv.total) <= 0.02 or abs(sum(l.amount for l in inv.lines) - inv.total) <= 0.02


def agreement(invoices: dict[str, Optional[Invoice]]) -> dict[str, float]:
    """Share of header fields + line amounts on which each engine agrees with the majority of the others.

    A rough proxy when no ground truth exists: an engine that disagrees with everyone is probably wrong.
    """
    names = [n for n, inv in invoices.items() if inv is not None]
    if len(names) < 2:
        return {}
    out = {}
    for n in names:
        me, agree, total = invoices[n], 0, 0
        others = [invoices[o] for o in names if o != n]
        for f in HEADER_FIELDS:
            votes = sum(field_equal(f, getattr(me, f), getattr(o, f)) for o in others)
            agree += votes * 2 >= len(others)
            total += 1
        # line amounts as a multiset
        mine = Counter(round(l.amount, 2) for l in me.lines)
        for amt, cnt in mine.items():
            votes = sum(min(cnt, Counter(round(l.amount, 2) for l in o.lines)[amt]) == cnt for o in others)
            agree += cnt if votes * 2 >= len(others) else 0
            total += cnt
        out[n] = agree / total if total else 0.0
    return out
