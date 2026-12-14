"""Classic OCR + rule-based parsing (no LLM).

1. OCR each page into word boxes (RapidOCR = PaddleOCR models on ONNX; or Tesseract).
2. Group boxes into visual rows.
3. Regexes read the header; the line table is rebuilt from the column header's x-positions.

This is the open-source, CPU-only, zero-cost baseline the model-based engines are compared against.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from functools import lru_cache
from typing import Optional

import numpy as np

from ..document import Document
from ..schema import Invoice, InvoiceLine
from .base import ConfigField, Engine, ExtractionResult


@dataclass
class Tok:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def xc(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def h(self) -> float:
        return self.y1 - self.y0


# ---------------- OCR backends ----------------

@lru_cache(maxsize=1)
def _rapid():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def ocr_rapid(img) -> list[Tok]:
    result, _ = _rapid()(np.array(img))
    toks = []
    for box, text, _score in result or []:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        toks.append(Tok(text.strip(), min(xs), min(ys), max(xs), max(ys)))
    return [t for t in toks if t.text]


def ocr_tesseract(img) -> list[Tok]:
    import pytesseract  # optional: pip install pytesseract + the Tesseract binary

    d = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config="--psm 6")
    # Merge words into phrases: same line, gap smaller than ~1 char height.
    toks: list[Tok] = []
    key_prev = None
    for i, w in enumerate(d["text"]):
        w = w.strip()
        if not w or float(d["conf"][i]) < 0:
            continue
        t = Tok(w, d["left"][i], d["top"][i], d["left"][i] + d["width"][i], d["top"][i] + d["height"][i])
        if toks and (d["block_num"][i], d["par_num"][i], d["line_num"][i]) == key_prev and t.x0 - toks[-1].x1 < 0.9 * t.h:
            p = toks[-1]
            toks[-1] = Tok(p.text + " " + w, p.x0, min(p.y0, t.y0), t.x1, max(p.y1, t.y1))
        else:
            toks.append(t)
        key_prev = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
    return toks


# ---------------- parsing helpers ----------------

MONEY = re.compile(r"\(?-?\$?\s?\d{1,3}(?:[,\s]\d{3})*(?:\.\d{2})\)?|\(?-?\$?\d+\.\d{2}\)?")
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec"
DATE_PATTERNS = [
    re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"),
    re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b"),
    re.compile(rf"\b({MONTHS})[a-z]*\.?\s*(\d{{1,2}}),?\s*(\d{{4}})\b", re.I),
    re.compile(rf"\b(\d{{1,2}})[-\s]({MONTHS})[a-z]*[-\s](\d{{2,4}})\b", re.I),
]
MON_IDX = {m: i + 1 for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])}


def _year(y: str) -> int:
    y = int(y)
    return y + 2000 if y < 100 else y


def find_dates(s: str) -> list[str]:
    """All dates in a string, ISO formatted, in order of appearance."""
    found = []
    for i, pat in enumerate(DATE_PATTERNS):
        for m in pat.finditer(s):
            try:
                g = m.groups()
                if i == 0:
                    d = date(int(g[0]), int(g[1]), int(g[2]))
                elif i == 1:
                    d = date(_year(g[2]), int(g[0]), int(g[1]))
                elif i == 2:
                    d = date(int(g[2]), MON_IDX[g[0][:3].lower()], int(g[1]))
                else:
                    d = date(_year(g[2]), MON_IDX[g[1][:3].lower()], int(g[0]))
                found.append((m.start(), d.isoformat()))
            except (ValueError, KeyError):
                pass
    return [d for _, d in sorted(found)]


def to_money(s: str) -> Optional[float]:
    m = MONEY.findall(s.replace("S", "$") if re.search(r"S\d", s) else s)
    if not m:
        return None
    v = m[-1]
    neg = v.startswith("(") or v.startswith("-")
    v = re.sub(r"[^\d.]", "", v)
    try:
        return -float(v) if neg else float(v)
    except ValueError:
        return None


def to_num(s: str) -> Optional[float]:
    m = NUM.findall(s.replace("$", ""))
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


PROGRAM_WORDS = [
    ("SCAN", r"\bscan"), ("SLOT", r"slot"), ("SELL", r"sell[\s-]?in"),
    ("FREE", r"free\s*(goods|fill|product)|\bfree\b"),
    ("PURCH", r"purch|off[\s-]?invoice|bill[\s-]?back|\bOI\b|\bBB\b"),
    ("POP", r"\bpop\b|display|\bad\b|advert|feature|circular|endcap|end cap|marketing|food show|booth"),
]


def program_from(text: str) -> Optional[str]:
    up = text.upper()
    for code in ("SCAN", "PURCH", "SLOT", "SELL", "FREE", "POP"):
        if re.search(rf"\b{code}\b", up):
            return code
    for code, pat in PROGRAM_WORDS:
        if re.search(pat, text, re.I):
            return code
    return None


# Column header keywords, checked in order (first match wins).
COLUMN_KEYS = [
    ("program", r"program|promo\s*type|^type$|event\s*type"),
    ("from", r"^(from|start|begin)|start\s*date|period\s*start"),
    ("to", r"^(to|end|thru|through)$|end\s*date|period\s*end"),
    ("period", r"period|activity|dates|event\s*dates"),
    ("retailer", r"retailer|customer|account|store|banner|ship[\s-]*to|chain"),
    ("units", r"units|qty|quantity|cases|\bcs\b|volume"),
    ("rate", r"rate|per\s*unit|unit\s*price|price|allow"),
    ("amount", r"amount|ext|extended|line\s*total|billed|^total$"),
    ("description", r"descr|promotion|details|item|memo"),
]


# Single header words, for fuzzy matching OCR misreads ("Amcunt") and splitting merged cells.
HEADER_WORDS = {
    "retailer": "retailer", "customer": "retailer", "account": "retailer", "store": "retailer",
    "program": "program", "type": "program", "promotion": "description", "description": "description",
    "period": "period", "dates": "period", "start": "from", "from": "from", "end": "to", "to": "to",
    "units": "units", "qty": "units", "quantity": "units", "cases": "units",
    "rate": "rate", "price": "rate", "amount": "amount", "ext": "amount", "extended": "amount",
}


def split_header_token(tok: Tok) -> list[Tok]:
    """OCR often merges adjacent header cells ("Rate/UnitExt.Amount"). Split at a second header word."""
    low = tok.text.lower()
    cuts = sorted({m.start() for w in ("amount", "ext", "units", "rate", "qty", "end", "program", "period", "cases")
                   for m in re.finditer(w, low) if m.start() > 2})
    # keep a cut only if both sides still name a column, and don't split inside words like "Rate/Unit"
    for c in cuts:
        a, b = tok.text[:c].strip(" ./"), tok.text[c:].strip(" ./")
        if column_kind(a, fuzzy=False) and column_kind(b, fuzzy=False) and column_kind(a, fuzzy=False) != column_kind(b, fuzzy=False):
            xm = tok.x0 + (tok.x1 - tok.x0) * c / max(1, len(tok.text))
            return [Tok(a, tok.x0, tok.y0, xm, tok.y1), *split_header_token(Tok(b, xm, tok.y0, tok.x1, tok.y1))]
    return [tok]


def column_kind(text: str, fuzzy: bool = True) -> Optional[str]:
    t = text.strip().lower()
    for kind, pat in COLUMN_KEYS:
        if re.search(pat, t):
            return kind
    if fuzzy and 3 <= len(t) <= 14:
        from rapidfuzz import process, fuzz

        m = process.extractOne(t, HEADER_WORDS.keys(), scorer=fuzz.ratio, score_cutoff=80)
        if m:
            return HEADER_WORDS[m[0]]
    return None


def group_rows(toks: list[Tok]) -> list[list[Tok]]:
    if not toks:
        return []
    med_h = float(np.median([t.h for t in toks])) or 10
    rows: list[list[Tok]] = []
    for t in sorted(toks, key=lambda t: t.yc):
        if rows and abs(t.yc - np.mean([r.yc for r in rows[-1]])) < 0.55 * med_h:
            rows[-1].append(t)
        else:
            rows.append([t])
    return [sorted(r, key=lambda t: t.x0) for r in rows]


def row_text(r: list[Tok]) -> str:
    return "  ".join(t.text for t in r)


STOP = re.compile(r"sub\s*-?total|\btotal\b|\btax\b|amount\s*due|balance|remit|thank", re.I)


def _header_value(rows: list[list[Tok]], label: re.Pattern, i_hint: int = 0) -> Optional[tuple[str, int]]:
    """Text after a label on the same row, or the token right below it."""
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            m = label.search(t.text)
            if not m:
                continue
            rest = t.text[m.end():].strip(" :#")
            if rest:
                return rest, i
            # next token on the same row, to the right
            right = [u for u in r[j + 1:] if u.x0 >= t.x0]
            if right:
                return right[0].text.strip(" :#"), i
            # token below, horizontally overlapping
            if i + 1 < len(rows):
                below = [u for u in rows[i + 1] if u.x1 > t.x0 - t.h and u.x0 < t.x1 + 3 * t.h]
                if below:
                    return below[0].text.strip(" :#"), i
    return None


INV_NO = re.compile(r"invoice\s*(?:no\.?|number|num|#)|inv\.?\s*(?:no\.?|#)|bill\s*(?:no\.?|#)", re.I)
INV_DATE = re.compile(r"(?<!due\s)(?:invoice\s*)?date(?!\s*range)", re.I)
BILL_TO = re.compile(r"bill(?:ed)?\s*to|sold\s*to|customer\s*:", re.I)


def parse_tokens(pages: list[list[Tok]]) -> tuple[Invoice, str]:
    all_rows = [group_rows(p) for p in pages]
    text = "\n".join(row_text(r) for rows in all_rows for r in rows)
    first = all_rows[0] if all_rows else []

    # ---- header ----
    vendor = ""
    for r in first[:6]:
        t = row_text(r)
        if re.search(r"[A-Za-z]{3}", t) and not re.fullmatch(r"\s*(tax\s*)?invoice\s*", t, re.I) and not INV_NO.search(t):
            vendor = re.split(r"\s{2,}", t)[0].strip()
            break
    inv_no = ""
    v = _header_value(first, INV_NO)
    if v:
        inv_no = v[0].split()[0] if v[0] else ""
    inv_date = None
    for r in first:
        t = row_text(r)
        if INV_DATE.search(t) and not re.search(r"due\s*date|period|ship", t, re.I):
            ds = find_dates(t)
            if ds:
                inv_date = ds[0]
                break
    if not inv_date:
        v = _header_value(first, INV_DATE)
        if v:
            ds = find_dates(v[0])
            inv_date = ds[0] if ds else None
    bill_to = None
    v = _header_value(first, BILL_TO)
    if v:
        bill_to = v[0] or None

    subtotal = tax = total = None
    for rows in all_rows:
        for r in rows:
            t = row_text(r)
            if re.search(r"sub\s*-?total", t, re.I):
                subtotal = to_money(t)
            elif re.search(r"\btax\b", t, re.I) and to_money(t) is not None:
                tax = to_money(t)
            elif re.search(r"total|amount\s*due|balance\s*due", t, re.I) and to_money(t) is not None:
                total = to_money(t)  # last one wins (grand total sits at the bottom)

    # ---- line table ----
    lines: list[InvoiceLine] = []
    cols: Optional[list[tuple[str, float, float]]] = None
    for rows in all_rows:
        in_table = cols is not None  # table may continue from the previous page
        for r in rows:
            kinds = [(column_kind(s.text), s) for t in r for s in split_header_token(t)]
            named = [(k, t) for k, t in kinds if k]
            if len({k for k, _ in named}) >= 3 and any(k == "amount" for k, _ in named):
                cols = [(k, t.x0, t.x1) for k, t in named]
                in_table = True
                continue
            if not in_table or cols is None:
                continue
            t_all = row_text(r)
            if STOP.search(t_all) and not re.search(r"display|scan", t_all, re.I):
                in_table = False
                continue
            cells: dict[str, list[str]] = {}
            for tok in r:
                k = _nearest_col(tok, cols)
                cells.setdefault(k, []).append(tok.text)
            cell = {k: " ".join(v) for k, v in cells.items()}
            amount = to_money(cell.get("amount", ""))
            if amount is None:
                # wrapped text: continuation of the previous line's retailer / description
                if lines and t_all.strip() and not MONEY.search(t_all):
                    if cell.get("retailer"):
                        lines[-1].retailer = (lines[-1].retailer + " " + cell["retailer"]).strip()
                    if cell.get("description"):
                        lines[-1].description = (lines[-1].description + " " + cell["description"]).strip()
                continue
            pf = pt = None
            if "from" in cell or "to" in cell:
                d1, d2 = find_dates(cell.get("from", "")), find_dates(cell.get("to", ""))
                pf, pt = (d1[0] if d1 else None), (d2[0] if d2 else None)
            if not pf:
                ds = find_dates(cell.get("period", "") or t_all)
                if ds:
                    pf, pt = ds[0], ds[-1] if len(ds) > 1 else ds[0]
            desc = cell.get("description", "")
            prog = program_from(cell.get("program", "")) or program_from(desc)
            lines.append(InvoiceLine(
                retailer=cell.get("retailer", "").strip(),
                description=desc.strip(),
                program_type=prog,
                period_from=pf,
                period_to=pt,
                units=to_num(cell["units"]) if cell.get("units") else None,
                rate=to_money(cell["rate"]) if cell.get("rate") and to_money(cell["rate"]) is not None
                else (to_num(cell["rate"]) if cell.get("rate") else None),
                amount=amount,
            ))

    if total is None:
        total = round(sum(l.amount for l in lines), 2)
    inv = Invoice(vendor_name=vendor, invoice_number=inv_no, invoice_date=inv_date, bill_to=bill_to,
                  currency="USD" if "$" in text or "USD" in text else None,
                  subtotal=subtotal, tax=tax, total=total, lines=lines)
    return inv, text


def _nearest_col(tok: Tok, cols: list[tuple[str, float, float]]) -> str:
    best, best_d = cols[0][0], 1e9
    for k, x0, x1 in cols:
        if tok.x0 <= x1 and tok.x1 >= x0:  # overlap with the header cell
            ov = min(tok.x1, x1) - max(tok.x0, x0)
            d = -ov
        else:
            d = min(abs(tok.x0 - x1), abs(tok.x1 - x0))
        if d < best_d:
            best, best_d = k, d
    return best


class OcrRulesEngine(Engine):
    type = "ocr_rules"
    label = "Classic OCR + rules (open source, CPU, free)"
    description = ("RapidOCR (PaddleOCR models on ONNX) or Tesseract reads the text; rule-based parsing "
                   "rebuilds the header and line table. No AI model involved, no key, runs offline.")
    config_fields = [
        ConfigField("backend", "OCR backend", "rapidocr", options=["rapidocr", "tesseract"],
                    help="tesseract needs the Tesseract binary + `pip install pytesseract`."),
        ConfigField("dpi", "Render DPI", 200, kind="int"),
        ConfigField("max_pages", "Max pages", 20, kind="int"),
    ]

    @property
    def model(self) -> str:
        return self.config["backend"]

    def extract(self, doc: Document, res: ExtractionResult) -> None:
        ocr = ocr_rapid if self.config["backend"] == "rapidocr" else ocr_tesseract
        pages = [ocr(img) for img in doc.pages(dpi=int(self.config["dpi"]), max_pages=int(self.config["max_pages"]))]
        inv, text = parse_tokens(pages)
        res.invoice, res.raw_text, res.cost_usd = inv, text, 0.0
        if not inv.lines:
            res.notes.append("no line table found: column headers not recognised")
