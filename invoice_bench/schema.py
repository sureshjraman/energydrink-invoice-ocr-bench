"""The invoice fields every engine must extract.

Fields follow the Trade Spend Workbench spec, requirement RD-01:
header (vendor, invoice no., date, total) and every line
(retailer, program type, period, units, rate, amount).

To add or change a field: edit the models below, then update
`HEADER_FIELDS` / `LINE_FIELDS` and the comparison rule for the field
in `scoring.py`. Every engine reads the schema from here.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

# ENERGYDRINK trade program codes (workbench `ProgramCode`).
PROGRAM_TYPES = {
    "SCAN": "Scan / scan-based rebate paid per unit sold",
    "PURCH": "Purchase / off-invoice or bill-back allowance per unit bought",
    "SLOT": "Slotting / new item placement fee",
    "SELL": "Sell-in / distributor sell-in allowance",
    "FREE": "Free goods / free fill",
    "POP": "Point-of-purchase display, ad, feature or other marketing fee",
}


class InvoiceLine(BaseModel):
    retailer: str = Field(description="Retailer or customer the line is billed for, as written")
    description: str = Field(description="Line description as written, or empty string")
    program_type: Optional[str] = Field(
        description="One of SCAN, PURCH, SLOT, SELL, FREE, POP; null if it cannot be determined"
    )
    period_from: Optional[str] = Field(description="Activity period start, ISO date YYYY-MM-DD")
    period_to: Optional[str] = Field(description="Activity period end, ISO date YYYY-MM-DD")
    units: Optional[float] = Field(description="Units / cases / quantity, null if not shown")
    rate: Optional[float] = Field(description="Rate per unit, null if not shown")
    amount: float = Field(description="Line amount billed, positive number, no currency sign")


class Invoice(BaseModel):
    vendor_name: str = Field(description="Company that issued the invoice")
    invoice_number: str = Field(description="Invoice number exactly as printed")
    invoice_date: Optional[str] = Field(description="Invoice date, ISO YYYY-MM-DD")
    bill_to: Optional[str] = Field(description="Billed-to company name")
    currency: Optional[str] = Field(description="ISO currency code, e.g. USD")
    subtotal: Optional[float] = Field(description="Subtotal before tax, null if not shown")
    tax: Optional[float] = Field(description="Tax amount, null if not shown")
    total: float = Field(description="Invoice total / amount due")
    lines: list[InvoiceLine] = Field(description="Every billed line, in document order")


HEADER_FIELDS = ["vendor_name", "invoice_number", "invoice_date", "bill_to", "total"]
LINE_FIELDS = ["retailer", "program_type", "period_from", "period_to", "units", "rate", "amount"]

_program_list = "\n".join(f"- {k}: {v}" for k, v in PROGRAM_TYPES.items())

EXTRACTION_PROMPT = f"""You are extracting data from a trade-promotion invoice billed to ENERGYDRINK.
Read every page and return a single JSON object with the invoice header and EVERY billed line.

Rules:
- Dates must be ISO format YYYY-MM-DD. A period written "03/01/27 - 03/28/27" is period_from 2027-03-01, period_to 2027-03-28.
- Money and quantities are plain numbers: no currency signs, no thousands separators.
- program_type must be one of these codes, inferred from the line's wording if no code is printed:
{_program_list}
  Use null only if the line gives no hint.
- Include only billed lines. Do not include subtotal, tax or total rows as lines.
- If a field is not on the document, use null. Never invent values.
"""

# A plain JSON schema for engines that accept one (Ollama `format`, OpenAI-style APIs).
INVOICE_JSON_SCHEMA = Invoice.model_json_schema()


def schema_hint() -> str:
    """Compact description of the expected JSON, for models without schema-constrained output."""
    return (
        "Return ONLY JSON (no markdown) shaped like:\n"
        '{"vendor_name": str, "invoice_number": str, "invoice_date": "YYYY-MM-DD"|null, '
        '"bill_to": str|null, "currency": str|null, "subtotal": number|null, "tax": number|null, '
        '"total": number, "lines": [{"retailer": str, "description": str, '
        '"program_type": "SCAN"|"PURCH"|"SLOT"|"SELL"|"FREE"|"POP"|null, '
        '"period_from": "YYYY-MM-DD"|null, "period_to": "YYYY-MM-DD"|null, '
        '"units": number|null, "rate": number|null, "amount": number}]}'
    )
