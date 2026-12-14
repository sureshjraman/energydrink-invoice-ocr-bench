"""Generate synthetic trade invoices billed to ENERGYDRINK, with ground-truth JSON.

All vendors and retailers are fictional; every page is watermarked SAMPLE.
Three layouts, a multi-page packet, and two 'scanned' copies (rotation, blur, noise, JPEG).

    python scripts/make_samples.py            # writes samples/
"""
from __future__ import annotations

import io
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from invoice_bench.document import Document  # noqa: E402

OUT = ROOT / "samples"
W, H = letter
BILL_TO = "ENERGYDRINK USA"
RETAILERS = ["FreshWay Grocery", "Northstar Pharmacy", "QuickStop Convenience", "Sunbelt Markets",
             "Harbor Foods", "ValuePlus Drug", "Pinecrest Grocers", "Cornerstone C-Store",
             "Bayview Supermarkets", "Redwood Food & Drug", "Summit Fuel Stops", "Lakeside Grocery Co-op"]
PRODUCTS = ["625ml", "21oz", "Zero 625ml", "12-pack"]
PROGRAM_TEXT = {
    "SCAN": ["Scan rebate", "Scan-based allowance"],
    "PURCH": ["Off-invoice allowance", "Bill-back allowance"],
    "SLOT": ["Slotting fee new item", "Slotting - new SKU placement"],
    "SELL": ["Sell-in allowance", "Distributor sell-in support"],
    "FREE": ["Free goods fill", "Free fill - new store"],
    "POP": ["Endcap display fee", "Circular ad feature", "Food show booth"],
}


def make_lines(rng: random.Random, n: int, start: date) -> list[dict]:
    lines = []
    for _ in range(n):
        prog = rng.choice(list(PROGRAM_TEXT))
        pf = start + timedelta(days=7 * rng.randint(0, 8))
        pt = pf + timedelta(days=rng.choice([6, 13, 27]))
        if prog in ("SLOT", "POP"):
            units, rate = None, None
            amount = float(rng.choice([250, 500, 750, 1200, 1500, 2500, 3250.5]))
        else:
            units = float(rng.randint(24, 4800))
            rate = rng.choice([0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 2.4])
            amount = round(units * rate, 2)
        retailer = rng.choice(RETAILERS)
        if rng.random() < 0.4:
            retailer += f" #{rng.randint(100, 999)}"
        desc = f"{rng.choice(PRODUCTS)} {rng.choice(PROGRAM_TEXT[prog]).lower()}"[:28].strip()
        lines.append(dict(retailer=retailer, description=desc,
                          program_type=prog, period_from=pf.isoformat(), period_to=pt.isoformat(),
                          units=units, rate=rate, amount=amount))
    return lines


def money(v: float | None) -> str:
    return "" if v is None else f"${v:,.2f}"


def watermark(c: canvas.Canvas):
    c.saveState()
    c.setFillColor(colors.Color(0.85, 0.85, 0.85, alpha=0.5))
    c.setFont("Helvetica-Bold", 60)
    c.translate(W / 2, H / 2)
    c.rotate(35)
    c.drawCentredString(0, 0, "SAMPLE")
    c.restoreState()
    c.setFont("Helvetica", 7)
    c.setFillColor(colors.grey)
    c.drawString(36, 20, "Synthetic test data for OCR benchmarking. Not a real invoice.")
    c.setFillColor(colors.black)


def fmt_date(d: str, style: str) -> str:
    x = date.fromisoformat(d)
    return {"us2": x.strftime("%m/%d/%y"), "us4": x.strftime("%m/%d/%Y"), "long": x.strftime("%b %d, %Y"),
            "iso": d}[style]


# ---------------- layouts ----------------

def layout_distributor(c, inv, lines, cfg):
    """Vendor block left, INVOICE box right; columns Retailer | Program | Description | Period | Cases | Rate | Amount."""
    watermark(c)
    c.setFont("Helvetica-Bold", 16)
    c.drawString(36, H - 50, inv["vendor_name"])
    c.setFont("Helvetica", 9)
    c.drawString(36, H - 64, cfg["vendor_addr"])
    c.setFont("Helvetica-Bold", 20)
    c.drawRightString(W - 36, H - 50, "INVOICE")
    c.setFont("Helvetica", 10)
    c.drawRightString(W - 36, H - 70, f"Invoice No: {inv['invoice_number']}")
    c.drawRightString(W - 36, H - 84, f"Invoice Date: {fmt_date(inv['invoice_date'], 'us4')}")
    c.drawRightString(W - 36, H - 98, "Terms: Net 30")
    c.setFont("Helvetica-Bold", 10)
    c.drawString(36, H - 110, "Bill To:")
    c.setFont("Helvetica", 10)
    c.drawString(36, H - 124, inv["bill_to"])
    c.drawString(36, H - 138, "Attn: Trade Accounting")
    cols = [("Retailer", 36), ("Program", 160), ("Description", 205), ("Period", 345), ("Cases", 470), ("Rate", 515), ("Amount", 576)]
    return table(c, lines, cols, H - 170, cfg, period_style="us2", right_cols={"Cases", "Rate", "Amount"})


def layout_retailer(c, inv, lines, cfg):
    """Retailer bill-back: label/value stacked header; columns Customer | Promotion | Start | End | Units | Rate/Unit | Ext. Amount."""
    watermark(c)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(36, H - 48, inv["vendor_name"])
    c.setFont("Helvetica", 9)
    c.drawString(36, H - 62, cfg["vendor_addr"])
    c.setFont("Helvetica-Bold", 13)
    c.drawString(36, H - 92, "PROMOTIONAL BILLING STATEMENT")
    c.setFont("Helvetica", 9)
    labels = [("Bill No.", inv["invoice_number"], 330), ("Date", fmt_date(inv["invoice_date"], "long"), 460)]
    for lab, val, x in labels:
        c.setFont("Helvetica-Bold", 9)
        c.drawString(x, H - 112, lab)
        c.setFont("Helvetica", 10)
        c.drawString(x, H - 126, val)
    c.setFont("Helvetica-Bold", 9)
    c.drawString(36, H - 112, "Sold To")
    c.setFont("Helvetica", 10)
    c.drawString(36, H - 126, inv["bill_to"])
    cols = [("Customer", 36), ("Promotion", 160), ("Start", 330), ("End", 392), ("Units", 470), ("Rate/Unit", 520), ("Ext. Amount", 576)]
    return table(c, lines, cols, H - 160, cfg, period_style="long_split", right_cols={"Units", "Rate/Unit", "Ext. Amount"})


def table(c, lines, cols, y, cfg, period_style, right_cols, start_idx=0, header_repeat=True):
    def header(yy):
        c.setFillColor(colors.Color(0.9, 0.92, 0.96))
        c.rect(30, yy - 4, W - 60, 16, fill=1, stroke=0)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 8.5)
        for name, x in cols:
            (c.drawRightString if name in right_cols else c.drawString)(x, yy, name)
        return yy - 18

    y = header(y)
    c.setFont("Helvetica", 8.5)
    i = start_idx
    while i < len(lines):
        ln = lines[i]
        if y < 120:
            return i  # caller adds a page
        vals = {}
        name0 = cols[0][0]
        vals[name0] = ln["retailer"]
        if period_style == "us2":
            vals.update({"Program": ln["program_type"], "Description": ln["description"],
                         "Period": f"{fmt_date(ln['period_from'], 'us2')} - {fmt_date(ln['period_to'], 'us2')}",
                         "Cases": "" if ln["units"] is None else f"{ln['units']:,.0f}",
                         "Rate": "" if ln["rate"] is None else f"{ln['rate']:.2f}",
                         "Amount": money(ln["amount"])})
        elif period_style == "long_split":
            vals.update({"Promotion": ln["description"], "Start": fmt_date(ln["period_from"], "us2"),
                         "End": fmt_date(ln["period_to"], "us2"),
                         "Units": "" if ln["units"] is None else f"{ln['units']:,.0f}",
                         "Rate/Unit": "" if ln["rate"] is None else f"${ln['rate']:.2f}",
                         "Ext. Amount": money(ln["amount"])})
        else:  # iso multi-page
            vals.update({"Program Type": ln["program_type"], "From": fmt_date(ln["period_from"], "us4"),
                         "To": fmt_date(ln["period_to"], "us4"),
                         "Qty": "" if ln["units"] is None else f"{ln['units']:,.0f}",
                         "Rate": "" if ln["rate"] is None else f"{ln['rate']:.2f}",
                         "Amount": money(ln["amount"])})
        wrap = cfg.get("wrap") and len(vals[name0]) > 22
        for name, x in cols:
            v = str(vals.get(name, ""))
            if name == name0 and wrap:
                cut = v.rfind(" ", 0, 22)
                c.drawString(x, y, v[:cut])
                c.drawString(x, y - 10, v[cut + 1:])
                continue
            (c.drawRightString if name in right_cols else c.drawString)(x, y, v)
        y -= 24 if wrap else 14
        i += 1
    return y


def totals(c, inv, y):
    c.line(380, y + 6, W - 36, y + 6)
    c.setFont("Helvetica", 10)
    rows = [("Subtotal", inv["subtotal"])]
    if inv["tax"]:
        rows.append(("Tax", inv["tax"]))
    for lab, v in rows:
        c.drawString(400, y - 8, lab)
        c.drawRightString(W - 36, y - 8, money(v))
        y -= 16
    c.setFont("Helvetica-Bold", 11)
    c.drawString(400, y - 10, "Total Due")
    c.drawRightString(W - 36, y - 10, money(inv["total"]))
    c.setFont("Helvetica", 8)
    c.drawString(36, 60, "Please remit payment within 30 days. Questions: billing@example.com")


def build(spec: dict, rng: random.Random) -> tuple[bytes, dict]:
    lines = make_lines(rng, spec["n_lines"], spec["start"])
    sub = round(sum(l["amount"] for l in lines), 2)
    tax = round(sub * spec.get("tax_rate", 0), 2) if spec.get("tax_rate") else None
    inv = dict(vendor_name=spec["vendor"], invoice_number=spec["invoice_number"], invoice_date=spec["date"].isoformat(),
               bill_to=BILL_TO, currency="USD", subtotal=sub, tax=tax, total=round(sub + (tax or 0), 2), lines=lines)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    if spec["layout"] == "multipage":
        watermark(c)
        c.setFont("Helvetica-Bold", 16)
        c.drawString(36, H - 50, inv["vendor_name"])
        c.setFont("Helvetica", 9)
        c.drawString(36, H - 64, spec["vendor_addr"])
        c.setFont("Helvetica-Bold", 20)
        c.drawRightString(W - 36, H - 50, "INVOICE")
        c.setFont("Helvetica", 10)
        c.drawString(36, H - 96, f"Invoice #: {inv['invoice_number']}")
        c.drawString(36, H - 110, f"Date: {fmt_date(inv['invoice_date'], 'us4')}")
        c.drawString(300, H - 96, f"Bill To: {inv['bill_to']}")
        cols = [("Account", 36), ("Program Type", 200), ("From", 280), ("To", 350), ("Qty", 460), ("Rate", 510), ("Amount", 576)]
        page = 1
        y = table(c, lines, cols, H - 140, spec, "iso", {"Qty", "Rate", "Amount"})
        while isinstance(y, int):  # table() returns the next line index when the page is full
            c.setFont("Helvetica", 8)
            c.drawRightString(W - 36, 36, f"Page {page} - continued")
            c.showPage()
            page += 1
            watermark(c)
            c.setFont("Helvetica-Bold", 11)
            c.drawString(36, H - 50, f"{inv['vendor_name']}  -  Invoice {inv['invoice_number']} (continued)")
            y = table(c, lines, cols, H - 80, spec, "iso", {"Qty", "Rate", "Amount"}, start_idx=y)
    else:
        fn = layout_distributor if spec["layout"] == "distributor" else layout_retailer
        y = fn(c, inv, lines, spec)
    totals(c, inv, y - 6)
    c.showPage()
    c.save()
    return buf.getvalue(), inv


def scan_effect(pdf_bytes: bytes, rng: random.Random) -> bytes:
    img = Document.from_bytes("x.pdf", pdf_bytes).pages(dpi=150)[0]
    img = img.rotate(rng.uniform(-1.2, 1.2), expand=True, fillcolor="white", resample=Image.BICUBIC)
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    px = img.load()
    for _ in range(img.size[0] * img.size[1] // 60):
        x, y = rng.randrange(img.size[0]), rng.randrange(img.size[1])
        g = rng.randint(120, 220)
        px[x, y] = (g, g, g)
    gray = img.convert("L").convert("RGB")
    buf = io.BytesIO()
    gray.save(buf, format="JPEG", quality=55)
    return buf.getvalue()


SPECS = [
    dict(file="01_distributor_clean.pdf", layout="distributor", vendor="Metro Beverage Distributors LLC",
         vendor_addr="450 Commerce Way, Newark, NJ 07105", invoice_number="MBD-270341", date=date(2027, 3, 31),
         start=date(2027, 3, 1), n_lines=7),
    dict(file="02_retailer_billback.pdf", layout="retailer", vendor="Northstar Pharmacy Corp.",
         vendor_addr="1200 Northstar Pkwy, Columbus, OH 43215", invoice_number="NSP-BB-55821", date=date(2027, 2, 26),
         start=date(2027, 1, 4), n_lines=6),
    dict(file="03_multipage_packet.pdf", layout="multipage", vendor="Lone Star Beverage Co.",
         vendor_addr="88 Industrial Blvd, San Antonio, TX 78219", invoice_number="LSB-2027-0412", date=date(2027, 4, 12),
         start=date(2027, 2, 1), n_lines=60),
    dict(file="04_distributor_wrapped_tax.pdf", layout="distributor", vendor="Great Lakes Beverage Supply Inc.",
         vendor_addr="9 Harbor Rd, Cleveland, OH 44114", invoice_number="GLB-11873-1", date=date(2027, 1, 15),
         start=date(2026, 11, 2), n_lines=6, wrap=True, tax_rate=0.0575),
]
SCANS = [("05_distributor_scanned.jpg", 0), ("06_retailer_scanned.jpg", 1)]


def main():
    OUT.mkdir(exist_ok=True)
    rng = random.Random(2027)
    pdfs = []
    for spec in SPECS:
        pdf, inv = build(spec, rng)
        (OUT / spec["file"]).write_bytes(pdf)
        (OUT / (Path(spec["file"]).stem + ".truth.json")).write_text(json.dumps(inv, indent=2))
        pdfs.append((pdf, inv))
        print(f"{spec['file']}: {len(inv['lines'])} lines, total {inv['total']:,.2f}")
    for name, i in SCANS:
        (OUT / name).write_bytes(scan_effect(pdfs[i][0], rng))
        (OUT / (Path(name).stem + ".truth.json")).write_text(json.dumps(pdfs[i][1], indent=2))
        print(f"{name}: scanned copy of {SPECS[i]['file']}")


if __name__ == "__main__":
    main()
