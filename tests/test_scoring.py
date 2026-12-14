from invoice_bench.engines.base import parse_invoice_json
from invoice_bench.engines.ocr_rules import Tok, find_dates, split_header_token, to_money
from invoice_bench.schema import Invoice, InvoiceLine
from invoice_bench.scoring import field_equal, lines_sum_to_total, score


def inv(lines, **kw):
    base = dict(vendor_name="Metro Beverage Distributors LLC", invoice_number="MBD-1", invoice_date="2027-03-31",
                bill_to="ENERGYDRINK USA", currency="USD", subtotal=None, tax=None, total=sum(l.amount for l in lines))
    base.update(kw)
    return Invoice(lines=lines, **base)


def line(amount, retailer="Harbor Foods", **kw):
    d = dict(retailer=retailer, description="", program_type="SCAN", period_from="2027-03-01",
             period_to="2027-03-28", units=100.0, rate=0.5, amount=amount)
    d.update(kw)
    return InvoiceLine(**d)


def test_perfect_prediction_scores_100():
    t = inv([line(50.0), line(75.0, "Sunbelt Markets")])
    s = score(t, t)
    assert s.field_accuracy == 1 and s.line_amount_accuracy == 1 and s.line_recall == 1


def test_missing_and_extra_lines_are_penalised():
    t = inv([line(50.0), line(75.0, "Sunbelt Markets")])
    p = inv([line(50.0), line(999.0, "Ghost Store")])
    s = score(p, t)
    assert s.line_amount_accuracy == 0.5
    assert s.line_recall == 0.5 and s.line_precision == 0.5
    assert s.field_accuracy < 0.8


def test_line_order_does_not_matter():
    a, b = line(50.0), line(75.0, "Sunbelt Markets")
    assert score(inv([b, a]), inv([a, b])).field_accuracy == 1


def test_field_rules():
    assert field_equal("invoice_number", "mbd 270341", "MBD-270341")
    assert field_equal("vendor_name", "Metro Beverage Distributors", "Metro Beverage Distributors LLC")
    assert field_equal("retailer", "NorthstarPharmacy", "Northstar Pharmacy")
    assert not field_equal("retailer", "Harbor Foods", "Sunbelt Markets")
    assert field_equal("amount", 1365.75, 1365.749)
    assert not field_equal("amount", 1365.75, 1365.57)
    assert field_equal("units", None, None) and not field_equal("units", 5, None)


def test_lines_sum_to_total():
    assert lines_sum_to_total(inv([line(50.0), line(25.0)]))
    assert not lines_sum_to_total(inv([line(50.0)], total=80.0))
    assert lines_sum_to_total(inv([line(100.0)], tax=5.75, total=105.75))


def test_parse_model_json_tolerates_fences_and_strings():
    text = '```json\n{"vendor_name": "X", "invoice_number": 12, "total": "$1,234.50", "lines": [{"retailer": "A", "amount": "1,234.50", "program_type": "scan"}]}\n```'
    i = parse_invoice_json(text)
    assert i.total == 1234.5 and i.lines[0].amount == 1234.5 and i.invoice_number == "12"
    assert i.lines[0].program_type == "SCAN"


def test_ocr_helpers():
    assert find_dates("03/01/27 - 03/28/27") == ["2027-03-01", "2027-03-28"]
    assert find_dates("Feb 26,2027") == ["2027-02-26"]
    assert to_money("$1,967.50") == 1967.5
    parts = split_header_token(Tok("Rate/UnitExt.Amount", 0, 0, 190, 10))
    assert [p.text for p in parts] == ["Rate/Unit", "Ext.Amount"]
