"""Benchmark every enabled engine in engines.yaml over a folder of invoices with ground truth.

Each invoice `X.pdf|png|jpg` needs `X.truth.json` next to it (same shape as invoice_bench.schema.Invoice).

    python benchmark.py                          # samples/ with engines.yaml
    python benchmark.py --data path/to/invoices --engines my_engines.yaml --only A,C
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

from invoice_bench.config import load_engine_specs
from invoice_bench.document import Document
from invoice_bench.engines import build_engine
from invoice_bench.runner import run_engines
from invoice_bench.schema import HEADER_FIELDS, LINE_FIELDS, Invoice
from invoice_bench.scoring import lines_sum_to_total, score

DOC_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="samples")
    ap.add_argument("--engines", default=None, help="engines yaml (default engines.yaml)")
    ap.add_argument("--only", default=None, help="comma-separated engine names or name prefixes (e.g. A,C)")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    specs = load_engine_specs(args.engines, include_disabled=args.only is not None)
    if args.only:
        wanted = [w.strip() for w in args.only.split(",")]
        specs = [s for s in specs if any(s.get("name", "").startswith(w) for w in wanted)]
    if not specs:
        print("No engines selected.")
        return 1
    engines = [build_engine(s) for s in specs]

    docs = sorted(p for p in Path(args.data).iterdir() if p.suffix.lower() in DOC_EXT)
    docs = [p for p in docs if p.with_name(p.stem + ".truth.json").exists()]
    if not docs:
        print(f"No invoices with .truth.json found in {args.data}")
        return 1

    out = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    rows = []
    agg: dict[str, dict] = {e.name: {"f": {k: [0, 0] for k in HEADER_FIELDS + LINE_FIELDS}, "lat": [], "cost": 0.0,
                                     "err": 0, "sum_ok": 0, "n": 0, "extra": 0, "pred_lines": 0, "matched": 0}
                            for e in engines}
    for p in docs:
        truth = Invoice.model_validate_json(p.with_name(p.stem + ".truth.json").read_text())
        doc = Document.from_path(p)
        print(f"\n== {p.name} ({len(truth.lines)} lines)")
        for r in run_engines(engines, doc):
            sc = score(r.invoice, truth)
            a = agg[r.engine_name]
            a["n"] += 1
            a["lat"].append(r.latency_s)
            a["cost"] += r.cost_usd or 0
            a["err"] += r.error is not None
            a["sum_ok"] += bool(lines_sum_to_total(r.invoice))
            a["pred_lines"] += sc.lines_pred
            a["matched"] += round(sc.line_recall * sc.lines_truth)
            a["extra"] += sc.lines_pred - round(sc.line_precision * sc.lines_pred)
            for k, (c, t) in sc.per_field.items():
                a["f"][k][0] += c
                a["f"][k][1] += t
            rows.append(dict(document=p.name, engine=r.engine_name, model=r.model, error=r.error or "",
                             field_accuracy=round(sc.field_accuracy, 4), line_amount_accuracy=round(sc.line_amount_accuracy, 4),
                             header_accuracy=round(sc.header_accuracy, 4), line_recall=round(sc.line_recall, 4),
                             line_precision=round(sc.line_precision, 4), lines_pred=sc.lines_pred, lines_truth=sc.lines_truth,
                             total_correct=sc.total_correct, lines_sum_to_total=lines_sum_to_total(r.invoice),
                             latency_s=round(r.latency_s, 2), cost_usd=None if r.cost_usd is None else round(r.cost_usd, 5)))
            status = f"ERROR {r.error[:90]}" if r.error else (
                f"fields {sc.field_accuracy:6.1%}  line amounts {sc.line_amount_accuracy:6.1%}  "
                f"lines {sc.lines_pred}/{sc.lines_truth}  {r.latency_s:5.1f}s")
            print(f"  {r.engine_name:34s} {status}")
            pred = r.invoice.model_dump() if r.invoice else None
            (out / "predictions" / f"{p.stem}__{_slug(r.engine_name)}.json").write_text(
                json.dumps({"engine": r.engine_name, "model": r.model, "error": r.error, "notes": r.notes,
                            "latency_s": r.latency_s, "cost_usd": r.cost_usd, "invoice": pred}, indent=2))

    with open(out / "per_document.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- leaderboard (micro-averaged over all fields of all documents) ----
    board = []
    for name, a in agg.items():
        fc = sum(c for c, _ in a["f"].values())
        ft = sum(t for _, t in a["f"].values()) + a["extra"] * len(LINE_FIELDS)
        amt_c, amt_t = a["f"]["amount"]
        board.append(dict(engine=name, docs=a["n"], errors=a["err"],
                          field_accuracy=fc / ft if ft else 0, line_amount_accuracy_AC1=amt_c / amt_t if amt_t else 0,
                          header_accuracy=sum(a["f"][k][0] for k in HEADER_FIELDS) / sum(a["f"][k][1] for k in HEADER_FIELDS),
                          line_recall=a["matched"] / max(1, a["f"]["amount"][1]),  # amount total = truth lines
                          totals_reconcile=a["sum_ok"] / a["n"],
                          avg_latency_s=sum(a["lat"]) / len(a["lat"]), total_cost_usd=a["cost"],
                          **{f"acc_{k}": (c / t if t else 0) for k, (c, t) in a["f"].items()}))
    board.sort(key=lambda b: -b["field_accuracy"])
    with open(out / "leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(board[0]))
        w.writeheader()
        w.writerows(board)
    md = leaderboard_md(board, docs)
    (out / "leaderboard.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Results in {out}")
    return 0


def leaderboard_md(board: list[dict], docs: list[Path]) -> str:
    lines = [f"Documents: {len(docs)}  ({', '.join(d.name for d in docs)})", "",
             "| Rank | Engine | Field accuracy | Line amounts (AC1) | Header | Line recall | Totals reconcile | Avg latency | Cost | Errors |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for i, b in enumerate(board, 1):
        lines.append(f"| {i} | {b['engine']} | {b['field_accuracy']:.1%} | {b['line_amount_accuracy_AC1']:.1%} | "
                     f"{b['header_accuracy']:.1%} | {b['line_recall']:.1%} | {b['totals_reconcile']:.0%} | "
                     f"{b['avg_latency_s']:.1f}s | ${b['total_cost_usd']:.4f} | {b['errors']} |")
    fields = HEADER_FIELDS + LINE_FIELDS
    lines += ["", "Per-field accuracy", "", "| Engine | " + " | ".join(fields) + " |", "|---" * (len(fields) + 1) + "|"]
    for b in board:
        lines.append(f"| {b['engine']} | " + " | ".join(f"{b['acc_' + k]:.0%}" for k in fields) + " |")
    return "\n".join(lines) + "\n"


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s).strip("_")[:40]


if __name__ == "__main__":
    sys.exit(main())
