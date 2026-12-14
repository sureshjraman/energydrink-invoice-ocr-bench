"""Invoice OCR bench - upload an invoice, run several extraction engines side by side, score them.

    streamlit run app.py
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

from invoice_bench.config import ROOT, load_engine_specs
from invoice_bench.document import Document
from invoice_bench.engines import ENGINE_TYPES, build_engine
from invoice_bench.engines.vlm import OpenAICompatibleEngine
from invoice_bench.runner import run_engines
from invoice_bench.schema import HEADER_FIELDS, LINE_FIELDS, Invoice
from invoice_bench.scoring import agreement, align_lines, field_equal, lines_sum_to_total, score

st.set_page_config(page_title="Invoice OCR bench · ENERGYDRINK", layout="wide")
SAMPLES = ROOT / "samples"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GOOD, BAD = "background-color: #e3f4e8", "background-color: #fbe4e4"


# ---------------- engine slots (sidebar) ----------------

def init_slots():
    if "slots" not in st.session_state:
        st.session_state.slots = [
            {"uid": uuid.uuid4().hex[:8], "enabled": s.get("enabled", True),
             **{k: v for k, v in s.items() if v not in (None, "")}}  # empty ${VAR} -> engine default
            for s in load_engine_specs()
        ]


def slot_editor(i: int, slot: dict):
    uid = slot["uid"]
    title = f"{slot.get('name') or LETTERS[i]}"
    with st.sidebar.expander(("✅ " if slot["enabled"] else "⬜ ") + title, expanded=False):
        slot["enabled"] = st.checkbox("Run this engine", slot["enabled"], key=f"{uid}_en")
        slot["name"] = st.text_input("Column name", slot.get("name") or f"{LETTERS[i]} · engine", key=f"{uid}_name")
        types = list(ENGINE_TYPES)
        t = st.selectbox("Engine type", types, index=types.index(slot.get("type", "ocr_rules")),
                         format_func=lambda x: ENGINE_TYPES[x].label, key=f"{uid}_type")
        if t != slot.get("type"):
            slot.clear()
            slot.update({"uid": uid, "enabled": True, "name": f"{LETTERS[i]} · {ENGINE_TYPES[t].label}", "type": t})
        cls = ENGINE_TYPES[t]
        st.caption(cls.description)
        for f in cls.config_fields:
            k, cur = f"{uid}_{f.key}", slot.get(f.key, f.default)
            if f.options:
                opts = list(f.options)
                if cur not in opts and cur not in (None, ""):
                    opts = [cur] + opts
                v = st.selectbox(f.label, opts + ["(type another)"] if f.key == "model" else opts,
                                 index=opts.index(cur) if cur in opts else 0, key=k, help=f.help)
                if v == "(type another)":
                    v = st.text_input("Model id", "", key=k + "_custom")
            elif f.kind == "bool":
                v = st.checkbox(f.label, bool(cur), key=k, help=f.help)
            elif f.kind == "int":
                v = st.number_input(f.label, value=int(cur or 0), step=1, key=k, help=f.help)
            elif f.kind == "float":
                v = st.number_input(f.label, value=float(cur or 0), key=k, help=f.help, format="%.4f")
            else:
                v = st.text_input(f.label, str(cur or ""), type="password" if f.secret else "default", key=k,
                                  help=f.help or ("Kept in this browser session only; never written to disk." if f.secret else ""))
            slot[f.key] = v
        if t == "openai_compatible":
            url = OpenAICompatibleEngine.PRESET_URLS.get(slot.get("preset"))
            if url and slot.get("base_url") in [*OpenAICompatibleEngine.PRESET_URLS.values(), ""]:
                slot["base_url"] = url
        if st.button("Remove", key=f"{uid}_rm"):
            st.session_state.slots.remove(slot)
            st.rerun()


def sidebar():
    st.sidebar.header("Engines")
    st.sidebar.caption("Each engine is one column in the comparison. Defaults come from `engines.yaml`; "
                       "keys can come from `.env` or be pasted here.")
    for i, slot in enumerate(list(st.session_state.slots)):
        slot_editor(i, slot)
    c1, c2 = st.sidebar.columns(2)
    if c1.button("➕ Add engine", width="stretch"):
        n = len(st.session_state.slots)
        st.session_state.slots.append({"uid": uuid.uuid4().hex[:8], "enabled": True, "type": "claude",
                                       "name": f"{LETTERS[n % 26]} · Claude"})
        st.rerun()
    export = [{k: ("" if _is_secret(s, k) else v) for k, v in s.items() if k != "uid"} for s in st.session_state.slots]
    c2.download_button("⬇ Config", yaml.safe_dump({"engines": export}, sort_keys=False), "engines.yaml",
                       width="stretch", help="Download the current slots as engines.yaml (keys removed).")


def _is_secret(slot: dict, key: str) -> bool:
    cls = ENGINE_TYPES.get(slot.get("type"))
    return bool(cls and any(f.key == key and f.secret for f in cls.config_fields))


# ---------------- input ----------------

def pick_document() -> tuple[Document | None, Invoice | None]:
    tab_up, tab_sample = st.tabs(["Upload an invoice", "Use a sample invoice"])
    with tab_up:
        c1, c2 = st.columns([3, 2])
        up = c1.file_uploader("Invoice (PDF or image)", type=["pdf", "png", "jpg", "jpeg", "webp", "tif", "tiff"])
        gt = c2.file_uploader("Ground truth JSON (optional, enables accuracy)", type=["json"],
                              help="Same shape as samples/*.truth.json. No file? Build one below from any engine's output.")
    with tab_sample:
        names = sorted(p.name for p in SAMPLES.iterdir() if not p.name.endswith(".json")) if SAMPLES.exists() else []
        sample = st.selectbox("Synthetic sample (fictional vendors, ground truth included)", ["—"] + names)
    doc, truth = None, None
    if up is not None:
        doc = Document.from_bytes(up.name, up.getvalue())
        if gt is not None:
            truth = Invoice.model_validate_json(gt.getvalue())
    elif sample != "—":
        p = SAMPLES / sample
        doc = Document.from_path(p)
        tp = p.with_name(p.stem + ".truth.json")
        truth = Invoice.model_validate_json(tp.read_text()) if tp.exists() else None
    if doc and st.session_state.get("truth_override", {}).get(doc.name):
        truth = st.session_state.truth_override[doc.name]
    return doc, truth


# ---------------- results ----------------

def scorecard(results, truth: Invoice | None):
    invs = {r.engine_name: r.invoice for r in results}
    agree = agreement(invs)
    rows = []
    for r in results:
        row = {"Engine": r.engine_name, "Model": r.model, "Status": "error" if r.error else "ok"}
        if truth is not None and not r.error:
            sc = score(r.invoice, truth)
            row.update({"Field accuracy": sc.field_accuracy, "Line amounts (AC1)": sc.line_amount_accuracy,
                        "Header": sc.header_accuracy, "Line recall": sc.line_recall, "Line precision": sc.line_precision})
        row.update({"Lines found": len(r.invoice.lines) if r.invoice else 0,
                    "Lines = total": {True: "yes", False: "no", None: "–"}[lines_sum_to_total(r.invoice)],
                    "Agreement w/ others": agree.get(r.engine_name),
                    "Latency (s)": round(r.latency_s, 1),
                    "Cost (USD)": r.cost_usd})
        rows.append(row)
    df = pd.DataFrame(rows)
    pct = [c for c in ["Field accuracy", "Line amounts (AC1)", "Header", "Line recall", "Line precision", "Agreement w/ others"] if c in df]
    sty = df.style.format({c: "{:.1%}" for c in pct} | {"Cost (USD)": lambda v: "–" if v is None or pd.isna(v) else f"${v:.4f}"},
                          na_rep="–")
    if truth is not None and len(df) > 1:
        sty = sty.highlight_max(subset=["Field accuracy", "Line amounts (AC1)"], color="#c8ecd4")
    st.dataframe(sty, width="stretch", hide_index=True)

    if truth is not None:
        ok = df[df.Status == "ok"]
        if not ok.empty:
            best = ok.sort_values(["Field accuracy", "Line amounts (AC1)", "Latency (s)"], ascending=[False, False, True]).iloc[0]
            st.success(f"**Best on this invoice: {best.Engine}**: {best['Field accuracy']:.1%} of fields correct, "
                       f"{best['Line amounts (AC1)']:.1%} of line amounts correct (spec AC1 target ≥ 95%).")
    else:
        st.info("No ground truth for this invoice, so accuracy can't be measured. Shown instead: whether the lines add "
                "up to the total, and how often each engine agrees with the others. To get accuracy, upload a truth "
                "JSON or build one in **Ground truth** below.")


def header_table(results, truth: Invoice | None):
    fields = HEADER_FIELDS + ["subtotal", "tax", "currency"]
    data = {}
    if truth is not None:
        data["✔ Truth"] = [getattr(truth, f) for f in fields]
    for r in results:
        data[r.engine_name] = [getattr(r.invoice, f) if r.invoice else None for f in fields]
    df = pd.DataFrame(data, index=fields).astype(object)
    shown = df.map(lambda v: "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v))

    def color(col):
        if col.name == "✔ Truth" or truth is None:
            return [""] * len(col)
        return [GOOD if field_equal(f, v, getattr(truth, f)) else BAD for f, v in zip(fields, col)]

    def color_shown(col):
        return color(df[col.name])

    st.dataframe(shown.style.apply(color_shown, axis=0), width="stretch")


def lines_tabs(results, truth: Invoice | None):
    names = (["✔ Truth"] if truth is not None else []) + [r.engine_name for r in results]
    tabs = st.tabs(names)
    i0 = 0
    if truth is not None:
        tabs[0].dataframe(pd.DataFrame([l.model_dump() for l in truth.lines]), width="stretch")
        i0 = 1
    for tab, r in zip(tabs[i0:], results):
        with tab:
            if r.error:
                st.error(r.error)
                continue
            df = pd.DataFrame([l.model_dump() for l in r.invoice.lines])
            if df.empty:
                st.warning("No lines extracted.")
                continue
            df = df[["retailer", "description", "program_type", "period_from", "period_to", "units", "rate", "amount"]]
            if truth is not None:
                pairs = {i: j for i, j in align_lines(r.invoice.lines, truth.lines) if i is not None}

                def color(row):
                    j = pairs.get(row.name)
                    if j is None:
                        return [BAD] * len(row)  # extra line not on the invoice
                    t = truth.lines[j]
                    return [("" if c == "description" else GOOD if field_equal(c, row[c], getattr(t, c)) else BAD)
                            for c in row.index]

                st.dataframe(df.style.apply(color, axis=1), width="stretch")
                missing = len(truth.lines) - len(pairs)
                if missing > 0:
                    st.warning(f"{missing} line(s) on the invoice were not extracted.")
            else:
                st.dataframe(df, width="stretch")
            st.caption(f"Sum of lines: {df.amount.sum():,.2f} · invoice total read: {r.invoice.total:,.2f}")


def truth_builder(doc: Document, results, truth: Invoice | None):
    st.caption("Start from the truth (if any) or from an engine's output, correct the cells, then score every engine "
               "against it. Download the JSON and drop it next to the invoice as `<name>.truth.json` to reuse it in "
               "`python benchmark.py`.")
    sources = (["Current ground truth"] if truth else []) + [r.engine_name for r in results if r.invoice]
    if not sources:
        return
    src = st.selectbox("Start from", sources, key="gt_src")
    base = truth if src == "Current ground truth" else next(r.invoice for r in results if r.engine_name == src)
    hdr = {k: v for k, v in base.model_dump().items() if k != "lines"}
    c1, c2 = st.columns([1, 2])
    hdr_df = c1.data_editor(pd.DataFrame({"value": [None if v is None else str(v) for v in hdr.values()]},
                                         index=list(hdr)), key=f"gt_hdr_{src}", width="stretch")
    lines_df = c2.data_editor(pd.DataFrame([l.model_dump() for l in base.lines]), num_rows="dynamic",
                              key=f"gt_lines_{src}", width="stretch")
    try:
        h = {k: (None if v in (None, "", "None", "nan") else v) for k, v in hdr_df["value"].items()}
        for k in ("subtotal", "tax", "total"):
            h[k] = float(h[k]) if h[k] is not None else (0.0 if k == "total" else None)
        lines = [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in lines_df.to_dict("records")]
        edited = Invoice.model_validate({**h, "lines": [l for l in lines if l.get("amount") is not None]})
    except Exception as e:  # noqa: BLE001
        st.error(f"Not a valid invoice yet: {e}")
        return
    b1, b2 = st.columns(2)
    if b1.button("Use as ground truth and re-score", type="primary"):
        st.session_state.setdefault("truth_override", {})[doc.name] = edited
        st.rerun()
    b2.download_button("⬇ Download truth JSON", edited.model_dump_json(indent=2),
                       f"{Path(doc.name).stem}.truth.json", "application/json")


# ---------------- page ----------------

def main():
    init_slots()
    sidebar()
    st.title("Invoice OCR bench")
    st.caption("Upload an ENERGYDRINK trade invoice, run several OCR / extraction engines side by side, and see which reads it "
               "most accurately. Fields follow the Trade Spend Workbench spec RD-01: vendor, invoice no., date, total, "
               "and every line's retailer, program type, period, units, rate and amount.")

    doc, truth = pick_document()
    if doc is None:
        st.stop()

    with st.expander(f"Preview · {doc.name} · {doc.page_count()} page(s)", expanded=False):
        pages = doc.pages(dpi=80, max_pages=6)
        cols = st.columns(min(3, len(pages)))
        for i, p in enumerate(pages):
            cols[i % len(cols)].image(p, caption=f"page {i + 1}", width="stretch")

    enabled = [s for s in st.session_state.slots if s.get("enabled")]
    st.write(f"**{len(enabled)} engine(s) selected:** " + ", ".join(s["name"] for s in enabled))
    if st.button("▶ Run extraction", type="primary", disabled=not enabled):
        specs = [{k: v for k, v in s.items() if k != "uid"} for s in enabled]
        with st.spinner(f"Running {len(specs)} engine(s) in parallel… (local models can take a few minutes)"):
            try:
                engines = [build_engine(s) for s in specs]
            except Exception as e:  # noqa: BLE001
                st.error(f"Engine setup failed: {e}")
                st.stop()
            st.session_state.results = {"doc": doc.name, "items": run_engines(engines, doc)}

    res = st.session_state.get("results")
    if not res or res["doc"] != doc.name:
        st.stop()
    results = res["items"]
    for r in results:
        if r.error:
            st.error(f"**{r.engine_name}** failed: {r.error}")

    st.subheader("Scorecard")
    scorecard(results, truth)
    st.subheader("Header fields")
    header_table(results, truth)
    st.subheader("Line items")
    st.caption("Green = matches ground truth, red = wrong, missing or an extra line.")
    lines_tabs(results, truth)
    with st.expander("Ground truth: build, edit, download", expanded=truth is None):
        truth_builder(doc, results, truth)
    with st.expander("Raw output (OCR text / model reply)"):
        for r in results:
            st.markdown(f"**{r.engine_name}** · {r.model} · {r.latency_s:.1f}s"
                        + (f" · tokens in/out {r.input_tokens}/{r.output_tokens}" if r.input_tokens else ""))
            for n in r.notes:
                st.caption("note: " + n)
            st.code(r.raw_text[:20000] or "(empty)", language="json" if r.engine_type != "ocr_rules" else None)
    st.download_button("⬇ Download all results (JSON)",
                       json.dumps([{"engine": r.engine_name, "model": r.model, "error": r.error, "latency_s": r.latency_s,
                                    "cost_usd": r.cost_usd, "invoice": r.invoice.model_dump() if r.invoice else None}
                                   for r in results], indent=2),
                       f"{Path(doc.name).stem}.results.json", "application/json")


main()
