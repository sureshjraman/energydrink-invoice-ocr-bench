# ENERGYDRINK invoice OCR bench

Upload a trade invoice, run several OCR / extraction engines on it **side by side** (columns A, B, C, …), and measure **how accurately each one reads it**.

The extracted fields follow the Trade Spend Workbench spec, requirement RD-01:

| Header | Every line |
|---|---|
| vendor, invoice no., invoice date, bill-to, total (plus subtotal, tax, currency) | retailer, description, program type (SCAN / PURCH / SLOT / SELL / FREE / POP), period from / to, units, rate, amount |

The headline metric is the spec's acceptance test **AC1: ≥ 95 % of line amounts correct**.

## Engines included

| Type | What it is | Cost / key |
|---|---|---|
| `ocr_rules` | Classic OCR (**RapidOCR** = PaddleOCR models on ONNX, or **Tesseract**) plus rule-based table parsing. No AI model. | Free, open source, CPU, offline |
| `ollama` | Open-weight **vision-language models** run locally with [Ollama]: Qwen2.5-VL, Qwen3-VL, Llama 3.2 Vision, Granite Vision, MiniCPM-V, Gemma 3 | Free, open source, local GPU/CPU |
| `openai_compatible` | Any hosted open model behind an OpenAI-style API: **Hugging Face** Inference Providers, OpenRouter, Groq, Together, or your own vLLM / LM Studio | Provider key |
| `claude` | **Claude** (Anthropic API or Google Vertex AI) reads the PDF natively and returns schema-validated JSON | Anthropic key or Vertex project |

Add your own engine by subclassing `Engine` in `invoice_bench/engines/` and listing it in `ENGINE_TYPES`.

## Setup

```bash
git clone https://github.com/sureshjraman/energydrink-invoice-ocr-bench.git
cd energydrink-invoice-ocr-bench
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # then fill in the keys you have (macOS/Linux: cp)
```

Keys: put them in `.env` (git-ignored) or paste them into the engine's settings in the UI sidebar (kept in the browser session only, never written to disk).

- **Claude**: `ant auth login` (browser sign-in, no key to copy), or set `ANTHROPIC_API_KEY`. For Vertex AI choose provider `vertex` and set the project id; it uses `gcloud auth application-default login`.
- **Ollama**: install from https://ollama.com, then `ollama pull qwen2.5vl:3b` (fits a 6 GB GPU) or `qwen2.5vl:7b` (more accurate, ~8 GB+).
- **Hugging Face**: create a token at https://huggingface.co/settings/tokens and set `HF_TOKEN`.

## Run the UI

```bash
.venv\Scripts\python -m streamlit run app.py     # or double-click run.bat
```

Use the venv's Python as above: a plain `streamlit` command may pick up a global install without this repo's packages (`No module named 'rapidfuzz'`).

1. In the sidebar, open each engine slot to switch it on or off, change its model, paste a key, or **➕ Add engine**. Several slots of the same type with different models (e.g. Claude Opus vs Haiku, or Qwen 3B vs 7B) are fine.
2. Upload an invoice (PDF / PNG / JPG / TIFF), or pick a synthetic sample.
3. **▶ Run extraction**: engines run in parallel.
4. Read the **scorecard**, then the header and line-item comparisons (green = correct, red = wrong, missing or extra).

**No ground truth for a real invoice?** Open **Ground truth: build, edit, download**, start from the best engine's output, correct the cells, click *Use as ground truth and re-score*, then download the JSON. Save it next to the invoice as `<invoice-name>.truth.json` to include it in batch benchmarks. Without ground truth the app still shows two signals: whether the lines add up to the total (spec RD-04) and how often each engine agrees with the others.

## Batch benchmark (CLI)

```bash
python benchmark.py                                  # all enabled engines in engines.yaml, over samples/
python benchmark.py --only A,C                       # pick engines by name prefix (works for disabled ones too)
python benchmark.py --data private_invoices/         # your own invoices + .truth.json files
```

Writes `results/<timestamp>/leaderboard.md`, `leaderboard.csv`, `per_document.csv` and every engine's prediction JSON.

## How accuracy is scored

- **Field accuracy**: correct fields ÷ all fields (header fields + 7 fields per line). A missing line counts all its fields wrong. Extra (invented) lines add to the denominator too.
- **Line amounts (AC1)**: share of the invoice's line amounts extracted exactly (± $0.01).
- **Line recall / precision**: lines found ÷ lines on the invoice; real lines ÷ lines returned.
- Comparison rules: money ± 0.01; dates as ISO dates; invoice number ignoring spaces, case and punctuation; names fuzzy (≥ 85 %, ignoring spaces and Inc/LLC); program type must be the exact code.
- Lines are paired with the ground truth on amount, retailer, period and program before comparing, so line order doesn't matter.

Code: `invoice_bench/scoring.py`. Tests: `pytest`.

## Sample invoices

`samples/` holds synthetic invoices billed to ENERGYDRINK by **fictional** vendors and retailers, each with ground truth, watermarked SAMPLE. Regenerate with `python scripts/make_samples.py`.

| File | What it tests |
|---|---|
| 01_distributor_clean.pdf | Clean distributor invoice with program codes |
| 02_retailer_billback.pdf | Different layout, stacked header labels, **no program codes** (must be inferred from wording) |
| 03_multipage_packet.pdf | 60 lines over 2 pages |
| 04_distributor_wrapped_tax.pdf | Retailer names wrapping onto 2 lines, sales tax |
| 05 / 06 *_scanned.jpg | Scanned copies of 01 and 02: skew, blur, noise, JPEG artefacts |

These are deliberately easier than real packets (40–60 pages with emails and images). **Run the bench on real ENERGYDRINK packets before drawing conclusions**: keep them in `private_invoices/` (git-ignored), never commit them.

## Layout

```
app.py                      Streamlit UI
benchmark.py                batch CLI
engines.yaml                engine slots A, B, C… (keys via ${ENV_VARS})
invoice_bench/schema.py     fields to extract + the extraction prompt (edit here to add a field)
invoice_bench/engines/      ocr_rules.py · vlm.py (Ollama, OpenAI-compatible) · claude.py
invoice_bench/scoring.py    accuracy rules, line alignment, agreement
scripts/make_samples.py     synthetic invoices + ground truth
```

[Ollama]: https://ollama.com
