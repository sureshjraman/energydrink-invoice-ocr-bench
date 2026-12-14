# Baseline results (13 Dec 2026)

Run on the 6 synthetic samples in `samples/` with `python benchmark.py --only A,B`,
on a laptop with an RTX 3060 (6 GB). Claude was not run: no API key on that machine.

Documents: 6  (01_distributor_clean.pdf, 02_retailer_billback.pdf, 03_multipage_packet.pdf, 04_distributor_wrapped_tax.pdf, 05_distributor_scanned.jpg, 06_retailer_scanned.jpg)

| Rank | Engine | Field accuracy | Line amounts (AC1) | Header | Line recall | Totals reconcile | Avg latency | Cost | Errors |
|---|---|---|---|---|---|---|---|---|---|
| 1 | A · RapidOCR + rules | 99.0% | 98.9% | 86.7% | 100.0% | 83% | 12.1s | $0.0000 | 0 |
| 2 | B · Qwen2.5-VL 3B (Ollama) | 54.6% | 67.4% | 96.7% | 72.8% | 33% | 67.0s | $0.0000 | 0 |

Per-field accuracy

| Engine | vendor_name | invoice_number | invoice_date | bill_to | total | retailer | program_type | period_from | period_to | units | rate | amount |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A · RapidOCR + rules | 100% | 67% | 100% | 67% | 100% | 99% | 99% | 100% | 100% | 100% | 100% | 99% |
| B · Qwen2.5-VL 3B (Ollama) | 100% | 100% | 83% | 100% | 100% | 71% | 62% | 62% | 60% | 22% | 25% | 67% |

## Read with care

- **The rules engine was built against these 3 layouts.** Its column-header rules were fixed while looking at these samples, so 99% here is a ceiling. On a vendor layout it has never seen, it can find no lines at all; before the header fixes it scored 0 lines on the retailer layout and the scans.
- **Qwen2.5-VL 3B is the smallest open vision model that fits a 6 GB GPU.** Its typical errors: shifting numbers to the row above, putting units and rates on flat-fee lines (SLOT/POP), and stopping early on the 60-line packet (36 of 60 lines). The 7B model, or the 72B on Hugging Face, should do much better.
- **Real packets are harder:** 40 to 60 pages, emails, photos, layouts that vary by vendor. Measure on 10 to 15 real packets with corrected ground truth (UI → Ground truth) before choosing an engine.
