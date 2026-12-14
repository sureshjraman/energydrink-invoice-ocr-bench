"""Run several engines on one document in parallel."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .document import Document
from .engines import Engine, ExtractionResult


def run_engines(engines: list[Engine], doc: Document, max_workers: int = 6) -> list[ExtractionResult]:
    doc.pages()  # render once up front so threads share the cached pages
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(lambda e: e.run(doc), engines))
