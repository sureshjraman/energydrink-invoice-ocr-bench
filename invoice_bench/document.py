"""Load an uploaded invoice (PDF or image) and render its pages."""
from __future__ import annotations

import base64
import io
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp", "image/gif", "image/tiff", "image/bmp"}


@dataclass
class Document:
    name: str
    data: bytes
    mime: str
    _pages: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_path(cls, path: str | Path) -> "Document":
        p = Path(path)
        return cls.from_bytes(p.name, p.read_bytes())

    @classmethod
    def from_bytes(cls, name: str, data: bytes) -> "Document":
        mime = mimetypes.guess_type(name)[0] or ""
        if data[:5] == b"%PDF-":
            mime = "application/pdf"
        if mime not in IMAGE_TYPES and mime != "application/pdf":
            raise ValueError(f"Unsupported file type for {name!r}: use PDF, PNG, JPG, WEBP or TIFF")
        return cls(name=name, data=data, mime=mime)

    @property
    def is_pdf(self) -> bool:
        return self.mime == "application/pdf"

    def pages(self, dpi: int = 200, max_pages: int | None = None) -> list[Image.Image]:
        """Page images (RGB). PDFs are rasterised with pdfium; results are cached per dpi."""
        key = (dpi, max_pages)
        if key not in self._pages:
            if self.is_pdf:
                import pypdfium2 as pdfium

                pdf = pdfium.PdfDocument(self.data)
                n = len(pdf) if max_pages is None else min(len(pdf), max_pages)
                imgs = [pdf[i].render(scale=dpi / 72).to_pil().convert("RGB") for i in range(n)]
                pdf.close()
            else:
                img = Image.open(io.BytesIO(self.data))
                frames = []
                try:
                    i = 0
                    while max_pages is None or i < max_pages:
                        img.seek(i)
                        frames.append(img.convert("RGB"))
                        i += 1
                except EOFError:
                    pass
                imgs = frames or [img.convert("RGB")]
            self._pages[key] = imgs
        return self._pages[key]

    def page_count(self) -> int:
        return len(self.pages(dpi=50))

    def b64(self) -> str:
        return base64.b64encode(self.data).decode()


def image_to_b64(img: Image.Image, fmt: str = "PNG", max_side: int | None = None) -> str:
    if max_side and max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()
