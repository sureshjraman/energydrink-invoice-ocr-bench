"""Claude (Anthropic) - reads the PDF natively and returns schema-validated JSON."""
from __future__ import annotations

import anthropic

from ..document import Document, image_to_b64
from ..schema import EXTRACTION_PROMPT, Invoice
from .base import ConfigField, Engine, ExtractionResult

# $ per 1M tokens (input, output). Used for the cost column only.
PRICES = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
}
# Models that accept the server-side refusal fallback (Claude API only, not Vertex).
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeEngine(Engine):
    type = "claude"
    label = "Claude (Anthropic)"
    description = "Claude reads the PDF or image directly (no separate OCR step) and returns schema-validated JSON."
    config_fields = [
        ConfigField("model", "Model", "claude-opus-5-5",
                    options=["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"],
                    help="Any Claude model id; type a different one in engines.yaml if needed."),
        ConfigField("api_key", "Anthropic API key", "", secret=True,
                    help="Leave empty to use ANTHROPIC_API_KEY or an `ant auth login` profile."),
        ConfigField("provider", "Provider", "anthropic", options=["anthropic", "vertex"],
                    help="vertex = Claude on Google Cloud Vertex AI (uses gcloud application-default credentials)."),
        ConfigField("vertex_project", "Vertex project id", ""),
        ConfigField("vertex_region", "Vertex region", "global"),
        ConfigField("effort", "Effort", "high", options=["low", "medium", "high", "xhigh", "max"],
                    help="Higher effort = more thorough reading, more tokens and latency."),
    ]

    def _client(self):
        c = self.config
        if c.get("provider") == "vertex":
            if not c.get("vertex_project"):
                raise ValueError("Vertex provider needs vertex_project")
            return anthropic.AnthropicVertex(project_id=c["vertex_project"], region=c.get("vertex_region") or "global")
        return anthropic.Anthropic(api_key=c["api_key"]) if c.get("api_key") else anthropic.Anthropic()

    def extract(self, doc: Document, res: ExtractionResult) -> None:
        c = self.config
        if doc.is_pdf:
            source = {"type": "document",
                      "source": {"type": "base64", "media_type": "application/pdf", "data": doc.b64()}}
            content = [source]
        else:
            content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                     "data": image_to_b64(p, max_side=2400)}}
                       for p in doc.pages()]
        content.append({"type": "text", "text": "Extract this invoice."})

        kwargs = dict(
            model=c["model"],
            max_tokens=16000,
            system=EXTRACTION_PROMPT,
            messages=[{"role": "user", "content": content}],
            output_format=Invoice,
            output_config={"effort": c.get("effort") or "high"},
        )
        client = self._client()
        if c.get("provider") != "vertex" and c["model"] in FALLBACK_MODELS:
            # Refusal fallback: if a safety classifier declines, the API reruns on a fallback model.
            kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            resp = client.beta.messages.parse(**kwargs)
        except anthropic.AuthenticationError as e:
            raise RuntimeError("Anthropic authentication failed: set an API key in the engine settings, "
                               "ANTHROPIC_API_KEY, or run `ant auth login`") from e
        except TypeError as e:
            if "authentication" in str(e):
                raise RuntimeError("No Claude credentials: paste an API key in the engine settings, set "
                                   "ANTHROPIC_API_KEY in .env, or run `ant auth login`") from e
            raise
        except anthropic.RateLimitError as e:
            raise RuntimeError("Anthropic rate limit hit; retry shortly") from e

        if resp.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request ({getattr(resp.stop_details, 'category', None)})")
        if resp.stop_reason == "max_tokens":
            res.notes.append("hit max_tokens: output may be cut short")
        if resp.model != c["model"]:
            res.notes.append(f"served by fallback model {resp.model}")

        res.invoice = resp.parsed_output
        res.raw_text = next((b.text for b in resp.content if b.type == "text"), "")
        u = resp.usage
        res.input_tokens, res.output_tokens = u.input_tokens, u.output_tokens
        pin, pout = PRICES.get(c["model"], (None, None))
        if pin is not None:
            res.cost_usd = (u.input_tokens * pin + u.output_tokens * pout) / 1e6
