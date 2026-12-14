"""Open-weight vision-language models: Ollama (local) and any OpenAI-compatible endpoint."""
from __future__ import annotations

import httpx

from ..document import Document, image_to_b64
from ..schema import EXTRACTION_PROMPT, INVOICE_JSON_SCHEMA, schema_hint
from .base import ConfigField, Engine, ExtractionResult, parse_invoice_json


class OllamaEngine(Engine):
    type = "ollama"
    label = "Open-source VLM via Ollama (local, free)"
    description = ("Runs an open-weight vision model on your machine with Ollama. "
                   "Install Ollama, then `ollama pull qwen2.5vl:7b` (or :3b on CPU-only machines).")
    config_fields = [
        ConfigField("model", "Ollama model", "qwen2.5vl:3b",
                    options=["qwen2.5vl:3b", "qwen2.5vl:7b", "qwen3-vl:8b", "llama3.2-vision:11b",
                             "granite3.2-vision:2b", "minicpm-v:8b", "gemma3:12b"]),
        ConfigField("base_url", "Ollama URL", "http://localhost:11434"),
        ConfigField("api_key", "API key (only for a hosted/proxied Ollama)", "", secret=True),
        ConfigField("max_pages", "Max pages sent", 4, kind="int"),
        ConfigField("max_side", "Max image side (px)", 1600, kind="int",
                    help="Smaller = faster on CPU, but small print may become unreadable."),
        ConfigField("timeout_s", "Timeout (s)", 900, kind="int"),
    ]

    def extract(self, doc: Document, res: ExtractionResult) -> None:
        c = self.config
        imgs = [image_to_b64(p, max_side=int(c["max_side"])) for p in doc.pages(max_pages=int(c["max_pages"]))]
        body = {
            "model": c["model"],
            "stream": False,
            "format": INVOICE_JSON_SCHEMA,  # Ollama structured outputs
            "options": {"temperature": 0, "num_ctx": 16384},
            "messages": [
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": "Extract this invoice.\n" + schema_hint(), "images": imgs},
            ],
        }
        headers = {"Authorization": f"Bearer {c['api_key']}"} if c.get("api_key") else {}
        url = c["base_url"].rstrip("/") + "/api/chat"
        try:
            r = httpx.post(url, json=body, headers=headers, timeout=float(c["timeout_s"]))
        except httpx.ConnectError as e:
            raise RuntimeError(f"Cannot reach Ollama at {c['base_url']}; is it running?") from e
        if r.status_code == 404:
            raise RuntimeError(f"Ollama has no model {c['model']!r}; run `ollama pull {c['model']}`")
        r.raise_for_status()
        data = r.json()
        res.raw_text = data.get("message", {}).get("content", "")
        res.input_tokens = data.get("prompt_eval_count")
        res.output_tokens = data.get("eval_count")
        res.cost_usd = 0.0
        res.invoice = parse_invoice_json(res.raw_text)


class OpenAICompatibleEngine(Engine):
    type = "openai_compatible"
    label = "Any OpenAI-compatible vision endpoint"
    description = ("Hugging Face Inference Providers, OpenRouter, Groq, Together, vLLM, LM Studio... "
                   "Paste the base URL, model id and key.")
    config_fields = [
        ConfigField("preset", "Preset", "Hugging Face",
                    options=["Hugging Face", "OpenRouter", "Groq", "Together", "vLLM / LM Studio (local)", "Custom"],
                    help="Fills a default base URL; you can still edit it."),
        ConfigField("base_url", "Base URL", "https://router.huggingface.co/v1"),
        ConfigField("model", "Model id", "Qwen/Qwen2.5-VL-72B-Instruct"),
        ConfigField("api_key", "API key / token", "", secret=True),
        ConfigField("json_mode", "Request JSON mode", True, kind="bool",
                    help="Sends response_format=json_object; turn off if the provider rejects it."),
        ConfigField("max_pages", "Max pages sent", 4, kind="int"),
        ConfigField("max_side", "Max image side (px)", 2000, kind="int"),
        ConfigField("price_in", "Price $/1M input tokens", 0.0, kind="float"),
        ConfigField("price_out", "Price $/1M output tokens", 0.0, kind="float"),
        ConfigField("timeout_s", "Timeout (s)", 300, kind="int"),
    ]

    PRESET_URLS = {
        "Hugging Face": "https://router.huggingface.co/v1",
        "OpenRouter": "https://openrouter.ai/api/v1",
        "Groq": "https://api.groq.com/openai/v1",
        "Together": "https://api.together.xyz/v1",
        "vLLM / LM Studio (local)": "http://localhost:8000/v1",
    }

    def extract(self, doc: Document, res: ExtractionResult) -> None:
        c = self.config
        content = [{"type": "text", "text": "Extract this invoice.\n" + schema_hint()}]
        for p in doc.pages(max_pages=int(c["max_pages"])):
            content.append({"type": "image_url",
                            "image_url": {"url": "data:image/png;base64," + image_to_b64(p, max_side=int(c["max_side"]))}})
        body = {
            "model": c["model"],
            "temperature": 0,
            "max_tokens": 8000,
            "messages": [{"role": "system", "content": EXTRACTION_PROMPT}, {"role": "user", "content": content}],
        }
        if c.get("json_mode"):
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {c['api_key']}"} if c.get("api_key") else {}
        r = httpx.post(c["base_url"].rstrip("/") + "/chat/completions", json=body, headers=headers,
                       timeout=float(c["timeout_s"]))
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        data = r.json()
        res.raw_text = data["choices"][0]["message"].get("content") or ""
        usage = data.get("usage") or {}
        res.input_tokens, res.output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        if res.input_tokens is not None:
            res.cost_usd = (res.input_tokens * float(c["price_in"]) + (res.output_tokens or 0) * float(c["price_out"])) / 1e6
        res.invoice = parse_invoice_json(res.raw_text)
