import os
import asyncio
import logging
import re

import httpx

logger = logging.getLogger("ai_router")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT, MAX_RETRIES = 40, 2
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
RETIRED_GROQ_MODELS = {"llama-3.3-70b-versatile", "llama-3.1-8b-instant"}

def _env(key: str, default: str = "") -> str:
    return os.getenv(key, default).strip()

async def _post(url: str, headers: dict, payload: dict, provider: str) -> dict:
    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        last = None
        for attempt in range(MAX_RETRIES):
            try:
                response = await client.post(url, headers=headers, json=payload)
                if response.status_code == 429:
                    detail = response.text[:300]
                    lower = detail.lower()
                    if "requests per minute" in lower and attempt + 1 < MAX_RETRIES:
                        match = re.search(r"try again in (\d+(?:\.\d+)?)s", lower)
                        delay = max(2.0, float(match.group(1)) + 1.0 if match else 5.0)
                        logger.warning("%s RPM limit; retrying after %.1fs", provider, delay)
                        await asyncio.sleep(delay)
                        continue
                    raise RuntimeError(f"{provider} rate limit: {detail}")
                if response.status_code in (500, 502, 503, 504):
                    last = f"{response.status_code}: {response.text[:200]}"
                    if attempt + 1 < MAX_RETRIES:
                        await asyncio.sleep(1.0 * (2 ** attempt))
                        continue
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                raise RuntimeError(f"{provider} HTTP {exc.response.status_code}: {exc.response.text[:220]}") from exc
            except httpx.HTTPError as exc:
                last = str(exc)
                if attempt + 1 < MAX_RETRIES:
                    await asyncio.sleep(1.0 * (2 ** attempt))
        raise RuntimeError(f"{provider} AI HTTP failed: {last or 'unknown error'}")

def _has_image(messages) -> bool:
    return any(isinstance(m, dict) and isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") in ("image_url", "image") for p in m.get("content", [])
    ) for m in messages)

def _payload(messages, model, **kwargs) -> dict:
    max_tokens = kwargs.get("max_tokens", 1000)
    payload = {
        "model": model,
        "messages": messages,
        "temperature": kwargs.get("temperature", 0.1),
        "max_completion_tokens": max_tokens,
    }
    # Groq's GPT-OSS models separate reasoning from the final answer.
    # Translation needs only the final text, with minimal reasoning overhead.
    if str(model).startswith("openai/gpt-oss-"):
        payload["include_reasoning"] = False
        payload["reasoning_effort"] = "low"
    if kwargs.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    return payload

async def _groq(messages, model=None, **kwargs):
    key = _env("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY missing")
    if _has_image(messages):
        selected_model = model or GROQ_VISION_MODEL
    else:
        selected_model = model or _env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        if selected_model in RETIRED_GROQ_MODELS:
            logger.warning("Configured Groq model %s is retired; using %s", selected_model, DEFAULT_GROQ_MODEL)
            selected_model = DEFAULT_GROQ_MODEL
    data = await _post(GROQ_URL, {"Authorization": f"Bearer {key}"},
                       _payload(messages, selected_model, **kwargs), "Groq")
    data["_provider"], data["_model"] = "groq", selected_model
    return data

async def call_ai(messages, provider: str = "groq", **kwargs):
    """
    Groq-only provider router. Translation and vision requests use Groq;
    speech recognition fallback is handled separately by Deepgram.
    """
    selected = (provider or "groq").lower()
    if selected not in ("groq", "auto"):
        raise ValueError(f"Unsupported AI provider: {provider}")
    return await _groq(messages, **kwargs)

def extract_text(response):
    try:
        content = response["choices"][0]["message"].get("content", "")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and item.get("type") in ("text", "output_text"):
                    parts.append(str(item.get("text", "")))
            return "\n".join(part for part in parts if part).strip()
        return str(content or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
