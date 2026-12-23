import os, asyncio, logging
from typing import Literal
import httpx

logger = logging.getLogger("ai_router")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OR_URL   = "https://openrouter.ai/api/v1/chat/completions"
TIMEOUT, MAX_RETRIES = 40, 2
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
RETIRED_GROQ_MODELS = {"llama-3.3-70b-versatile", "llama-3.1-8b-instant"}

def _env(k: str, d: str = "") -> str:
    return os.getenv(k, d).strip()

async def _post(url: str, headers: dict, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=TIMEOUT) as c:
        last = None
        for attempt in range(MAX_RETRIES):
            try:
                r = await c.post(url, headers=headers, json=payload)
                if r.status_code in (429, 500, 502, 503, 504):
                    last = f"{r.status_code}: {r.text[:200]}"
                    await asyncio.sleep(1.0 * (2 ** attempt))
                    continue
                r.raise_for_status()
                return r.json()
            except httpx.HTTPError as e:
                last = str(e)
                await asyncio.sleep(1.0 * (2 ** attempt))
        raise RuntimeError(f"AI HTTP failed: {last}")

async def _groq(messages, model=None, **kw):
    key = _env("GROQ_API_KEY")
    if not key: raise RuntimeError("GROQ_API_KEY missing")
    configured_model = model or _env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if configured_model in RETIRED_GROQ_MODELS:
        logger.warning("Configured Groq model %s is retired; using %s", configured_model, DEFAULT_GROQ_MODEL)
        configured_model = DEFAULT_GROQ_MODEL
    payload = {
        "model": configured_model,
        "messages": messages,
        "temperature": kw.get("temperature", 0.1),
        "max_tokens": kw.get("max_tokens", 1000),
    }
    if kw.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    data = await _post(GROQ_URL, {"Authorization": f"Bearer {key}"}, payload)
    data["_provider"] = "groq"
    return data

async def _openrouter(messages, model=None, **kw):
    key = _env("OPENROUTER_API_KEY")
    if not key: raise RuntimeError("OPENROUTER_API_KEY missing")
    has_image = any(
        isinstance(m.get("content"), list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "image")
            for part in m.get("content", [])
        ) for m in messages if isinstance(m, dict)
    )
    selected_model = model or (
        _env("OPENROUTER_VISION_MODEL", "qwen/qwen2.5-vl-72b-instruct")
        if has_image else _env("OPENROUTER_MODEL", "qwen/qwen-2.5-72b-instruct")
    )
    payload = {
        "model": selected_model,
        "messages": messages,
        "temperature": kw.get("temperature", 0.1),
        "max_tokens": kw.get("max_tokens", 1000),
    }
    if kw.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    data = await _post(OR_URL, {
        "Authorization": f"Bearer {key}",
        "HTTP-Referer": _env("APP_REFERER", "https://call-assist.app"),
        "X-Title": "Call-Assist",
    }, payload)
    data["_provider"] = "openrouter"
    return data

async def call_ai(messages, provider: Literal["auto","groq","openrouter"] = None, **kw):
    # Vision payloads contain list-based content blocks; Groq text chat rejects them.
    # Route every image request directly to the vision-capable OpenRouter model.
    has_image = any(
        isinstance(m, dict) and isinstance(m.get("content"), list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "image")
            for part in m.get("content", [])
        )
        for m in messages
    )
    if has_image:
        return await _openrouter(messages, **kw)
    provider = (provider or _env("AI_PROVIDER", "auto")).lower()
    if provider == "groq": return await _groq(messages, **kw)
    if provider == "openrouter": return await _openrouter(messages, **kw)
    try:
        return await _groq(messages, **kw)
    except Exception as e:
        logger.warning(f"Groq failed ({e}) → Trying OpenRouter")
        return await _openrouter(messages, **kw)

def extract_text(resp):
    try:
        content = resp["choices"][0]["message"].get("content", "")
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
