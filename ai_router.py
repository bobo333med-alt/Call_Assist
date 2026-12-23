import os, asyncio, logging, re
from typing import Literal
import httpx

logger = logging.getLogger("ai_router")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT, MAX_RETRIES = 40, 2
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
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
                    if r.status_code == 429:
                        detail = r.text[:300]
                        lower = detail.lower()
                        if "requests per minute" in lower and attempt + 1 < MAX_RETRIES:
                            match = re.search(r"try again in (\d+(?:\.\d+)?)s", lower)
                            delay = max(2.0, float(match.group(1)) + 1.0 if match else 5.0)
                            logger.warning("Groq chat RPM limit; retrying after %.1fs", delay)
                            await asyncio.sleep(delay)
                            continue
                        raise RuntimeError(f"Groq rate limit exceeded: {detail}")
                    await asyncio.sleep(1.0 * (2 ** attempt))
                    continue
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError:
                raise
            except httpx.HTTPError as e:
                last = str(e)
                if attempt + 1 < MAX_RETRIES:
                    await asyncio.sleep(1.0 * (2 ** attempt))
        raise RuntimeError(f"Groq AI HTTP failed: {last}")

async def _groq(messages, model=None, **kw):
    key = _env("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY missing")
    has_image = any(
        isinstance(m, dict) and isinstance(m.get("content"), list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "image")
            for part in m.get("content", [])
        )
        for m in messages
    )
    if has_image:
        selected_model = model or GROQ_VISION_MODEL
    else:
        selected_model = model or _env("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        if selected_model in RETIRED_GROQ_MODELS:
            logger.warning("Configured Groq model %s is retired; using %s", selected_model, DEFAULT_GROQ_MODEL)
            selected_model = DEFAULT_GROQ_MODEL
    payload = {
        "model": selected_model,
        "messages": messages,
        "temperature": kw.get("temperature", 0.1),
        "max_tokens": kw.get("max_tokens", 1000),
    }
    if kw.get("json_mode"):
        payload["response_format"] = {"type": "json_object"}
    data = await _post(GROQ_URL, {"Authorization": f"Bearer {key}"}, payload)
    data["_provider"] = "groq"
    data["_model"] = selected_model
    return data

async def call_ai(messages, provider: Literal["auto","groq","openrouter"] = None, **kw):
    # Groq is the only AI provider. Never send requests or fallbacks to OpenRouter.
    if provider and provider.lower() == "openrouter":
        raise RuntimeError("OpenRouter is disabled. Chat-Core uses Groq only.")
    return await _groq(messages, **kw)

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
            return "\\n".join(part for part in parts if part).strip()
        return str(content or "").strip()
    except (KeyError, IndexError, TypeError, AttributeError):
        return ""
