import os
import time
import asyncio
import secrets
import logging
import tempfile
import hashlib
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Tuple

import edge_tts
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form 
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel
from openai import AsyncOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("chat-core")

# تم تصحيح أسماء نماذج Groq هنا
GROQ_KEYS = [k.strip() for k in os.environ.get("GROQ_API_KEYS", "").split(",") if k.strip()]
GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_TEXT_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
GROQ_FAST_MODEL = "openai/gpt-oss-20b"

class RoomManager:
    def __init__(self):
        self.rooms = {}
        self.lock = asyncio.Lock()

    def _new_code(self):
        alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "".join(secrets.choice(alphabet) for _ in range(6))

    async def create_room(self):
        async with self.lock:
            code = self._new_code()
            while code in self.rooms:
                code = self._new_code()
            self.rooms[code] = {"created_at": time.time(), "users": {}, "history": []}
            return code

    async def join(self, code, ws, name, lang, listen_lang=None):
        async with self.lock:
            if code not in self.rooms:
                self.rooms[code] = {"created_at": time.time(), "users": {}, "history": []}
            if len(self.rooms[code]["users"]) >= 50:
                return False
            self.rooms[code]["users"][ws] = {"name": name, "lang": lang, "listen_lang": listen_lang or lang}
            return True

    async def update_user_lang(self, code, ws, new_lang, new_listen_lang=None):
        async with self.lock:
            if code in self.rooms and ws in self.rooms[code]["users"]:
                if new_lang: self.rooms[code]["users"][ws]["lang"] = new_lang
                if new_listen_lang: self.rooms[code]["users"][ws]["listen_lang"] = new_listen_lang

    async def leave(self, code, ws):
        async with self.lock:
            if code in self.rooms and ws in self.rooms[code]["users"]:
                del self.rooms[code]["users"][ws]
                if not self.rooms[code]["users"]:
                    del self.rooms[code]

    async def get_ws_users(self, code):
        async with self.lock:
            if code not in self.rooms:
                return {}
            return dict(self.rooms[code]["users"])

    async def get_users_list(self, code):
        async with self.lock:
            if code not in self.rooms:
                return []
            return [{"name": u["name"], "lang": u.get("listen_lang", u["lang"])} for u in self.rooms[code]["users"].values()]

    async def get_history(self, code):
        async with self.lock:
            if code not in self.rooms:
                return []
            return list(self.rooms[code]["history"])

    async def add_history(self, code, entry):
        async with self.lock:
            if code in self.rooms:
                self.rooms[code]["history"].append(entry)
                self.rooms[code]["history"] = self.rooms[code]["history"][-20:]

    async def broadcast(self, code, message, exclude=None):
        users = await self.get_ws_users(code)
        for ws in users:
            if ws == exclude:
                continue
            try:
                await ws.send_json(message)
            except Exception:
                pass

room_manager = RoomManager()

@asynccontextmanager
async def lifespan(app):
    if not GROQ_KEYS:
        logger.error("⚠️ GROQ_API_KEYS empty!")
    else:
        logger.info(f"✅ {len(GROQ_KEYS)} Groq key(s) loaded.")
    yield

app = FastAPI(title="Chat-Core API", version="21.2 Ultra", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_sessions: Dict[str, dict] = {}
SESSION_MAX_MSGS = 16

def append_session(sid, user_text, reply):
    if not sid: return
    entry = _sessions.get(sid, {"msgs": []})
    entry["msgs"].append({"role": "user", "content": (user_text or "")[:1000]})
    entry["msgs"].append({"role": "assistant", "content": (reply or "")[:2000]})
    entry["msgs"] = entry["msgs"][-SESSION_MAX_MSGS:]
    _sessions[sid] = entry

def get_session(sid, last_n=6):
    if not sid: return []
    entry = _sessions.get(sid)
    if not entry: return []
    return entry["msgs"][-last_n:]

class ChatRequest(BaseModel):
    messages: List[dict]
    is_vision: bool = False
    is_translation: bool = False
    session_id: Optional[str] = None

class TTSRequest(BaseModel):
    text: str
    lang: str = "ar"
    voice: str = "woman"
    session_id: Optional[str] = None

class TranslateRequest(BaseModel):
    text: str
    source_lang: str = "ar"
    target_lang: str = "en"

_groq_idx = {"i": 0}
def next_groq_key():
    if not GROQ_KEYS: raise HTTPException(503, detail="لا يوجد مفتاح Groq.")
    k = GROQ_KEYS[_groq_idx["i"] % len(GROQ_KEYS)]
    _groq_idx["i"] += 1
    return k

def _classify_groq_error(e: Exception) -> Tuple[int, str]:
    status = getattr(e, "status_code", None)
    msg = str(e)
    if status == 401 or "invalid_api_key" in msg: return 401, "مفتاح Groq غير صالح."
    if status == 429 or "rate_limit" in msg: return 429, "تجاوز حد Groq مؤقتاً."
    return 502, f"خطأ Groq: {msg[:200]}"

async def call_groq(messages, models, temperature=0.7, max_tokens=2000, timeout=30.0):
    last_err = "no model tried"
    if not GROQ_KEYS: raise HTTPException(503, detail="No GROQ_KEYS.")
    for model in models:
        key = next_groq_key()
        client = AsyncOpenAI(base_url=GROQ_BASE, api_key=key, timeout=timeout)
        try:
            r = await client.chat.completions.create(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
            return r.choices[0].message.content
        except Exception as e:
            last_err = str(e)
            if "rate_limit" in last_err or "429" in last_err: await asyncio.sleep(0.8)
            continue
    raise HTTPException(*_classify_groq_error(Exception(last_err)))

async def smart_chat(messages, is_vision, temperature, max_tokens):
    return await call_groq(messages, GROQ_TEXT_MODELS, temperature, max_tokens)

LANG_NAMES = {"ar": "Arabic", "fr": "French", "en": "English", "de": "German", "tr": "Turkish", "it": "Italian", "zh": "Chinese", "ru": "Russian", "es": "Spanish", "pt": "Portuguese", "nl": "Dutch", "no": "Norwegian"}

_trans_cache: Dict[str, Tuple[str, float]] = {}
CACHE_TTL = 3600

def _cache_key(text: str, src: str, tgt: str) -> str:
    return f"{src}:{tgt}:{hashlib.sha1(text.encode('utf-8')).hexdigest()}"

async def translate_text(text: str, src_lang: str, tgt_lang: str) -> str:
    if not text or not text.strip() or src_lang == tgt_lang: return text
    k = _cache_key(text, src_lang, tgt_lang)
    item = _trans_cache.get(k)
    if item and time.time() - item[1] < CACHE_TTL: return item[0]
    try:
        result = await call_groq(
            messages=[
                {"role": "system", "content": f"Translate from {LANG_NAMES.get(src_lang, src_lang)} to {LANG_NAMES.get(tgt_lang, tgt_lang)}. Output ONLY the translation."},
                {"role": "user", "content": text},
            ],
            models=[GROQ_FAST_MODEL, GROQ_TEXT_MODELS[0]], temperature=0.0, max_tokens=800, timeout=20.0
        )
        out = (result or "").strip().strip('"').strip("'")
        if out:
            _trans_cache[k] = (out, time.time())
            return out
        raise HTTPException(502, detail="خدمة الترجمة لم تُرجع نتيجة.")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(502, detail="تعذر إتمام الترجمة عبر خدمة Groq.")

HALLUCINATION_BLACKLIST = [
    "كلمات شائعة", "شائعة تشير", "تخيلها", "ترمزية", "شائعة بالعربية", 
    "الموضوعات في الوصف", "اشتركوا في القناة", "شكراً لكم", "شكرا لكم",
    "Thank you for watching", "Subscribe to", "Amara.org", "ترجمة"
]

async def _run_whisper_verbose(temp_path: str, language: str) -> dict:
    key = next_groq_key()
    client = AsyncOpenAI(base_url=GROQ_BASE, api_key=key, timeout=120.0)
    with open(temp_path, "rb") as af:
        kwargs = {"model": "whisper-large-v3", "file": af, "temperature": 0.0, "response_format": "verbose_json"}
        if language and language in LANG_NAMES:
            kwargs["language"] = language
        resp = await client.audio.transcriptions.create(**kwargs)
    return resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)

def _should_reject(result: dict, duration_ms: int) -> Tuple[bool, str]:
    text = (result.get("text") or "").strip()
    if not text or len(text) < 2: return True, "empty"
    if duration_ms and duration_ms < 500: return True, "too_short"
    for bad_word in HALLUCINATION_BLACKLIST:
        if bad_word in text: return True, "hallucination"
    no_speech = float(result.get("no_speech_prob") or 0.0)
    if no_speech > 0.4: return True, "no_speech"
    return False, "ok"

TTS_VOICES = {
    "ar": {"man": "ar-SA-HamedNeural", "woman": "ar-SA-ZariyahNeural", "girl": "ar-EG-SalmaNeural", "child": "ar-EG-SalmaNeural"},
    "fr": {"man": "fr-FR-HenriNeural", "woman": "fr-FR-DeniseNeural", "girl": "fr-FR-EloiseNeural", "child": "fr-FR-EloiseNeural"},
    "en": {"man": "en-US-GuyNeural", "woman": "en-US-JennyNeural", "girl": "en-US-AriaNeural", "child": "en-US-AnaNeural"},
    "de": {"man": "de-DE-ConradNeural", "woman": "de-DE-KatjaNeural", "girl": "de-DE-AmelieNeural", "child": "de-DE-AmelieNeural"},
    "tr": {"man": "tr-TR-AhmetNeural", "woman": "tr-TR-EmelNeural", "girl": "tr-TR-EmelNeural", "child": "tr-TR-EmelNeural"},
    "it": {"man": "it-IT-DiegoNeural", "woman": "it-IT-ElsaNeural", "girl": "it-IT-IsabellaNeural", "child": "it-IT-IsabellaNeural"},
    "zh": {"man": "zh-CN-YunxiNeural", "woman": "zh-CN-XiaoxiaoNeural", "girl": "zh-CN-XiaoyiNeural", "child": "zh-CN-XiaoyiNeural"},
    "ru": {"man": "ru-RU-DmitryNeural", "woman": "ru-RU-SvetlanaNeural", "girl": "ru-RU-DariyaNeural", "child": "ru-RU-DariyaNeural"},
    "es": {"man": "es-ES-AlvaroNeural", "woman": "es-ES-ElviraNeural", "girl": "es-ES-LuciaNeural", "child": "es-ES-LuciaNeural"},
    "pt": {"man": "pt-PT-DuarteNeural", "woman": "pt-PT-RaquelNeural", "girl": "pt-PT-RaquelNeural", "child": "pt-PT-RaquelNeural"},
    "nl": {"man": "nl-NL-MaartenNeural", "woman": "nl-NL-ColetteNeural", "girl": "nl-NL-ColetteNeural", "child": "nl-NL-ColetteNeural"},
    "no": {"man": "nb-NO-FinnNeural", "woman": "nb-NO-PernilleNeural", "girl": "nb-NO-PernilleNeural", "child": "nb-NO-PernilleNeural"},
}

def _pick_voice(lang: str, voice: str) -> Tuple[str, str, str]:
    table = TTS_VOICES.get((lang or "ar").lower()) or TTS_VOICES["en"]
    name = table.get((voice or "woman").lower()) or table["woman"]
    return name, "+0%", "+0Hz"

async def synthesize_tts(text: str, lang: str, voice: str) -> bytes:
    name, rate, pitch = _pick_voice(lang, voice)
    buf = bytearray()
    communicate = edge_tts.Communicate(text, name, rate=rate, pitch=pitch)
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio": buf.extend(chunk["data"])
    return bytes(buf)

@app.get("/health")
async def health(): return {"ok": True, "keys": len(GROQ_KEYS)}

@app.get("/health/groq")
async def health_groq():
    if not GROQ_KEYS: return {"status": "missing"}
    try:
        await call_groq([{"role": "user", "content": "ping"}], [GROQ_FAST_MODEL], temperature=0.0, max_tokens=5, timeout=10.0)
        return {"status": "ok"}
    except Exception as e: return {"status": "error", "detail": str(e)}

@app.post("/translate")
async def translate_endpoint(req: TranslateRequest):
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(400, detail="النص فارغ")
    if len(text) > 5000:
        raise HTTPException(413, detail="النص يتجاوز الحد المسموح")
    source = (req.source_lang or "ar").lower()
    target = (req.target_lang or "en").lower()
    translated = await translate_text(text, source, target)
    return {"translated": translated, "source_lang": source, "target_lang": target}


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.messages: raise HTTPException(400, detail="messages فارغة")
    messages = req.messages
    if req.session_id and not req.is_translation:
        ctx = get_session(req.session_id)
        if ctx and messages[0].get("role") == "system": messages = [messages[0]] + ctx + messages[1:]
    reply = await smart_chat(messages, req.is_vision, 0.0 if req.is_translation else 0.7, 800 if req.is_translation else 2000)
    if req.session_id and not req.is_translation:
        last_user = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), "")
        append_session(req.session_id, last_user if isinstance(last_user, str) else "[media]", reply)
    return {"reply": reply}

@app.post("/tts")
async def tts_endpoint(req: TTSRequest):
    text = (req.text or "").strip()
    if not text: raise HTTPException(400, detail="text فارغ")
    try:
        audio = await synthesize_tts(text[:4000], req.lang, req.voice)
        return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "public, max-age=3600"})
    except Exception as e: raise HTTPException(503, detail=f"TTS Error: {e}")

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile = File(...), target_lang: str = Form("ar"), language: str = Form(""), duration_ms: int = Form(0)):
    contents = await file.read(25 * 1024 * 1024 + 1)
    if len(contents) > 25 * 1024 * 1024:
        raise HTTPException(413, detail="حجم الملف الصوتي يتجاوز 25 ميغابايت")
    if len(contents) < 1000: return {"original": "", "translated": "", "reason": "too_small"}
    if file.content_type and not (file.content_type.startswith("audio/") or file.content_type in ("video/webm", "video/mp4", "application/octet-stream")):
        raise HTTPException(415, detail="نوع الملف ليس صوتياً مدعوماً")
    suffix = os.path.splitext(file.filename or "")[1] or ".webm"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_path = tmp.name; tmp.write(contents)
    try:
        result = await _run_whisper_verbose(temp_path, language)
        reject, reason = _should_reject(result, duration_ms)
        if reject: return {"original": "", "translated": "", "reason": reason}
        original = (result.get("text") or "").strip()
        # Whisper يكتشف لغة المتحدث تلقائياً عندما لا تُرسل لغة مفروضة من الواجهة.
        detected = (result.get("language") or language or "ar").strip().lower()
        whisper_aliases = {
            "arabic": "ar", "english": "en", "french": "fr", "german": "de",
            "turkish": "tr", "italian": "it", "chinese": "zh", "russian": "ru",
            "spanish": "es", "portuguese": "pt", "dutch": "nl", "norwegian": "no",
            "japanese": "ja", "korean": "ko", "hindi": "hi", "indonesian": "id",
            "ukrainian": "uk", "polish": "pl", "swedish": "sv", "danish": "da",
            "finnish": "fi", "greek": "el", "hebrew": "he", "persian": "fa",
            "urdu": "ur", "vietnamese": "vi", "thai": "th", "malay": "ms"
        }
        source_lang = whisper_aliases.get(detected, detected)
        translated = original
        if target_lang and target_lang != source_lang:
            translated = await translate_text(original, source_lang, target_lang)
        return {"original": original, "translated": translated, "source_lang": source_lang, "reason": "ok"}
    except HTTPException:
        raise
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Transcription failed")
        raise HTTPException(502, detail="تعذر التعرف على الصوت؛ تحقق من خدمة الصوت ومفتاح Groq.") from e
    finally:
        if os.path.exists(temp_path): os.remove(temp_path)

@app.websocket("/ws/{room_code}")
async def ws_endpoint(websocket: WebSocket, room_code: str):
    room_code = room_code.upper().strip()
    await websocket.accept()
    joined, my_name, my_lang, my_listen_lang = False, "User", "ar", "ar"
    try:
        first = await asyncio.wait_for(websocket.receive_json(), timeout=10.0)
        if first.get("type") != "join": await websocket.close(); return
        my_name = (first.get("name") or "User")[:30]
        my_lang = first.get("lang", "ar")
        my_listen_lang = first.get("listen_lang", my_lang)
        if not await room_manager.join(room_code, websocket, my_name, my_lang, my_listen_lang):
            await websocket.send_json({"type": "error", "message": "Room full"}); await websocket.close(); return
        joined = True
        await websocket.send_json({"type": "joined", "users": await room_manager.get_users_list(room_code), "history": await room_manager.get_history(room_code)})
        await room_manager.broadcast(room_code, {"type": "user_joined", "name": my_name}, exclude=websocket)
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")
            if mtype == "ping": await websocket.send_json({"type": "pong"})
            elif mtype == "change_lang":
                my_lang = msg.get("lang", my_lang)
                my_listen_lang = msg.get("listen_lang", my_listen_lang)
                await room_manager.update_user_lang(room_code, websocket, my_lang, my_listen_lang)
            elif mtype in ["rtc-offer", "rtc-answer", "rtc-ice"]: await room_manager.broadcast(room_code, msg, exclude=websocket)
            elif mtype == "message":
                text = (msg.get("text") or "").strip()[:2000]
                if not text: continue
                ws_users = await room_manager.get_ws_users(room_code)
                target_langs = set(u.get("listen_lang", u["lang"]) for u in ws_users.values()) - {my_lang}
                translations: Dict[str, str] = {my_lang: text}
                for tgt in target_langs:
                    translations[tgt] = await translate_text(text, my_lang, tgt)
                await room_manager.add_history(room_code, {"from": my_name, "original": text, "from_lang": my_lang, "translations": translations})
                for ws, u in ws_users.items():
                    user_listen = u.get("listen_lang", u["lang"])
                    try: await ws.send_json({"type": "translated", "from_name": my_name, "from_lang": my_lang, "original": text, "translated": translations.get(user_listen, text), "target_lang": user_listen, "is_mine": (ws == websocket)})
                    except Exception: pass
    except (WebSocketDisconnect, asyncio.TimeoutError): pass
    finally:
        if joined:
            await room_manager.leave(room_code, websocket)
            await room_manager.broadcast(room_code, {"type": "user_left", "name": my_name})
