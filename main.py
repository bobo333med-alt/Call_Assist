import os, json, time, asyncio, tempfile, logging, secrets, hashlib, subprocess, re
import httpx
from typing import Optional, Dict
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel
from openai import AsyncOpenAI
import edge_tts
import imageio_ffmpeg
from ai_router import call_ai, extract_text
from luna_realtime import router as luna_realtime_router

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("call-assist")
app = FastAPI(title="Call-Assist API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(luna_realtime_router)

@app.middleware("http")
async def transcribe_ingress_diagnostics(request, call_next):
    if request.url.path in ("/transcribe", "/messenger/transcribe") and request.method == "POST":
        started = time.monotonic()
        log.info(
            "TRANSCRIBE ingress content_length=%s content_type=%s origin=%s",
            request.headers.get("content-length", "unknown"),
            request.headers.get("content-type", "unknown"),
            request.headers.get("origin", "none"),
        )
        try:
            response = await call_next(request)
            log.info(
                "TRANSCRIBE response status=%s elapsed=%.2fs",
                response.status_code, time.monotonic() - started
            )
            return response
        except Exception:
            log.exception("TRANSCRIBE ingress failed elapsed=%.2fs", time.monotonic() - started)
            raise
    return await call_next(request)

GROQ_BASE = "https://api.groq.com/openai/v1"
LANG_NAMES = {"ar":"Arabic","fr":"French","en":"English","de":"German","tr":"Turkish","it":"Italian","zh":"Chinese","ru":"Russian","es":"Spanish","pt":"Portuguese","nl":"Dutch","no":"Norwegian","ja":"Japanese","ko":"Korean","ms":"Malay","yue":"Cantonese","id":"Indonesian","th":"Thai","vi":"Vietnamese","ur":"Urdu","sw":"Swahili"}
WHISPER_LANG_CODES = frozenset({"ar","fr","en","de","tr","it","zh","ru","es","pt","nl","no","ja","ko","ms","id","th","vi","ur","sw"})
SPEECH_LANGUAGE_ALIASES = {
    "arabic":"ar","العربية":"ar","english":"en","anglais":"en","anglais":"en","français":"fr","french":"fr",
    "german":"de","deutsch":"de","turkish":"tr","türkçe":"tr","italian":"it","italiano":"it",
    "spanish":"es","español":"es","portuguese":"pt","português":"pt","chinese":"zh","中文":"zh",
    "russian":"ru","русский":"ru","dutch":"nl","norwegian":"no","japanese":"ja","日本語":"ja",
    "korean":"ko","한국어":"ko","malay":"ms","indonesian":"id","thai":"th","vietnamese":"vi",
    "urdu":"ur","swahili":"sw","cantonese":"yue","粵語":"yue","粤语":"yue"
}

def normalize_speech_language(value: str) -> str:
    """Accept language codes, locale tags (fr-FR), or common language names."""
    raw = (value or "").strip().replace("_", "-").lower()
    if not raw:
        return ""
    if raw in SPEECH_LANGUAGE_ALIASES:
        return SPEECH_LANGUAGE_ALIASES[raw]
    base = raw.split("-", 1)[0]
    return SPEECH_LANGUAGE_ALIASES.get(base, base if base in LANG_NAMES else "")
TRANS_CACHE = {}
SMART_TRANSLATION_API_URL = os.getenv("SMART_TRANSLATION_API_URL", "").strip().rstrip("/")
SMART_TRANSLATION_API_KEY = os.getenv("SMART_TRANSLATION_API_KEY", "").strip()

async def smart_translation_api(text: str, src: str, tgt: str) -> str:
    """Use the private Smart Translation API when configured; never expose its key to the browser."""
    if not SMART_TRANSLATION_API_URL or not SMART_TRANSLATION_API_KEY:
        return ""
    payload = {
        "text": text[:5000],
        "source_lang": src,
        "target_lang": tgt,
        "with_audio": False,
    }
    headers = {"x-api-key": SMART_TRANSLATION_API_KEY}
    timeout = httpx.Timeout(50.0, connect=12.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            f"{SMART_TRANSLATION_API_URL}/v1/translate/text",
            json=payload,
            headers=headers,
        )
    if response.status_code >= 400:
        raise RuntimeError(
            f"Smart Translation API HTTP {response.status_code}: {response.text[:160]}"
        )
    result = response.json()
    translated = (result.get("translated_text") or "").strip()
    if not translated:
        raise RuntimeError("Smart Translation API returned an empty translation")
    log.info(
        "SMART_TRANSLATION success source=%s target=%s remaining_credits=%s",
        src, tgt, result.get("remaining_credits", "unknown")
    )
    return translated

SESSIONS = {}
# Groq Whisper free-tier allows 10 requests/minute. Serialize calls and leave headroom.
_whisper_request_lock = asyncio.Lock()
_whisper_last_request_at = 0.0

async def deepgram_transcribe(audio_path: str, language: str = ""):
    """Transcribe audio with Deepgram Nova-3. Returns (text, detected_language)."""
    key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPGRAM_API_KEY is not configured")
    params = {"model": os.getenv("DEEPGRAM_MODEL", "nova-3"), "smart_format": "true", "punctuate": "true"}
    normalized_language = normalize_speech_language(language)
    if normalized_language in WHISPER_LANG_CODES:
        params["language"] = normalized_language
    else:
        # Unsupported or ambiguous language tags use provider-side language detection.
        params["detect_language"] = "true"
    with open(audio_path, "rb") as audio:
        payload = audio.read()
    if not payload:
        raise RuntimeError("Audio payload is empty")
    headers = {"Authorization": f"Token {key}", "Content-Type": "application/octet-stream"}
    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
        response = await client.post("https://api.deepgram.com/v1/listen", params=params, headers=headers, content=payload)
        if response.status_code >= 400:
            raise RuntimeError(f"Deepgram HTTP {response.status_code}: {response.text[:220]}")
        body = response.json()
    channels = body.get("results", {}).get("channels", [])
    alternatives = channels[0].get("alternatives", []) if channels else []
    transcript = (alternatives[0].get("transcript", "") if alternatives else "").strip()
    detected = (channels[0].get("detected_language", "") if channels else "") or language or ""
    detected = detected.lower()
    aliases = {"arabic":"ar","english":"en","french":"fr","german":"de","turkish":"tr","italian":"it","spanish":"es","portuguese":"pt","chinese":"zh","cantonese":"yue","russian":"ru","dutch":"nl","norwegian":"no","japanese":"ja","korean":"ko","malay":"ms","indonesian":"id","thai":"th","vietnamese":"vi","urdu":"ur","swahili":"sw"}
    detected_code = aliases.get(detected, detected)
    if normalize_speech_language(language) == "yue" and detected_code == "zh":
        detected_code = "yue"
    return transcript, detected_code


def is_groq_rate_limit_error(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    if status != 429:
        return False
    message = str(error).lower()
    return status == 429 or "429" in message or "rate limit" in message


async def groq_whisper_create(client, args, max_attempts=3):
    global _whisper_last_request_at
    for attempt in range(max_attempts):
        async with _whisper_request_lock:
            wait_for_slot = 6.2 - (time.monotonic() - _whisper_last_request_at)
            if wait_for_slot > 0:
                await asyncio.sleep(wait_for_slot)
            _whisper_last_request_at = time.monotonic()
            try:
                return await client.audio.transcriptions.create(**args)
            except Exception as exc:
                message = str(exc)
                lower = message.lower()
                status = getattr(exc, "status_code", None)
                is_429 = status == 429 or "429" in message or "rate limit" in lower
                if not is_429 or "requests per day" in lower or attempt + 1 >= max_attempts:
                    raise
                match = re.search(r"try again in (\d+(?:\.\d+)?)s", lower)
                delay = max(6.5, float(match.group(1)) + 1.0 if match else 7.0)
                log.warning("Groq Whisper RPM limit; queued retry in %.1fs (attempt %d/%d)", delay, attempt + 1, max_attempts)
                await asyncio.sleep(delay)
    raise RuntimeError("Groq Whisper retries exhausted")

class TurnRequest(BaseModel):
    text: str
    source_lang: str
    target_lang: str
    company_memory: str = ""
    mode: str = "translate"
class SummaryRequest(BaseModel):
    transcript: str
    company_memory: str = ""
class ChatRequest(BaseModel):
    messages: list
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

@app.get("/")
@app.get("/health")
async def health():
    return {"ok": True, "status": "Call-Assist Backend is Running", "ai_provider": "groq_only", "groq_key": bool(os.getenv("GROQ_API_KEY")), "deepgram_key": bool(os.getenv("DEEPGRAM_API_KEY"))}

FIREBASE_PROJECT_ID = "chat-core-app"
FIREBASE_JWKS_URL = "https://www.googleapis.com/service_accounts/v1/jwk/securetoken@system.gserviceaccount.com"
_firebase_jwks_client = None

def verify_firebase_id_token(token: str):
    """Verify the Firebase ID token against Google's rotating Secure Token keys."""
    global _firebase_jwks_client
    import jwt
    if _firebase_jwks_client is None:
        _firebase_jwks_client = jwt.PyJWKClient(FIREBASE_JWKS_URL, cache_keys=True)
    signing_key = _firebase_jwks_client.get_signing_key_from_jwt(token)
    return jwt.decode(
        token,
        signing_key.key,
        algorithms=["RS256"],
        audience=FIREBASE_PROJECT_ID,
        issuer=f"https://securetoken.google.com/{FIREBASE_PROJECT_ID}",
    )


_firebase_admin_app = None

def get_firebase_admin():
    global _firebase_admin_app
    import firebase_admin
    from firebase_admin import credentials
    if _firebase_admin_app is None:
        raw = os.getenv('FIREBASE_SERVICE_ACCOUNT_JSON', '').strip()
        if not raw:
            raise RuntimeError('FIREBASE_SERVICE_ACCOUNT_JSON is not configured')
        service_account = json.loads(raw)
        if service_account.get('project_id') != FIREBASE_PROJECT_ID:
            raise RuntimeError('Service account must belong to chat-core-app')
        try:
            _firebase_admin_app = firebase_admin.get_app()
        except ValueError:
            _firebase_admin_app = firebase_admin.initialize_app(credentials.Certificate(service_account))
    return _firebase_admin_app

class FriendContactRequest(BaseModel):
    contact: str

@app.post('/friends/request-by-contact')
async def friend_request_by_contact(req: FriendContactRequest, authorization: str = Header(default='')):
    if not authorization.startswith('Bearer '):
        raise HTTPException(401, 'يلزم تسجيل الدخول.')
    try:
        identity = await asyncio.to_thread(verify_firebase_id_token, authorization[7:].strip())
    except Exception:
        raise HTTPException(401, 'جلسة الدخول غير صالحة؛ أعد تسجيل الدخول.')
    requester_uid = str(identity.get('user_id') or identity.get('sub') or '')
    contact = (req.contact or '').strip()
    is_email = bool(re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', contact))
    phone = re.sub(r'[\s().-]', '', contact)
    is_phone = bool(re.fullmatch(r'\+[1-9]\d{7,14}', phone))
    if not requester_uid or (not is_email and not is_phone):
        raise HTTPException(400, 'أدخل بريداً صحيحاً أو رقماً دولياً يبدأ بعلامة +.')
    try:
        admin_app = await asyncio.to_thread(get_firebase_admin)
        from firebase_admin import auth as fauth, firestore
        if is_email:
            target = await asyncio.to_thread(fauth.get_user_by_email, contact.lower(), app=admin_app)
        else:
            target = await asyncio.to_thread(fauth.get_user_by_phone_number, phone, app=admin_app)
        if target.uid != requester_uid:
            db_admin = firestore.client(app=admin_app)
            friend_ref = db_admin.collection('users').document(requester_uid).collection('friends').document(target.uid)
            exists = await asyncio.to_thread(friend_ref.get)
            if not exists.exists:
                ref = db_admin.collection('friend_requests').document(requester_uid + '_' + target.uid)
                await asyncio.to_thread(ref.set, {'from': requester_uid, 'fromName': (identity.get('name') or identity.get('email') or 'User')[:80], 'to': target.uid, 'createdAt': int(time.time() * 1000)})
    except Exception as exc:
        from firebase_admin import auth as fauth
        if not isinstance(exc, fauth.UserNotFoundError):
            log.exception('Private friend contact lookup failed')
            if 'FIREBASE_SERVICE_ACCOUNT_JSON' in str(exc) or 'service account' in str(exc).lower():
                raise HTTPException(503, 'ميزة البحث بالبريد والهاتف تحتاج إعداد Firebase Admin مرة واحدة في Render.')
            raise HTTPException(502, 'تعذر تنفيذ طلب الصداقة حالياً.')
    return {'ok': True, 'message': 'إذا كان الحساب مسجلاً بهذا البريد أو الرقم، فقد أُرسل طلب الصداقة.'}

@app.post("/media/signature")
async def media_signature(authorization: str = Header(default="")):
    """Issue a short-lived Cloudinary upload signature only to authenticated Firebase users."""
    cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME", "").strip()
    api_key = os.getenv("CLOUDINARY_API_KEY", "").strip()
    api_secret = os.getenv("CLOUDINARY_API_SECRET", "").strip()
    if not (cloud_name and api_key and api_secret):
        raise HTTPException(503, "خدمة تخزين الوسائط غير مهيأة على الخادم.")
    if not authorization.startswith("Bearer "):
        raise HTTPException(401, "يلزم تسجيل الدخول لإرسال المرفقات.")
    token = authorization[7:].strip()
    try:
        identity = await asyncio.to_thread(verify_firebase_id_token, token)
    except Exception:
        raise HTTPException(401, "انتهت جلسة الدخول أو أن رمز المصادقة غير صالح.")
    uid = str(identity.get("user_id") or identity.get("sub") or "")
    if not uid:
        raise HTTPException(401, "تعذر تحديد المستخدم المسجل.")
    timestamp = int(time.time())
    folder = f"call-assist/users/{uid}"
    signature_payload = f"folder={folder}&timestamp={timestamp}"
    signature = hashlib.sha1(
        (signature_payload + api_secret).encode("utf-8")
    ).hexdigest()
    return {
        "cloud_name": cloud_name,
        "api_key": api_key,
        "timestamp": timestamp,
        "folder": folder,
        "signature": signature,
    }

@app.get("/health/groq")
async def health_groq():
    if not os.getenv("GROQ_API_KEY"): return {"status":"missing"}
    try:
        c=AsyncOpenAI(base_url=GROQ_BASE, api_key=os.getenv("GROQ_API_KEY"), timeout=15)
        await c.chat.completions.create(model=os.getenv("GROQ_MODEL","openai/gpt-oss-20b"),messages=[{"role":"user","content":"Reply OK"}],max_tokens=5)
        return {"status":"ok"}
    except Exception as e: return {"status":"error","detail":str(e)[:250]}

@app.get("/call_assist.html")
def get_agent_app():
    if os.path.exists("call_assist.html"): return FileResponse("call_assist.html")
    raise HTTPException(404,"Frontend file not found")
@app.get("/admin.html")
def get_admin_app():
    if os.path.exists("admin.html"): return FileResponse("admin.html")
    raise HTTPException(404,"Admin file not found")

async def translate_text(text: str, src: str, tgt: str) -> str:
    text=(text or "").strip()
    if not text: raise HTTPException(400,"النص فارغ")
    if src == tgt: return text
    key=hashlib.sha1(f"{src}:{tgt}:{text}".encode()).hexdigest()
    if key in TRANS_CACHE: return TRANS_CACHE[key]
    prompt=[{"role":"system","content":f"Translate from {LANG_NAMES.get(src,src)} to {LANG_NAMES.get(tgt,tgt)}. Return ONLY the translation, without explanation."},{"role":"user","content":text[:5000]}]
    try:
        try:
            smart_translated = await smart_translation_api(text, src, tgt)
            if smart_translated:
                TRANS_CACHE[key] = smart_translated
                if len(TRANS_CACHE) > 500:
                    TRANS_CACHE.pop(next(iter(TRANS_CACHE)))
                return smart_translated
        except Exception as smart_error:
            log.warning(
                "Smart Translation API unavailable; using existing Call Assist translation fallback: %s",
                str(smart_error)[:180],
            )
        translated=""
        for attempt in range(2):
            response=await call_ai(prompt, provider="auto", temperature=0.0, max_tokens=1200)
            translated=extract_text(response).strip().strip('"')
            if translated:
                break
            log.warning("Groq returned an empty translation; retrying once")
            if attempt == 0:
                await asyncio.sleep(0.7)
        if not translated:
            raise RuntimeError("Groq returned an empty translation twice; no source text was sent as a translation")
        TRANS_CACHE[key]=translated
        if len(TRANS_CACHE)>500: TRANS_CACHE.pop(next(iter(TRANS_CACHE)))
        return translated
    except Exception as e:
        log.exception("Translation failed")
        raise HTTPException(502, f"تعذرت الترجمة: {str(e)[:180]}")

@app.post("/translate")
async def translate_endpoint(req: TranslateRequest):
    src=(req.source_lang or "ar").lower(); tgt=(req.target_lang or "en").lower()
    return {"translated":await translate_text(req.text,src,tgt),"source_lang":src,"target_lang":tgt}

@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    if not req.messages: raise HTTPException(400,"messages فارغة")
    messages=req.messages
    try:
        # Groq Qwen vision handles image requests; no external provider fallback.
        provider="auto" if req.is_translation else "groq"
        if req.session_id and not req.is_translation and req.session_id in SESSIONS:
            ctx=SESSIONS[req.session_id][-10:]
            messages=messages[:1]+ctx+messages[1:] if messages and messages[0].get("role")=="system" else ctx+messages
        resp=await call_ai(messages, provider=provider, temperature=0.1 if req.is_translation else 0.6, max_tokens=1200)
        reply=extract_text(resp)
        if not reply: raise RuntimeError("AI returned empty response")
        if req.session_id and not req.is_translation:
            last=next((m.get("content","") for m in reversed(messages) if m.get("role")=="user"),"")
            SESSIONS.setdefault(req.session_id,[]).extend([{"role":"user","content":last if isinstance(last,str) else "[media]"},{"role":"assistant","content":reply}])
            SESSIONS[req.session_id]=SESSIONS[req.session_id][-16:]
        return {"reply":reply}
    except HTTPException: raise
    except Exception as e:
        log.exception("Chat failed")
        raise HTTPException(502,f"فشل طلب الذكاء الاصطناعي: {str(e)[:200]}")

@app.post("/tts")
async def tts_endpoint(req: TTSRequest):
    text=(req.text or "").strip()
    if not text: raise HTTPException(400,"text فارغ")
    voices={"ar":"ar-SA-ZariyahNeural","fr":"fr-FR-DeniseNeural","en":"en-US-JennyNeural","de":"de-DE-KatjaNeural","tr":"tr-TR-EmelNeural","it":"it-IT-ElsaNeural","es":"es-ES-ElviraNeural","pt":"pt-PT-RaquelNeural","zh":"zh-CN-XiaoxiaoNeural","ru":"ru-RU-SvetlanaNeural","nl":"nl-NL-ColetteNeural","no":"nb-NO-PernilleNeural","ja":"ja-JP-NanamiNeural","ko":"ko-KR-SunHiNeural","ms":"ms-MY-YasminNeural","yue":"zh-HK-HiuGaaiNeural","id":"id-ID-GadisNeural","th":"th-TH-PremwadeeNeural","vi":"vi-VN-HoaiMyNeural","ur":"ur-PK-UzmaNeural","sw":"sw-KE-ZuriNeural"}
    voice=voices.get((req.lang or "ar").lower(),"en-US-JennyNeural")
    try:
        chunks=bytearray()
        async for part in edge_tts.Communicate(text[:4000],voice).stream():
            if part.get("type")=="audio": chunks.extend(part["data"])
        if not chunks: raise RuntimeError("TTS returned empty audio")
        return Response(bytes(chunks),media_type="audio/mpeg",headers={"Cache-Control":"no-store"})
    except Exception as e: raise HTTPException(502,f"TTS failed: {str(e)[:180]}")

@app.post("/transcribe")
async def transcribe_endpoint(file: UploadFile=File(...), target_lang: str=Form("ar"), language: str=Form(""), duration_ms: int=Form(0), messenger_mode: bool=Form(False), translate: bool=True):
    started=time.monotonic()
    name=(file.filename or "audio.webm").lower()
    ctype=(file.content_type or "").lower()
    video_exts=(".mp4",".mov",".m4v",".webm",".avi",".mkv")
    is_video=ctype.startswith("video/") or name.endswith(video_exts)
    log.info("TRANSCRIBE start filename=%s content_type=%s video=%s target=%s", name, ctype, is_video, target_lang)
    audio_exts=(".webm",".wav",".mp3",".m4a",".ogg",".mpga",".mpeg",".flac")
    if not is_video and not (ctype.startswith("audio/") or name.endswith(audio_exts) or ctype=="application/octet-stream"):
        raise HTTPException(415,"نوع الملف غير مدعوم؛ أرسل ملفاً صوتياً أو فيديو.")
    data=await file.read(25*1024*1024+1)
    log.info("TRANSCRIBE upload_read bytes=%d elapsed=%.2fs", len(data), time.monotonic()-started)
    if len(data)>25*1024*1024: raise HTTPException(413,"حجم الملف يتجاوز 25MB")
    if len(data)<1000: return {"original":"","translated":"","reason":"too_small"}
    if not os.getenv("DEEPGRAM_API_KEY") and not os.getenv("GROQ_API_KEY"):
        raise HTTPException(503,"يجب ضبط DEEPGRAM_API_KEY أو GROQ_API_KEY في Render")
    source_path=None
    audio_path=None
    try:
        suffix=os.path.splitext(name)[1] or (".mp4" if is_video else ".webm")
        with tempfile.NamedTemporaryFile(delete=False,suffix=suffix) as tmp:
            tmp.write(data); source_path=tmp.name
        if is_video:
            audio_path=source_path+".wav"
            ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            result=await asyncio.to_thread(subprocess.run,[ffmpeg,"-y","-i",source_path,"-vn","-ac","1","-ar","16000","-t","600","-f","wav",audio_path],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=90)
            if result.returncode!=0 or not os.path.exists(audio_path) or os.path.getsize(audio_path)<1000:
                detail=result.stderr.decode("utf-8","ignore")[-500:]
                raise HTTPException(422,"تعذر استخراج الصوت من الفيديو. "+detail[-250:])
        else:
            # Normalize browser recordings before STT: mono 16 kHz PCM and consistent loudness.
            # This shared preprocessing is used by Messenger and Face-to-Face without changing their UI flows.
            normalized_path = source_path + ".normalized.wav"
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            normalized = await asyncio.to_thread(
                subprocess.run,
                [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                 "-i", source_path, "-vn", "-ac", "1", "-ar", "16000",
                 "-af", "loudnorm=I=-18:TP=-2:LRA=11", "-c:a", "pcm_s16le", normalized_path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=90
            )
            if normalized.returncode != 0 or not os.path.exists(normalized_path) or os.path.getsize(normalized_path) < 1000:
                detail = normalized.stderr.decode("utf-8", "ignore")[-300:]
                raise HTTPException(422, "تعذر تجهيز التسجيل الصوتي للتعرّف. " + detail[-180:])
            audio_path = normalized_path
            log.info("TRANSCRIBE audio_normalized original_bytes=%d normalized_bytes=%d",
                     len(data), os.path.getsize(audio_path))
        log.info("TRANSCRIBE stt_start bytes=%d", os.path.getsize(audio_path))
        original = ""
        requested_language = normalize_speech_language(language)
        src = requested_language
        result = None
        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        deepgram_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
        if groq_key:
            client = AsyncOpenAI(base_url=GROQ_BASE, api_key=groq_key, timeout=120)
            try:
                with open(audio_path, "rb") as audio:
                    args = {
                        "model": os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3"),
                        "file": audio,
                        "response_format": "verbose_json",
                        "temperature": 0.0,
                    }
                    whisper_language = "zh" if requested_language == "yue" else requested_language
                    if whisper_language in WHISPER_LANG_CODES:
                        args["language"] = whisper_language
                    if requested_language == "ar":
                        args["prompt"] = "هذه محادثة طبيعية باللغة العربية، وقد تتضمن لهجة تونسية أو عربية دارجة. اكتب الكلام المسموع كما قيل بدقة، ولا تستبدل الكلمات بتخمينات."
                    # The multilingual Whisper model handles all supported languages; pass a
                    # normalized language hint when known and leave detection automatic otherwise.
                    result = await groq_whisper_create(client, args)
                original = (getattr(result, "text", "") or "").strip()
                detected = (getattr(result, "language", "") or whisper_language or requested_language or "").lower()
                src = normalize_speech_language(detected) or requested_language
                if requested_language == "yue" and src == "zh":
                    src = "yue"
                log.info("TRANSCRIBE groq_whisper_success language=%s chars=%d elapsed=%.2fs", src, len(original), time.monotonic()-started)
            except Exception as primary_error:
                if not is_groq_rate_limit_error(primary_error) or not deepgram_key:
                    raise
                log.warning("Groq daily Whisper quota exhausted; switching this request to Deepgram Nova-3.")
                original, detected = await deepgram_transcribe(audio_path, language)
                src = normalize_speech_language(detected) or requested_language
                log.info("TRANSCRIBE deepgram_quota_fallback_success language=%s chars=%d elapsed=%.2fs", src, len(original), time.monotonic()-started)
        elif deepgram_key:
            log.info("GROQ_API_KEY absent; using configured Deepgram Nova-3 speech recognition.")
            original, detected = await deepgram_transcribe(audio_path, language)
            src = normalize_speech_language(detected) or requested_language
            log.info("TRANSCRIBE deepgram_primary_success language=%s chars=%d elapsed=%.2fs", src, len(original), time.monotonic()-started)
        else:
            raise HTTPException(503, "يلزم ضبط GROQ_API_KEY أو DEEPGRAM_API_KEY للتعرّف على الكلام.")
        if not original: return {"original":"","translated":"","reason":"no_speech"}
        if messenger_mode:
            # Port the Chat-Core speech-quality gate to Messenger only.
            if duration_ms and duration_ms < 400:
                return {"original":"","translated":"","reason":"too_short"}
            if len(original.strip()) < 2:
                return {"original":"","translated":"","reason":"empty"}
            blacklist = (
                "كلمات شائعة", "شائعة تشير", "تخيلها", "ترمزية", "شائعة بالعربية",
                "الموضوعات في الوصف", "اشتركوا في القناة", "شكراً لكم", "شكرا لكم",
                "Thank you for watching", "Subscribe to", "Amara.org", "ترجمة"
            )
            if any(term.lower() in original.lower() for term in blacklist):
                return {"original":"","translated":"","reason":"hallucination"}
            segments = getattr(result, "segments", None) if "result" in locals() else None
            if segments:
                probabilities = []
                for segment in segments:
                    if isinstance(segment, dict):
                        probability = segment.get("no_speech_prob")
                    else:
                        probability = getattr(segment, "no_speech_prob", None)
                    if probability is not None:
                        try: probabilities.append(float(probability))
                        except (TypeError, ValueError): pass
                if probabilities and all(value > 0.6 for value in probabilities):
                    return {"original":"","translated":"","reason":"no_speech"}
        target=(target_lang or "ar").lower()
        if messenger_mode and not translate:
            translated = ""
            log.info("MESSENGER translation_skipped reason=translation_disabled")
        else:
            log.info("TRANSCRIBE translation_start source=%s target=%s", src, target)
            translated=await translate_text(original,src,target) if target!=src else original
        log.info("TRANSCRIBE success elapsed=%.2fs", time.monotonic()-started)
        return {"original":original,"translated":translated,"source_lang":src,"reason":"ok","media_type":"video" if is_video else "audio"}
    except HTTPException: raise
    except subprocess.TimeoutExpired:
        raise HTTPException(408,"استغرق استخراج الصوت من الفيديو وقتاً أطول من المسموح.")
    except Exception as e:
        log.exception("Transcription failed")
        raise HTTPException(502,f"فشل تحويل الصوت إلى نص: {str(e)[:180]}")
    finally:
        for path in (audio_path,source_path):
            if path and os.path.exists(path):
                try: os.remove(path)
                except OSError: pass


@app.post("/messenger/transcribe")
async def messenger_transcribe_endpoint(
    file: UploadFile = File(...),
    target_lang: str = Form("ar"),
    language: str = Form(""),
    duration_ms: int = Form(0),
    translate: bool = Form(True),
):
    """Dedicated Messenger route; translation can be skipped to save AI requests."""
    log.info("MESSENGER_TRANSCRIBE request received translate=%s", translate)
    return await transcribe_endpoint(file, target_lang, language, duration_ms, True, translate)

class Rooms:
    def __init__(self): self.rooms={}; self.lock=asyncio.Lock()
    async def join(self,code,ws,name,lang,listen):
        async with self.lock:
            room=self.rooms.setdefault(code,{"users":{},"history":[]})
            room["users"][ws]={"name":name,"lang":lang,"listen_lang":listen or lang}
            return list(room["users"].values())
    async def users(self,code):
        async with self.lock: return dict(self.rooms.get(code,{}).get("users",{}))
    async def leave(self,code,ws):
        async with self.lock:
            room=self.rooms.get(code)
            if room and ws in room["users"]:
                del room["users"][ws]
                if not room["users"]: self.rooms.pop(code,None)
    async def broadcast(self,code,msg,exclude=None):
        for peer in (await self.users(code)):
            if peer is not exclude:
                try: await peer.send_json(msg)
                except Exception: pass
rooms=Rooms()

@app.websocket("/ws/{room_code}")
async def websocket_endpoint(ws: WebSocket,room_code: str):
    code=room_code.upper().strip(); await ws.accept(); joined=False; name="User"
    try:
        first=await asyncio.wait_for(ws.receive_json(),timeout=20)
        if first.get("type")!="join": await ws.close(); return
        name=(first.get("name") or "User")[:30]; lang=first.get("lang","ar"); listen=first.get("listen_lang",lang)
        users=await rooms.join(code,ws,name,lang,listen); joined=True
        await ws.send_json({"type":"joined","users":[{"name":u["name"],"lang":u["lang"],"listen_lang":u["listen_lang"]} for u in users]})
        await rooms.broadcast(code,{"type":"user_joined","name":name,"lang":lang,"listen_lang":listen},exclude=ws)
        while True:
            msg=await ws.receive_json(); typ=msg.get("type")
            if typ=="ping": await ws.send_json({"type":"pong"})
            elif typ=="change_lang":
                lang=msg.get("lang",lang)
                listen=msg.get("listen_lang",listen or lang)
                async with rooms.lock:
                    if code in rooms.rooms and ws in rooms.rooms[code]["users"]:
                        rooms.rooms[code]["users"][ws]["lang"]=lang
                        rooms.rooms[code]["users"][ws]["listen_lang"]=listen
            elif typ in ("rtc-offer","rtc-answer","rtc-ice"):
                await rooms.broadcast(code,msg,exclude=ws)
            elif typ=="message":
                text=(msg.get("text") or "").strip()[:3000]
                if not text: continue
                users=await rooms.users(code)
                for peer,u in users.items():
                    target=u.get("listen_lang",u.get("lang","en"))
                    source=lang
                    translated=await translate_text(text,source,target) if target!=source else text
                    try: await peer.send_json({"type":"translated","from_name":name,"from_lang":source,"original":text,"translated":translated,"target_lang":target,"is_mine":peer is ws})
                    except Exception: pass
    except (WebSocketDisconnect,asyncio.TimeoutError): pass
    finally:
        if joined:
            await rooms.leave(code,ws)
            await rooms.broadcast(code,{"type":"user_left","name":name})

@app.post("/ai/process_turn")
async def process_turn(req: TurnRequest):
    prompt=f'Translate from {req.source_lang} to {req.target_lang}. Also classify sentiment as happy, neutral, or angry and give a short Arabic coaching tip. Return JSON with translation, sentiment, coach_tip. Company context: {req.company_memory}'
    try:
        resp=await call_ai([{"role":"system","content":prompt},{"role":"user","content":req.text}],temperature=0.1,max_tokens=500,json_mode=True)
        data=json.loads(extract_text(resp))
        return {"translation":data.get("translation",""),"sentiment":data.get("sentiment","neutral"),"coach_tip":data.get("coach_tip",""),"provider":resp.get("_provider")}
    except Exception as e: raise HTTPException(502,str(e)[:200])
@app.post("/ai/summary")
async def generate_summary(req: SummaryRequest):
    prompt=f'Summarize this call. Context: {req.company_memory}. Return JSON: summary, action_items array, resolution (Resolved/Pending/Escalated).'
    try: return json.loads(extract_text(await call_ai([{"role":"system","content":prompt},{"role":"user","content":req.transcript}],temperature=0.1,max_tokens=400,json_mode=True)))
    except Exception as e: raise HTTPException(502,str(e)[:200])
