from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional, Tuple
import os
import uuid
import streamlink
import yt_dlp
import ffmpeg  # ffmpeg-python

# ---------- SPEED BOOST: prefer faster-whisper; fallback to openai-whisper ----------
USE_FASTER = True
try:
    from faster_whisper import WhisperModel
except Exception:
    USE_FASTER = False
    import whisper as ow_whisper  # openai-whisper fallback

from googletrans import Translator
from gtts import gTTS
from gtts.lang import tts_langs

app = FastAPI(title="Live Dubbing Backend", version="1.2.0")

# ---------------- Language normalization (so 'tel' works) ----------------
_LANG_6392_TO_6391 = {
    "tel": "te", "hin": "hi", "tam": "ta", "mal": "ml",
    "kan": "kn", "mar": "mr", "ben": "bn", "urd": "ur",
}
def normalize_lang(input_lang: str) -> str:
    if not input_lang:
        return input_lang
    s = input_lang.strip().lower().replace("_", "-")
    base = s.split("-")[0]
    base = _LANG_6392_TO_6391.get(base, base)
    # gTTS expects ISO-639-1 base codes, e.g., 'te'
    return base

# ---------------- Model init ----------------
if USE_FASTER:
    # Large speedups vs openai-whisper; auto-selects CPU/GPU.
    ASR_MODEL_SIZE = os.getenv("ASR_MODEL_SIZE", "large-v3")  # or "medium" for lighter
    WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "auto")      # "cuda" if GPU present
    WHISPER_COMPUTE = os.getenv("WHISPER_COMPUTE", "auto")    # "float16" on GPU
    asr_model = WhisperModel(ASR_MODEL_SIZE, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
else:
    # Fallback: your original openai-whisper model
    asr_model = ow_whisper.load_model("medium")

class DubPayload(BaseModel):
    youtube_url: str
    target_lang: str
    duration: int = 15  # seconds (set higher for more context)
    speed: float = 1.0  # TTS speaking rate (gTTS ignores rate; kept for future upgrade)

@app.get("/")
def root():
    return {"message": "Live Dubbing Backend — fast & clean ✨"}

# ---------------- Stream capture (fixed for >6s) ----------------
def _best_stream_url(youtube_url: str) -> str:
    try:
        streams = streamlink.streams(youtube_url)
        if not streams:
            raise RuntimeError("No streams from streamlink")
        for k in ("audio", "best", "worst"):
            if k in streams:
                return streams[k].url
        return list(streams.values())[0].url
    except Exception:
        ydl_opts = {"format": "bestaudio/best"}
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(youtube_url, download=False)
            return info["url"]

def _capture_for_asr(stream_url: str, seconds: int, out_wav: str):
    """
    Capture N seconds and pre-clean it for better ASR:
      - Cut on OUTPUT (avoids 6s HLS segment stop)
      - Denoise (afftdn) + Loudness normalize (loudnorm)
      - Mono 16 kHz PCM
    """
    try:
        (
            ffmpeg
            .input(
                stream_url,
                reconnect=1,
                reconnect_streamed=1,
                reconnect_on_network_error=1,
            )
            .output(
                out_wav,
                t=max(1, int(seconds)),
                format="wav", acodec="pcm_s16le",
                ac=1, ar=16000,
                af="afftdn=nf=-20, loudnorm=I=-16:LRA=11:TP=-1.5"
            )
            .overwrite_output()
            .run(capture_stdout=True, capture_stderr=True)
        )
    except ffmpeg.Error as e:
        raise HTTPException(status_code=500, detail=f"ffmpeg error: {e.stderr.decode(errors='ignore')}")

# ---------------- Transcription helpers ----------------
def _transcribe_audio(path_wav: str) -> str:
    """
    Faster + more accurate settings:
      - VAD filters silence
      - Beam search + temp schedule reduces hallucinations
    """
    if USE_FASTER:
        segments, info = asr_model.transcribe(
            path_wav,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=250),
            beam_size=6,
            best_of=5,
            temperature=[0.0, 0.2, 0.4],
            compression_ratio_threshold=2.4,
            no_speech_threshold=0.6,
        )
        text = "".join(seg.text for seg in segments).strip()
        return text
    else:
        # openai-whisper fallback
        result = asr_model.transcribe(path_wav, fp16=False)
        return result.get("text", "").strip()

# ---------------- API ----------------
@app.post("/dub")
def dub_audio(payload: DubPayload, background_tasks: BackgroundTasks):
    try:
        youtube_url = payload.youtube_url
        target_lang_raw = payload.target_lang
        duration = max(1, int(payload.duration))

        # 1) Resolve stream URL (streamlink → yt-dlp fallback)
        stream_url = _best_stream_url(youtube_url)

        # 2) Capture + clean to WAV for ASR (accuracy boost)
        wav_path = f"asr_{uuid.uuid4().hex}.wav"
        _capture_for_asr(stream_url, duration, wav_path)
        if not os.path.exists(wav_path):
            raise HTTPException(status_code=500, detail="Failed to capture audio")

        # 3) Transcribe (fast + tuned)
        text = _transcribe_audio(wav_path)
        if not text:
            raise HTTPException(status_code=422, detail="No speech detected")

        # 4) Translate (keeps your zero-setup flow)
        translator = Translator()
        # normalize to ISO-639-1 for googletrans/gTTS
        target_lang = normalize_lang(target_lang_raw)
        translated = translator.translate(text, dest=target_lang).text

        # 5) Validate TTS target
        if target_lang not in tts_langs():
            raise HTTPException(status_code=400, detail=f"gTTS does not support '{target_lang_raw}' (normalized: '{target_lang}')")

        # 6) TTS (gTTS). Note: gTTS is lightweight; for best naturalness switch to Google Cloud TTS later.
        dubbed_file = f"dubbed_{uuid.uuid4().hex}.mp3"
        tts = gTTS(translated, lang=target_lang)
        tts.save(dubbed_file)

        # 7) Cleanup temp input (best-effort)
        background_tasks.add_task(lambda p=wav_path: os.path.exists(p) and os.remove(p))

        # 8) Return dubbed mp3
        return FileResponse(dubbed_file, media_type="audio/mpeg", filename="dubbed_output.mp3")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))