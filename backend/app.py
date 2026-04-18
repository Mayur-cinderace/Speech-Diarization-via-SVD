"""
VoiceSplit v3 – FastAPI Backend
Run with:  uvicorn app:app --reload --port 8000
"""
import sys, types

def _make_stub(name):
    m = types.ModuleType(name)
    m.__file__ = "<stub>"
    sys.modules[name] = m
    return m

for _mod in ("k2", "_k2", "flair", "flair.embeddings"):
    if _mod not in sys.modules:
        _make_stub(_mod)
import os
import uuid
import logging
import threading
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import aiofiles

from diarization_engine import run_pipeline, EngineConfig

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"
FRONTEND_DIR = BASE_DIR / "frontend"

for d in [UPLOAD_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

jobs: dict = {}

app = FastAPI(title="VoiceSplit v3 API", version="3.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/app", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


# >>> MODIFIED: Added kalman_enabled parameter so callers can disable Kalman
# smoothing for debugging without touching engine config directly.
def process_job(
    job_id: str,
    audio_path: str,
    max_speakers: int,
    user_hint: int,
    kalman_enabled: bool,   # >>> MODIFIED
):
    jobs[job_id]["status"] = "processing"
    try:
        # >>> MODIFIED: Pass kalman_enabled through to EngineConfig
        cfg = EngineConfig(max_speakers=max_speakers, kalman_enabled=kalman_enabled)
        hint = user_hint if user_hint > 0 else None
        result = run_pipeline(
            audio_path=audio_path,
            out_dir=str(OUTPUT_DIR / job_id),
            job_id=job_id,
            cfg=cfg,
            user_speaker_hint=hint,
        )
        jobs[job_id].update({
            "status": "done",
            "n_speakers": result.n_speakers,
            "total_duration_sec": result.total_duration_sec,
            "speakers": result.speakers,
            "singular_values": result.singular_values,
            "processing_time_sec": result.processing_time_sec,
            "pipeline_log": result.pipeline_log,
            "vad_speech_ratio": result.vad_speech_ratio,
            # >>> ECAPA MODIFICATION: Surface which embedding backend ran so
            # clients can show "ECAPA-TDNN" vs "MFCC (fallback)" in the UI.
            "embedding_backend": result.embedding_backend,
        })
    except Exception as e:
        logger.exception(f"Job {job_id} failed")
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)


@app.get("/health")
async def health():
    return {"status": "ok", "version": "3.0.0"}


@app.post("/upload")
async def upload_audio(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    max_speakers: int = Form(default=8),
    speaker_hint: int = Form(default=0),        # 0 = auto-detect
    # >>> MODIFIED: Expose kalman_enabled as an optional form field.
    # Defaults to True (normal operation). Pass false to skip Kalman smoothing,
    # which is useful when debugging cluster quality or testing on short clips.
    kalman_enabled: bool = Form(default=True),
):
    allowed_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".opus"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    job_id = uuid.uuid4().hex[:12]
    save_path = UPLOAD_DIR / f"{job_id}{ext}"

    async with aiofiles.open(save_path, "wb") as f:
        content = await file.read()
        await f.write(content)

    jobs[job_id] = {"status": "queued", "filename": file.filename}
    background_tasks.add_task(
        process_job, job_id, str(save_path), max_speakers, speaker_hint, kalman_enabled  # >>> MODIFIED
    )

    # >>> MODIFIED: Echo kalman_enabled back in the queued response so clients
    # can confirm the setting was received.
    logger.info(f"Job {job_id} queued for {file.filename} (hint={speaker_hint}, kalman={kalman_enabled})")
    return {"job_id": job_id, "status": "queued", "kalman_enabled": kalman_enabled}  # >>> MODIFIED


@app.get("/status/{job_id}")
async def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id].copy()
    if "speakers" in job:
        for spk in job["speakers"]:
            for fmt in ("wav", "mp3"):
                if spk.get(fmt):
                    spk[f"{fmt}_url"] = f"/download/{job_id}/{spk['speaker']}/{fmt}"
                    del spk[fmt]
    return job


@app.get("/download/{job_id}/{speaker_num}/{fmt}")
async def download_speaker(job_id: str, speaker_num: int, fmt: str):
    if fmt not in ("wav", "mp3"):
        raise HTTPException(400, "Format must be wav or mp3")
    file_path = OUTPUT_DIR / job_id / f"{job_id}_speaker_{speaker_num:02d}.{fmt}"
    if not file_path.exists():
        raise HTTPException(404, "File not found")
    media_type = "audio/wav" if fmt == "wav" else "audio/mpeg"
    return FileResponse(str(file_path), media_type=media_type, filename=file_path.name)


@app.get("/")
async def root():
    return {"message": "VoiceSplit v3 API – visit /app for the UI"}