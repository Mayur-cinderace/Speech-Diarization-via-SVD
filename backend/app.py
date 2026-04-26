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
import io
import json
import os
import uuid
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, BackgroundTasks, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import aiofiles
import numpy as np

from diarization_engine import run_pipeline, EngineConfig
from eval_framework import (
    load_rttm,
    evaluate,
    evaluate_intrinsic,
    batch_evaluate_from_rttms,
    segments_to_rttm,
    pipeline_result_to_segments,
    EvalConfig,
)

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


def process_job(
    job_id: str,
    audio_path: str,
    max_speakers: int,
    user_hint: int,
    kalman_enabled: bool,
    enable_noise_reduction: bool = True,
):
    jobs[job_id]["status"] = "processing"
    try:
        cfg = EngineConfig(max_speakers=max_speakers, kalman_enabled=kalman_enabled)
        hint = user_hint if user_hint > 0 else None
        result = run_pipeline(
            audio_path=audio_path,
            out_dir=str(OUTPUT_DIR / job_id),
            job_id=job_id,
            cfg=cfg,
            user_speaker_hint=hint,
            enable_noise_reduction=enable_noise_reduction,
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
            "eigengap_estimate": result.eigengap_estimate,
            "dendrogram_estimate": result.dendrogram_estimate,
            "embedding_backend": result.embedding_backend,
            "noise_reduction_applied": result.noise_reduction_applied,
            "transcript": result.transcript,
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
    speaker_hint: int = Form(default=0),
    kalman_enabled: bool = Form(default=True),
    noise_reduction: bool = Form(default=True),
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
        process_job, job_id, str(save_path), max_speakers, speaker_hint,
        kalman_enabled, noise_reduction,
    )

    logger.info(
        f"Job {job_id} queued for {file.filename} "
        f"(hint={speaker_hint}, kalman={kalman_enabled}, noise_reduction={noise_reduction})"
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "kalman_enabled": kalman_enabled,
        "noise_reduction": noise_reduction,
    }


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


@app.get("/download/{job_id}/transcript/{fmt}")
async def download_transcript(job_id: str, fmt: str):
    """Download the transcript in txt, srt, or rttm format."""
    if fmt not in ("txt", "srt", "rttm"):
        raise HTTPException(400, "Format must be txt, srt, or rttm")
    file_path = OUTPUT_DIR / job_id / f"{job_id}_transcript.{fmt}"
    if not file_path.exists():
        raise HTTPException(404, f"Transcript .{fmt} not found — job may still be processing or transcript generation failed")
    media_types = {"txt": "text/plain", "srt": "text/plain", "rttm": "text/plain"}
    return FileResponse(str(file_path), media_type=media_types[fmt], filename=file_path.name)


RTTM_DIR = BASE_DIR / "rttms"
RTTM_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Standalone noise-reduction endpoint
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/denoise")
async def denoise_endpoint(
    file: UploadFile = File(...),
    energy_percentile: float = Form(default=20.0,
        description="RMS percentile below which frames are treated as noise (5–40)"),
    alpha: float = Form(default=2.0,
        description="Spectral subtraction over-subtraction factor (1–4)"),
    beta: float = Form(default=1.5,
        description="Spectral subtraction order: 1=magnitude, 2=power"),
):
    """
    Standalone noise-reduction service.

    Upload any audio file; receive a denoised WAV back immediately (synchronous).
    Does NOT run diarization — pure noise reduction only.
    """
    try:
        from noise_reduction import denoise_audio, NoiseConfig
    except ImportError:
        raise HTTPException(500, "noise_reduction module not available")

    allowed_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm", ".opus"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(400, f"Unsupported file type: {ext}")

    nr_id = uuid.uuid4().hex[:10]
    raw_path = UPLOAD_DIR / f"nr_{nr_id}{ext}"
    out_path = OUTPUT_DIR / f"nr_{nr_id}_denoised.wav"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    async with aiofiles.open(raw_path, "wb") as f:
        await f.write(await file.read())

    try:
        import librosa
        import soundfile as sf
        y, sr = librosa.load(str(raw_path), sr=16_000, mono=True)
        cfg_nr = NoiseConfig(
            sample_rate=sr,
            energy_percentile=float(energy_percentile),
            ss_alpha=float(alpha),
            ss_beta=float(beta),
        )
        y_clean = denoise_audio(y, sample_rate=sr, cfg=cfg_nr)
        sf.write(str(out_path), y_clean, sr, subtype="PCM_16")
    except Exception as e:
        logger.exception("Noise reduction failed")
        raise HTTPException(500, f"Noise reduction error: {e}")

    return FileResponse(
        str(out_path),
        media_type="audio/wav",
        filename=f"{Path(file.filename).stem}_denoised.wav",
    )


# ══════════════════════════════════════════════════════════════════════════════
# Supervised evaluation endpoints (reference RTTM required)
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/evaluate/single")
async def evaluate_single(
    reference: UploadFile = File(..., description="Reference RTTM file"),
    hypothesis: UploadFile = File(..., description="Hypothesis RTTM file"),
    collar: float = Form(default=0.25, description="Collar in seconds"),
    frame_step: float = Form(default=0.01, description="Evaluation frame step (s)"),
    skip_overlap: bool = Form(default=False),
):
    """
    Supervised evaluation: upload reference + hypothesis RTTM files.

    Returns DER, JER, coverage, purity, F-measure, V-measure,
    per-speaker breakdown, and a confusion matrix.
    """
    eval_id = uuid.uuid4().hex[:8]

    async def _save(upload: UploadFile, suffix: str) -> str:
        dest = RTTM_DIR / f"{eval_id}_{suffix}.rttm"
        async with aiofiles.open(dest, "wb") as f:
            await f.write(await upload.read())
        return str(dest)

    ref_path = await _save(reference, "ref")
    hyp_path = await _save(hypothesis, "hyp")

    try:
        ref_segs = load_rttm(ref_path)
        hyp_segs = load_rttm(hyp_path)
        cfg = EvalConfig(collar=collar, frame_step=frame_step, skip_overlap=skip_overlap)
        report = evaluate(ref_segs, hyp_segs, cfg=cfg)
        return JSONResponse(content=report.to_dict())
    except Exception as e:
        logger.exception("Evaluation failed")
        raise HTTPException(400, f"Evaluation error: {e}")


@app.post("/evaluate/job/{job_id}")
async def evaluate_job(
    job_id: str,
    reference: UploadFile = File(..., description="Reference RTTM for this job"),
    collar: float = Form(default=0.25),
    frame_step: float = Form(default=0.01),
):
    """
    Supervised evaluation of a completed VoiceSplit job.

    Looks up the finished job, converts its speaker segments to hypothesis
    RTTM format, then scores against the uploaded reference.
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(400, f"Job not complete (status={job['status']})")

    ref_path = RTTM_DIR / f"{job_id}_ref.rttm"
    async with aiofiles.open(ref_path, "wb") as f:
        await f.write(await reference.read())

    try:
        ref_segs = load_rttm(str(ref_path))

        class _ResultProxy:
            total_duration_sec = job.get("total_duration_sec", 0)
            speakers = job.get("speakers", [])

        hyp_segs = pipeline_result_to_segments(
            _ResultProxy(), file_id=Path(str(ref_path)).stem
        )
        hyp_rttm_path = RTTM_DIR / f"{job_id}_hyp.rttm"
        segments_to_rttm(hyp_segs, str(hyp_rttm_path))

        cfg = EvalConfig(collar=collar, frame_step=frame_step)
        report = evaluate(ref_segs, hyp_segs, cfg=cfg, file_id=job_id)

        return JSONResponse(content={
            **report.to_dict(),
            "hyp_rttm": str(hyp_rttm_path),
        })
    except Exception as e:
        logger.exception(f"Job evaluation failed for {job_id}")
        raise HTTPException(400, f"Evaluation error: {e}")


@app.post("/evaluate/batch")
async def evaluate_batch(
    pairs: str = Form(
        ...,
        description=(
            "JSON array of {ref_rttm, hyp_rttm} server-side path pairs. "
            "Example: [{\"ref_rttm\": \"/rttms/r1.rttm\", \"hyp_rttm\": \"/rttms/h1.rttm\"}]"
        ),
    ),
    collar: float = Form(default=0.25),
    frame_step: float = Form(default=0.01),
):
    """Supervised batch evaluation from server-side RTTM path pairs."""
    try:
        pair_list = json.loads(pairs)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"Invalid JSON in 'pairs': {e}")

    rttm_pairs = [(p["ref_rttm"], p["hyp_rttm"]) for p in pair_list]
    cfg = EvalConfig(collar=collar, frame_step=frame_step)

    try:
        report = batch_evaluate_from_rttms(rttm_pairs, cfg=cfg)
        return JSONResponse(content=report.to_dict())
    except Exception as e:
        logger.exception("Batch evaluation failed")
        raise HTTPException(400, f"Batch evaluation error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Reference-free (intrinsic) evaluation endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/evaluate/intrinsic")
async def evaluate_intrinsic_upload(
    hypothesis: UploadFile = File(..., description="Hypothesis RTTM file"),
    embeddings: Optional[UploadFile] = File(default=None,
        description="Optional .npy file of [N×D] segment embeddings"),
    labels: Optional[UploadFile] = File(default=None,
        description="Optional .npy file of [N] integer cluster labels"),
    frame_step: float = Form(default=0.01),
):
    """
    Reference-free (intrinsic) evaluation — no ground-truth RTTM needed.

    Accepts a hypothesis RTTM and optionally the segment embeddings and
    cluster labels produced by the diarization engine.

    Returns structural metrics (speaker count, turn durations, change rate,
    temporal consistency) and, when embeddings are provided, cluster quality
    metrics (silhouette, Davies-Bouldin, Calinski-Harabasz, intra-cohesion,
    cluster separation).

    This endpoint is useful for:
      - Monitoring diarization quality in production without annotated data
      - Comparing configuration variants (e.g. Kalman on vs off)
      - Detecting obviously bad outputs (e.g. silhouette < 0.05)
    """
    eval_id = uuid.uuid4().hex[:8]

    hyp_path = RTTM_DIR / f"{eval_id}_hyp.rttm"
    async with aiofiles.open(hyp_path, "wb") as f:
        await f.write(await hypothesis.read())

    E_arr = None
    L_arr = None

    if embeddings is not None:
        try:
            emb_bytes = await embeddings.read()
            E_arr = np.load(io.BytesIO(emb_bytes))
            if E_arr.ndim == 1:
                raise ValueError("Embeddings array must be 2-D [N×D]")
        except Exception as e:
            logger.warning(f"Could not load embeddings: {e}")
            E_arr = None

    if labels is not None:
        try:
            lbl_bytes = await labels.read()
            L_arr = np.load(io.BytesIO(lbl_bytes))
        except Exception as e:
            logger.warning(f"Could not load labels: {e}")
            L_arr = None

    try:
        hyp_segs = load_rttm(str(hyp_path))
        report = evaluate_intrinsic(
            hyp_segs=hyp_segs,
            embeddings=E_arr,
            labels=L_arr,
            frame_step=frame_step,
            file_id=eval_id,
        )
        return JSONResponse(content=report.to_dict())
    except Exception as e:
        logger.exception("Intrinsic evaluation failed")
        raise HTTPException(400, f"Intrinsic evaluation error: {e}")


@app.post("/evaluate/intrinsic/job/{job_id}")
async def evaluate_intrinsic_job(job_id: str):
    """
    Reference-free evaluation of a completed VoiceSplit job.

    Uses the stored job output (speaker segments + durations) to compute
    structural diarization quality metrics without any reference annotation.

    To also get embedding-based cluster quality metrics, call
    POST /evaluate/intrinsic with the embeddings .npy file instead.
    """
    if job_id not in jobs:
        raise HTTPException(404, "Job not found")
    job = jobs[job_id]
    if job["status"] != "done":
        raise HTTPException(400, f"Job not complete (status={job['status']})")

    try:
        class _ResultProxy:
            total_duration_sec = job.get("total_duration_sec", 0)
            speakers = job.get("speakers", [])

        hyp_segs = pipeline_result_to_segments(_ResultProxy(), file_id=job_id)
        report = evaluate_intrinsic(hyp_segs=hyp_segs, file_id=job_id)
        return JSONResponse(content=report.to_dict())
    except Exception as e:
        logger.exception(f"Intrinsic job evaluation failed for {job_id}")
        raise HTTPException(400, f"Intrinsic evaluation error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Misc endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/evaluate/download/{job_id}/hyp_rttm")
async def download_hyp_rttm(job_id: str):
    """Download the hypothesis RTTM generated for a job (after /evaluate/job/{job_id})."""
    rttm_path = RTTM_DIR / f"{job_id}_hyp.rttm"
    if not rttm_path.exists():
        raise HTTPException(404, "Hypothesis RTTM not found. Run /evaluate/job/{job_id} first.")
    return FileResponse(str(rttm_path), media_type="text/plain", filename=rttm_path.name)


@app.get("/")
async def root():
    return {"message": "VoiceSplit v3 API – visit /app for the UI"}