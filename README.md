# VoiceSplit v3 — Speaker Diarization Platform

## What's Fixed in v3

### Root Cause of v2 Bug (always detecting 1 speaker)
The original platform applied SVD to **frame-level** features (10ms frames). At this timescale, every frame looks nearly identical to every other frame — so all singular values come out equal, and the BIC formula always picks rank=1.

### v3 Architectural Changes

| Component | v2 (broken) | v3 (fixed) |
|---|---|---|
| SVD input | Frame-level features [72 × T_frames] | **Segment-level embeddings [N_segs × D_emb]** |
| Speaker count | BIC on frame SVD (always → 1) | **Spectral eigengap + Ward dendrogram acceleration** |
| Features | MFCC + Δ + ΔΔ only | MFCC + Δ + **pitch statistics (F0 median/std)** |
| Kalman input | Frame embeddings | **Segment embeddings (stable identity)** |
| Clustering | Spectral clustering | **Ward hierarchical + fcluster** |
| Speaker hint | Not supported | **User override via `speaker_hint` param** |

## Setup

### Requirements
- Python 3.9+
- ffmpeg (for MP3 export)

```bash
# Install ffmpeg
sudo apt install ffmpeg          # Ubuntu/Debian
brew install ffmpeg              # macOS

# Install Python dependencies
cd backend
pip install -r requirements.txt
```

### Run

```bash
cd backend
uvicorn app:app --reload --port 8000
```

Then open: http://localhost:8000/app

## API

### POST /upload
```
Content-Type: multipart/form-data

file          : audio file (wav/mp3/flac/ogg/m4a/webm/opus)
max_speakers  : int (default: 8)  — ceiling on speaker count
speaker_hint  : int (default: 0)  — 0 = auto, >0 = biases toward this count
```

Returns: `{ "job_id": "...", "status": "queued" }`

### GET /status/{job_id}
Returns job status + results when done:
```json
{
  "status": "done",
  "n_speakers": 3,
  "total_duration_sec": 22.05,
  "processing_time_sec": 45.2,
  "vad_speech_ratio": 0.85,
  "singular_values": [...],
  "speakers": [
    {
      "speaker": 1,
      "label": "Speaker 1",
      "duration_sec": 9.3,
      "wav_url": "/download/jobid/1/wav",
      "mp3_url": "/download/jobid/1/mp3"
    },
    ...
  ],
  "pipeline_log": [...]
}
```

### GET /download/{job_id}/{speaker_num}/{fmt}
Download speaker audio. `fmt` = `wav` or `mp3`.

## Pipeline (v3)

```
Audio
  ↓ 1. DC removal + normalisation + pre-emphasis
  ↓ 2. Multi-feature VAD (RMS + ZCR + spectral flatness)
  ↓ 3. MFCC (n=20) + Δ features, frame-level
  ↓ 4. Sliding CMVN (removes channel effects)
  ↓ 5. Pitch tracking (F0 median/std per segment)
  ↓ 6. 1.5s sliding window segment embeddings (energy-weighted mean+std+pitch)
  ↓ 7. SVD on segment matrix [N_seg × D_emb] → meaningful singular values
  ↓ 8. Spectral eigengap on cosine similarity matrix → n_speakers estimate 1
  ↓ 9. Ward dendrogram acceleration → n_speakers estimate 2
  ↓ 10. Fusion: median(eigengap, dendrogram, user_hint)
  ↓ 11. Ward hierarchical clustering in SVD subspace
  ↓ 12. Kalman filtering (per-speaker tracker, innovation gating)
  ↓ 13. Re-clustering on Kalman-smoothed embeddings
  ↓ 14. Frame-level label propagation + median smoothing
  ↓ 15. NMF (SVD warm-start) for Wiener mask construction
  ↓ 16. Per-speaker Wiener masking on STFT
  ↓ 17. iSTFT reconstruction
  ↓ 18. Export: WAV + MP3 per speaker
```

## Notes on the Test Audio

The included test audio (`derrickmckinnon-room-full-of-people-talking.mp3`) is a crowd scene — multiple speakers talking simultaneously with background noise. This is one of the hardest diarization scenarios because:

1. No clean single-speaker segments
2. Overlapping voices
3. Background noise floor is high

For this audio, v3 should detect 2–4 dominant voice clusters. The separation quality will be limited by the overlapping nature of the audio — diarization assumes speakers take turns, not talk simultaneously.

For better results:
- Use audio where speakers take turns (conversations, interviews, meetings)
- Set a `speaker_hint` if you know the number of speakers
- Longer audio (>30s) gives more reliable estimates
