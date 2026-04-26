"""
VoiceSplit v3 — Advanced Diarization Engine
============================================
Complete redesign fixing the core issues in v2:

ROOT CAUSE OF v2 BUG:
  - SVD was applied to FRAME-LEVEL features → all singular values near-equal
    (because any single frame looks similar to others at that timescale)
  - BIC formula over-penalised complexity → always chose rank=1
  - No pitch/prosodic features → couldn't distinguish speakers by voice type

v3 ARCHITECTURE:
─────────────────────────────────────────────────────────────────────────────
PREPROCESSING
  1.  DC removal + normalisation + pre-emphasis
  2.  Multi-feature VAD: energy + ZCR + spectral flatness + RMS gating
  3.  MFCC (n=20) + Δ + ΔΔ + spectral features + energy-weighted extraction
  4.  Sliding CMVN on frame features (removes channel effects)

SEGMENT EMBEDDING (key fix: SVD must operate on SEGMENTS, not frames)
  5.  Extract 0.8s windows with ~0.2s shift → ECAPA-TDNN speaker embeddings   # >>> ECAPA MODIFICATION
  6.  [Pitch stats removed — ECAPA-TDNN captures prosody implicitly]           # >>> ECAPA MODIFICATION
  7.  StandardScaler → L2 normalize → [N × D] segment matrix

RANK-ADAPTIVE SVD  (fixed rank selection)
  8.  SVD on segment matrix → meaningful singular values
  9.  KNN-graph eigengap on cosine similarity matrix → robust speaker count
      estimate + silhouette validation gate + coherence pre-check            # >>> SPEAKER COUNT FIX
  10. Multi-criteria fusion: eigengap (2x weight) + silhouette + user hint   # >>> SPEAKER COUNT FIX

KALMAN FILTERING
  11. Per-speaker Kalman tracker in SVD embedding space
      – Constant-velocity dynamics
      – Innovation gating (Mahalanobis²)
      – Smoothed posterior embeddings

CLUSTERING & TEMPORAL LABELLING
  12. Agglomerative clustering with cosine/average linkage on Kalman-smoothed SVD projections
  13. Frame-level label propagation via nearest segment
  14. Temporal median smoothing (removes flicker)
  15. Short segment merging (minimum duration constraint)

SEPARATION
  16. Per-speaker Wiener mask on STFT
  17. NMF warm-started with SVD for mask refinement
  18. iSTFT + Griffin-Lim phase consistency
  19. Output: WAV + MP3
─────────────────────────────────────────────────────────────────────────────
"""
import sys, types

# Stub out k2 so SpeechBrain's lazy loader doesn't crash on import
if "k2" not in sys.modules:
    stub = types.ModuleType("k2")
    stub.RaggedInt = None          # satisfies the attribute check
    sys.modules["k2"] = stub
    sys.modules["_k2"] = stub
import os
os.environ["SB_DISABLE_K2"] = "1"
os.environ["K2_DISABLE"] = "1"
import time
import logging
import warnings
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple, Dict

import numpy as np
from scipy.signal import medfilt, lfilter, butter
from scipy.linalg import svd as scipy_svd, eigh
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import kneighbors_graph
# >>> SPEAKER COUNT FIX: Added silhouette_score for cluster validation
from sklearn.metrics import silhouette_score
import soundfile as sf
import librosa
import librosa.effects

# Optional integrations — imported lazily so the engine still works without them
try:
    from noise_reduction import denoise_audio, NoiseConfig
    _NOISE_REDUCTION_AVAILABLE = True
except ImportError:
    _NOISE_REDUCTION_AVAILABLE = False
    logger_pre = logging.getLogger(__name__)
    logger_pre.warning("noise_reduction.py not found — noise reduction will be skipped")

try:
    from transcript_formatter import transcript_from_labels, TranscriptConfig
    _TRANSCRIPT_AVAILABLE = True
except ImportError:
    _TRANSCRIPT_AVAILABLE = False

# >>> ECAPA MODIFICATION: Import SpeechBrain and torch for ECAPA-TDNN embeddings
import torch
try:
    from speechbrain.inference import EncoderClassifier
    _SPEECHBRAIN_AVAILABLE = True
except ImportError:
    _SPEECHBRAIN_AVAILABLE = False
    logging.getLogger(__name__).warning(
        "speechbrain not installed — ECAPA-TDNN unavailable, will fall back to MFCC embeddings. "
        "Install with: pip install speechbrain"
    )

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# >>> ECAPA MODIFICATION: Global singleton for ECAPA-TDNN model.
_ECAPA_CLASSIFIER: Optional[object] = None  # will be EncoderClassifier once loaded

def _get_ecapa_classifier():
    """
    Return the global ECAPA-TDNN EncoderClassifier, loading it on first call.
    Subsequent calls return the already-loaded instance (no re-download).
    """
    global _ECAPA_CLASSIFIER
    if _ECAPA_CLASSIFIER is not None:
        return _ECAPA_CLASSIFIER

    if not _SPEECHBRAIN_AVAILABLE:
        return None

    try:
        logger.info("Loading ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb) — first call only...")
        _ECAPA_CLASSIFIER = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": "cpu"}
        )
        logger.info("ECAPA-TDNN model loaded successfully.")
    except Exception as e:
        logger.warning(f"Failed to load ECAPA-TDNN model ({e}). Will fall back to MFCC embeddings.")
        _ECAPA_CLASSIFIER = None

    return _ECAPA_CLASSIFIER


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class EngineConfig:
    # Audio
    sample_rate: int = 16_000
    pre_emphasis: float = 0.97

    # STFT
    n_fft: int = 512
    hop_length: int = 160       # 10 ms steps

    # MFCC
    n_mfcc: int = 20
    n_mels: int = 40
    fmin: float = 80.0
    fmax: float = 7_600.0

    # VAD
    vad_rms_percentile: float = 15.0    # Frames below this RMS percentile = silence
    vad_zcr_threshold: float = 0.20
    vad_context_frames: int = 8
    vad_min_speech_ms: float = 150.0

    # CMVN
    cmvn_window_sec: float = 3.0

    # Segment windows
    seg_window_sec: float = 0.8
    seg_shift_sec: float = 0.2
    seg_min_voiced_ratio: float = 0.20  # Skip segments with <20% voiced frames

    # SVD / speaker count
    svd_n_proj_dims: int = 12           # Project to this many SVD dims before clustering
    min_speakers: int = 1
    max_speakers: int = 8

    # Kalman
    kalman_process_noise: float = 2e-2
    kalman_obs_noise: float = 5e-2
    kalman_innovation_gate: float = 30.0
    kalman_enabled: bool = True

    # Clustering
    segment_min_sec: float = 0.3

    # NMF
    nmf_components: int = 32
    nmf_max_iter: int = 150
    nmf_alpha: float = 0.05

    # Wiener
    wiener_beta: float = 2.0
    wiener_floor: float = 0.001

    # KNN graph neighbors for eigengap similarity matrix
    knn_neighbors: int = 10

    # >>> SPEAKER COUNT FIX: Silhouette threshold below which k>1 is rejected.
    # Any silhouette score below this for k=2 means the data is one cluster.
    # Range: [-1, 1]. Conservative default of 0.10 rejects weak splits.
    silhouette_reject_threshold: float = 0.10

    # >>> SPEAKER COUNT FIX: Coherence threshold for single-speaker pre-check.
    # Mean pairwise cosine similarity above this → treat as single speaker
    # without running the full eigengap pipeline.
    single_speaker_coherence_threshold: float = 0.92


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – Audio Loading & Pre-processing
# ══════════════════════════════════════════════════════════════════════════════

def load_and_preprocess_audio(path: str, cfg: EngineConfig) -> Tuple[np.ndarray, np.ndarray]:
    # 🔥 FIX: convert unsupported formats (like .webm) to wav first
    if path.endswith(".webm"):
        wav_path = path.replace(".webm", ".wav")
        
        import subprocess
        subprocess.run([
            "ffmpeg", "-y",
            "-i", path,
            "-ac", "1",
            "-ar", str(cfg.sample_rate),
            wav_path
        ], check=True)

        path = wav_path  # 👈 switch to converted file

    # Now safe
    y, sr = librosa.load(path, sr=cfg.sample_rate, mono=True)

    y = y.astype(np.float64)
    y -= y.mean()
    peak = np.abs(y).max()
    if peak > 1e-8:
        y /= peak

    y_raw = y.astype(np.float32)

    # Pre-emphasis
    y_proc = np.append(y[0], y[1:] - cfg.pre_emphasis * y[:-1])

    return y_raw, y_proc.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – Voice Activity Detection
# ══════════════════════════════════════════════════════════════════════════════

def compute_vad_mask(y: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """
    Robust multi-feature VAD:
      - RMS energy gate (percentile-based, adaptive to the audio)
      - Zero-crossing rate gate
      - Spectral flatness gate
    """
    hop = cfg.hop_length
    frame_len = cfg.n_fft
    n_frames = 1 + (len(y) - frame_len) // hop
    if n_frames <= 0:
        return np.ones(max(1, len(y) // hop), dtype=bool)

    rms = librosa.feature.rms(y=y, frame_length=frame_len, hop_length=hop)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_len, hop_length=hop)[0]
    spec_flat = librosa.feature.spectral_flatness(y=y, n_fft=frame_len, hop_length=hop)[0]

    # Adaptive energy threshold: percentile of all frame energies
    rms_threshold = np.percentile(rms, cfg.vad_rms_percentile)
    energy_mask = rms >= rms_threshold

    # ZCR: voiced speech has moderate ZCR
    zcr_mask = zcr < cfg.vad_zcr_threshold

    # Spectral flatness: speech (not white noise) has low flatness
    flat_thresh = np.percentile(spec_flat, 70)
    flat_mask = spec_flat < flat_thresh

    # Combine
    vad = energy_mask & (zcr_mask | flat_mask)

    # Dilation
    ctx = cfg.vad_context_frames
    vad_dilated = vad.copy()
    for shift in range(1, ctx + 1):
        vad_dilated[shift:] |= vad[:-shift]
        vad_dilated[:-shift] |= vad[shift:]

    # Remove short segments
    min_frames = max(1, int(cfg.vad_min_speech_ms / 1000 * cfg.sample_rate / cfg.hop_length))
    vad_final = _remove_short_segments(vad_dilated, min_frames)

    speech_ratio = vad_final.mean()
    logger.info(f"VAD: {speech_ratio*100:.1f}% speech frames")

    if vad_final.sum() < 20:
        logger.warning("VAD found very little speech; using all frames")
        vad_final[:] = True

    return vad_final


def _remove_short_segments(mask: np.ndarray, min_len: int) -> np.ndarray:
    result = mask.copy()
    i = 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if (j - i) < min_len:
                result[i:j] = False
            i = j
        else:
            i += 1
    return result


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – Frame-Level MFCC + Δ + ΔΔ Features + Spectral Features + Pitch Tracking
# (Kept for MFCC fallback path — unchanged from v3 original)
# ══════════════════════════════════════════════════════════════════════════════

def extract_frame_features(y: np.ndarray, cfg: EngineConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract MFCC+Δ+ΔΔ frame features, spectral features, and pitch track.
    Used ONLY when ECAPA-TDNN is unavailable (fallback path).
    Returns: feats [feat_dim × T], pitch_track [T]
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=cfg.sample_rate,
        n_mfcc=cfg.n_mfcc,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin, fmax=cfg.fmax
    )  # [n_mfcc × T]
    delta1 = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)

    spec_centroid = librosa.feature.spectral_centroid(
        y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )
    spec_bandwidth = librosa.feature.spectral_bandwidth(
        y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )
    spec_rolloff = librosa.feature.spectral_rolloff(
        y=y, sr=cfg.sample_rate, n_fft=cfg.n_fft, hop_length=cfg.hop_length
    )

    spec_centroid_norm = spec_centroid / (cfg.sample_rate / 2.0)
    spec_bandwidth_norm = spec_bandwidth / (cfg.sample_rate / 2.0)
    spec_rolloff_norm = spec_rolloff / (cfg.sample_rate / 2.0)

    feats = np.vstack([
        mfcc,
        delta1,
        delta2,
        spec_centroid_norm,
        spec_bandwidth_norm,
        spec_rolloff_norm,
    ])

    logger.info("Extracting F0 with pyin (robust probabilistic YIN)...")
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz('C2'),
            fmax=librosa.note_to_hz('C7'),
            sr=cfg.sample_rate,
            hop_length=cfg.hop_length,
            fill_na=0.0
        )
        pitch_track = np.where(voiced_flag, f0, 0.0).astype(np.float32)
    except Exception as e:
        logger.warning(f"pyin failed ({e}), falling back to piptrack")
        pitches, magnitudes = librosa.piptrack(
            y=y, sr=cfg.sample_rate,
            n_fft=cfg.n_fft, hop_length=cfg.hop_length,
            fmin=60, fmax=450
        )
        T_pit = pitches.shape[1]
        pitch_track = np.zeros(T_pit, dtype=np.float32)
        for t in range(T_pit):
            idx = magnitudes[:, t].argmax()
            if magnitudes[idx, t] > 0.01:
                pitch_track[t] = pitches[idx, t]

    logger.info(f"Frame features: {feats.shape}, pitch voiced: {(pitch_track > 0).mean()*100:.1f}%")
    return feats.astype(np.float32), pitch_track.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 – Sliding CMVN on Frame Features
# ══════════════════════════════════════════════════════════════════════════════

def apply_cmvn(feats: np.ndarray, cfg: EngineConfig) -> np.ndarray:
    """
    Sliding-window CMVN: removes channel/microphone drift.
    feats: [D × T]
    """
    D, T = feats.shape
    win = max(1, int(cfg.cmvn_window_sec * cfg.sample_rate / cfg.hop_length))
    win = min(win, T)

    out = np.zeros_like(feats)
    for t in range(T):
        t0 = max(0, t - win // 2)
        t1 = min(T, t + win // 2 + 1)
        window = feats[:, t0:t1]
        mu = window.mean(axis=1)
        sigma = window.std(axis=1) + 1e-8
        out[:, t] = (feats[:, t] - mu) / sigma

    return out.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5a – Segment-Level ECAPA-TDNN Embeddings  [PRIMARY PATH]
# ══════════════════════════════════════════════════════════════════════════════

def extract_segment_embeddings_ecapa(
    y_raw: np.ndarray,
    vad_mask: np.ndarray,
    cfg: EngineConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute segment-level speaker embeddings using ECAPA-TDNN.

    Returns:
      E           : float32 ndarray [N_segments × embedding_dim]
      seg_centers : int ndarray [N_segments] — frame-index centre of each segment
    """
    classifier = _get_ecapa_classifier()
    if classifier is None:
        raise RuntimeError("ECAPA-TDNN model not available")

    sr = cfg.sample_rate

    win_samples = int(cfg.seg_window_sec * sr)
    shift_samples = int(cfg.seg_shift_sec * sr)
    shift_samples = max(1, shift_samples)

    win_frames = int(cfg.seg_window_sec * sr / cfg.hop_length)
    shift_frames = int(cfg.seg_shift_sec * sr / cfg.hop_length)
    shift_frames = max(1, shift_frames)

    T_samples = len(y_raw)
    T_frames = len(vad_mask)

    embeddings: List[np.ndarray] = []
    seg_centers: List[int] = []

    sample_start = 0
    frame_start = 0
    while sample_start + win_samples <= T_samples:
        sample_end = sample_start + win_samples
        frame_end = frame_start + win_frames

        vad_seg = vad_mask[frame_start:min(frame_end, T_frames)]
        if len(vad_seg) < win_frames:
            vad_seg = np.concatenate(
                [vad_seg, np.ones(win_frames - len(vad_seg), dtype=bool)]
            )
        voiced_ratio = vad_seg.mean()
        if voiced_ratio < cfg.seg_min_voiced_ratio:
            sample_start += shift_samples
            frame_start += shift_frames
            continue

        wav_chunk = y_raw[sample_start:sample_end]
        wav_tensor = torch.tensor(wav_chunk, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            emb_tensor = classifier.encode_batch(wav_tensor)
        emb = emb_tensor.squeeze().cpu().numpy()

        embeddings.append(emb.astype(np.float32))
        seg_centers.append(frame_start + win_frames // 2)

        sample_start += shift_samples
        frame_start += shift_frames

    if len(embeddings) == 0:
        logger.warning("ECAPA: no valid segments found — embedding entire signal as one segment")
        wav_tensor = torch.tensor(y_raw, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            emb_tensor = classifier.encode_batch(wav_tensor)
        emb = emb_tensor.squeeze().cpu().numpy()
        embeddings = [emb.astype(np.float32)]
        seg_centers = [T_frames // 2]

    E = np.array(embeddings, dtype=np.float32)
    logger.info(
        f"ECAPA segment embeddings: {E.shape[0]} segments × {E.shape[1]}-dim "
        f"(window={cfg.seg_window_sec}s, shift={cfg.seg_shift_sec}s)"
    )
    return E, np.array(seg_centers, dtype=int)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5b – Segment-Level MFCC Embeddings  [FALLBACK PATH]
# ══════════════════════════════════════════════════════════════════════════════

def extract_segment_embeddings(
    feats_cmvn: np.ndarray,
    pitch_track: np.ndarray,
    vad_mask: np.ndarray,
    rms: np.ndarray,
    cfg: EngineConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute segment-level speaker embeddings by aggregating frame statistics.
    [MFCC fallback — used when ECAPA is unavailable]

    Returns: embeddings [N_seg × D_emb], seg_centers [N_seg] (frame indices)
    """
    D, T = feats_cmvn.shape
    T_vad = min(len(vad_mask), T)
    T_rms = min(len(rms), T)

    win_f = int(cfg.seg_window_sec * cfg.sample_rate / cfg.hop_length)
    shift_f = int(cfg.seg_shift_sec * cfg.sample_rate / cfg.hop_length)
    shift_f = max(1, shift_f)

    embeddings = []
    seg_centers = []

    for start in range(0, T - win_f, shift_f):
        end = start + win_f

        vad_seg = vad_mask[start:min(end, T_vad)]
        if len(vad_seg) < win_f:
            vad_seg = np.concatenate([vad_seg, np.ones(win_f - len(vad_seg), dtype=bool)])

        voiced_ratio = vad_seg.mean()
        if voiced_ratio < cfg.seg_min_voiced_ratio:
            continue

        f_seg = feats_cmvn[:, start:end]
        r_seg = rms[start:min(end, T_rms)]
        if len(r_seg) < win_f:
            r_seg = np.concatenate([r_seg, np.ones(win_f - len(r_seg)) * r_seg.mean()])

        voiced_mask = vad_seg.astype(bool)
        if voiced_mask.sum() > 5:
            f_voiced = f_seg[:, voiced_mask]
            r_voiced = r_seg[voiced_mask]
        else:
            f_voiced = f_seg
            r_voiced = r_seg

        w = r_voiced / (r_voiced.sum() + 1e-10)
        f_mean = (f_voiced * w[None, :]).sum(axis=1)
        f_var = (f_voiced ** 2 * w[None, :]).sum(axis=1) - f_mean ** 2
        f_std = np.sqrt(np.maximum(f_var, 0))

        p_seg = pitch_track[start:end]
        p_voiced = p_seg[p_seg > 20]
        if len(p_voiced) > 3:
            p_mean = float(np.median(p_voiced))
            p_std = float(p_voiced.std())
            p_frac = float(len(p_voiced) / win_f)
        else:
            p_mean, p_std, p_frac = 0.0, 0.0, 0.0

        p_stats = np.array([p_mean / 500.0, p_std / 100.0, p_frac], dtype=np.float32)
        emb = np.concatenate([f_mean, f_std, p_stats])
        embeddings.append(emb)
        seg_centers.append(start + win_f // 2)

    if len(embeddings) == 0:
        f_mean = feats_cmvn.mean(axis=1)
        f_std = feats_cmvn.std(axis=1)
        embeddings = [np.concatenate([f_mean, f_std, [0., 0., 0.]])]
        seg_centers = [T // 2]

    E = np.array(embeddings, dtype=np.float32)
    logger.info(f"MFCC segment embeddings (fallback): {E.shape}")
    return E, np.array(seg_centers, dtype=int)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 – Rank-Adaptive SVD with Spectral Eigengap Speaker Detection
# ══════════════════════════════════════════════════════════════════════════════

def _check_single_speaker_coherence(E_norm: np.ndarray, threshold: float) -> bool:
    """
    >>> SPEAKER COUNT FIX
    Fast pre-check: if all segment embeddings are very similar to each other
    (mean pairwise cosine similarity above threshold), return True to short-circuit
    the full eigengap pipeline and immediately declare 1 speaker.

    This catches the common case of a monologue before any spectral computation.
    Mean cosine similarity is O(N²) but N is typically <500 segments so it's fast.
    """
    if E_norm.shape[0] < 2:
        return True
    # Cosine similarity matrix via dot product on L2-normalised vectors
    S = E_norm @ E_norm.T          # [N × N], diagonal = 1.0
    N = S.shape[0]
    # Extract upper triangle (exclude diagonal)
    upper = S[np.triu_indices(N, k=1)]
    mean_sim = float(upper.mean())
    logger.info(f"Coherence pre-check: mean pairwise cosine similarity = {mean_sim:.4f} "
                f"(threshold={threshold})")
    return mean_sim >= threshold


def _silhouette_validate_k(E_norm: np.ndarray, k: int, cfg: EngineConfig) -> int:
    """
    >>> SPEAKER COUNT FIX
    Validate a proposed k > 1 using silhouette score.  If the silhouette score
    for k clusters is below cfg.silhouette_reject_threshold, the data does not
    support k separate clusters and we return 1 instead.

    Also tries k-1 as a tiebreaker when k > 2: if silhouette(k-1) > silhouette(k),
    prefers the smaller count (Occam's razor for speakers).

    Returns: validated k (possibly reduced to 1 or k-1).
    """
    N = E_norm.shape[0]
    if N < 4 or k < 2:
        return k

    def _score(n_clusters: int) -> float:
        if n_clusters < 2 or n_clusters >= N:
            return -1.0
        try:
            agg = AgglomerativeClustering(
                n_clusters=n_clusters, metric='cosine', linkage='average'
            )
            labels = agg.fit_predict(E_norm)
            if len(np.unique(labels)) < 2:
                return -1.0
            return float(silhouette_score(E_norm, labels, metric='cosine'))
        except Exception:
            return -1.0

    score_k = _score(k)
    logger.info(f"Silhouette validation: k={k} → score={score_k:.4f} "
                f"(reject threshold={cfg.silhouette_reject_threshold})")

    # If silhouette is too low, the split is not meaningful
    if score_k < cfg.silhouette_reject_threshold:
        logger.info(f"  → Silhouette below threshold — rejecting k={k}, returning k=1")
        return 1

    # For k > 2, check if k-1 is better (prefer fewer speakers)
    if k > 2:
        score_km1 = _score(k - 1)
        logger.info(f"  Silhouette k-1={k-1} → score={score_km1:.4f}")
        if score_km1 > score_k:
            logger.info(f"  → k-1 scores better, preferring k={k-1}")
            return k - 1

    return k


def estimate_n_speakers_eigengap(E_norm: np.ndarray, cfg: EngineConfig) -> int:
    """
    Estimate number of speakers using the SPECTRAL EIGENGAP heuristic on a
    KNN-graph normalised Laplacian.

    For k speakers the normalised Laplacian has k eigenvalues near 0; the gap
    between eigenvalue[k] and eigenvalue[k+1] is the largest.  The weighted
    gap (penalising higher k slightly) selects the speaker count.
    """
    N = E_norm.shape[0]
    if N < 2:
        return 1

    n_neighbors = min(cfg.knn_neighbors, N - 1)
    try:
        A = kneighbors_graph(
            E_norm,
            n_neighbors=n_neighbors,
            metric='cosine',
            mode='connectivity',
            include_self=False
        )
        A_sym = (A + A.T)
        A_dense = np.array(A_sym.todense(), dtype=float)
        A_dense = np.clip(A_dense, 0, 1)
        np.fill_diagonal(A_dense, 0.0)

        d = A_dense.sum(axis=1)
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
        D_inv_sqrt = np.diag(d_inv_sqrt)
        L_norm = np.eye(N) - D_inv_sqrt @ A_dense @ D_inv_sqrt

        eigenvalues = np.sort(np.linalg.eigvalsh(L_norm))
        eigenvalues = np.maximum(eigenvalues, 0)

    except Exception as e:
        logger.warning(f"KNN graph eigengap failed ({e}), falling back to dense similarity")
        S = E_norm @ E_norm.T
        S = np.clip(S, -1.0, 1.0)
        np.fill_diagonal(S, 1.0)
        eigenvalues = np.sort(np.linalg.eigvalsh(S))[::-1]
        eigenvalues = np.maximum(eigenvalues, 0)

    max_k = min(cfg.max_speakers, N - 1, 12)
    gaps = eigenvalues[1:max_k + 1] - eigenvalues[:max_k]

    if len(gaps) == 0:
        return 1

    # Slight penalty for higher k (prefer fewer speakers when gaps are similar)
    penalty = np.array([1.0 / (1 + 0.1 * i) for i in range(len(gaps))])
    weighted_gaps = gaps * penalty

    k_eigengap = int(np.argmax(weighted_gaps)) + 1
    k_eigengap = max(cfg.min_speakers, min(cfg.max_speakers, k_eigengap))

    logger.info(f"Eigengap speaker estimate (KNN graph): {k_eigengap}")
    logger.info(f"  Bottom eigenvalues: {np.round(eigenvalues[:8], 4)}")
    logger.info(f"  Gaps: {np.round(gaps[:8], 4)}")
    return k_eigengap


def estimate_n_speakers_dendrogram(E_norm: np.ndarray, cfg: EngineConfig) -> int:
    """
    Estimate number of speakers from Ward linkage dendrogram.

    >>> SPEAKER COUNT FIX — rewritten heuristic
    The original acceleration-based approach was unreliable for the single-speaker
    case because any set of points has a "last big merge" that can be
    misidentified as an inter-cluster gap.

    New approach: compare consecutive merge heights to the GLOBAL height scale.
    A significant inter-cluster gap is one where the height jump exceeds
    `gap_ratio_threshold × max_height`.  Count how many such jumps exist
    from the top of the dendrogram downwards → that many real clusters.
    If no significant gap is found, return 1.
    """
    N = E_norm.shape[0]
    if N < 2:
        return 1

    try:
        Z = linkage(E_norm, method='ward')
        heights = Z[:, 2]
        sorted_h = np.sort(heights)   # ascending: last entry = final merge

        if len(sorted_h) < 2:
            return min(N, 2)

        max_h = sorted_h[-1]
        if max_h < 1e-10:
            return 1

        # Gaps between consecutive merge heights, normalised by max height
        gaps = np.diff(sorted_h)           # len = N-2
        norm_gaps = gaps / max_h           # in [0, 1]

        # >>> SPEAKER COUNT FIX: Use a relative threshold rather than acceleration.
        # A gap that is >= gap_ratio_threshold of the full height range indicates
        # a real cluster boundary.  We scan from the TOP (largest heights = last
        # merges = inter-cluster joins) downwards.
        gap_ratio_threshold = 0.25         # conservative: gap must be ≥25% of max height

        # Only look at the top portion of merges (last 50%) to avoid noise from
        # within-cluster micro-merges at the bottom
        top_start = max(0, int(len(norm_gaps) * 0.50))
        top_gaps = norm_gaps[top_start:]   # only upper half of dendrogram

        # Count significant gaps from the top
        sig = top_gaps >= gap_ratio_threshold
        k_dendro = int(sig.sum()) + 1      # each sig gap separates one more cluster

        k_dendro = max(cfg.min_speakers, min(cfg.max_speakers, k_dendro))
        logger.info(f"Dendrogram speaker estimate (gap_ratio={gap_ratio_threshold}): {k_dendro} "
                    f"(sig_gaps={sig.sum()}, max_h={max_h:.4f})")
        return k_dendro

    except Exception as e:
        logger.warning(f"Dendrogram estimation failed: {e}")
        return 1   # >>> SPEAKER COUNT FIX: default to 1, not 2


def rank_adaptive_svd_and_estimate(
    E: np.ndarray,
    cfg: EngineConfig,
    user_hint: Optional[int] = None
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Main speaker estimation function combining:
      1. StandardScaler normalisation of segment embeddings
      2. SVD for dimensionality reduction to speaker subspace
      3. Coherence pre-check for fast single-speaker detection      # >>> SPEAKER COUNT FIX
      4. KNN-graph eigengap heuristic for speaker count
      5. Dendrogram heuristic (secondary, now with ratio-based gaps) # >>> SPEAKER COUNT FIX
      6. Silhouette validation to reject spurious multi-speaker splits # >>> SPEAKER COUNT FIX
      7. Eigengap-weighted fusion                                    # >>> SPEAKER COUNT FIX

    >>> SPEAKER COUNT FIX — fusion change
    The original median([eigengap, dendrogram]) is broken because
    median([1, 2]) = 1.5 → round → 2, losing the eigengap's correct answer.

    New fusion strategy:
      a) If coherence pre-check says 1 speaker: return 1 immediately.
      b) eigengap gets 2× votes; dendrogram gets 1× vote.
         This means for [1, 1, 2] → median = 1 (correct).
         For [2, 2, 2] → 2, for [2, 2, 3] → 2, for [3, 3, 2] → 3.
      c) Silhouette validates the fused result: if score < threshold → 1.
      d) User hint (if given) replaces the estimate entirely.

    Returns: E_proj [N × k], n_speakers, singular_values, k_eigengap, k_dendro
    """
    N, D = E.shape

    if N < 2:
        return E, 1, np.array([1.0]), 1, 1

    # StandardScaler applied here — required for SVD compatibility
    scaler = StandardScaler()
    E_std = scaler.fit_transform(E)

    # SVD: E_std = U @ diag(s) @ Vt
    U, s, Vt = scipy_svd(E_std, full_matrices=False)
    logger.info(f"SVD singular values (top 10): {np.round(s[:10], 4)}")

    n_proj = min(cfg.svd_n_proj_dims, N - 1, len(s))
    E_proj = U[:, :n_proj] * s[:n_proj]

    # L2 normalisation after SVD projection — required for cosine distance operations
    E_proj_norm = normalize(E_proj, norm='l2')

    # >>> SPEAKER COUNT FIX: Fast coherence pre-check before expensive eigengap
    if _check_single_speaker_coherence(E_proj_norm, cfg.single_speaker_coherence_threshold):
        logger.info("Coherence pre-check: single speaker confirmed — skipping eigengap")
        return E_proj_norm, 1, s, 1, 1

    # Eigengap estimate (theoretically grounded — primary signal)
    k_eigengap = estimate_n_speakers_eigengap(E_proj_norm, cfg)

    # Dendrogram estimate (secondary, used to break ties)
    k_dendro = estimate_n_speakers_dendrogram(E_proj_norm, cfg)

    # >>> SPEAKER COUNT FIX: Eigengap-weighted fusion
    # eigengap gets 2 votes, dendrogram gets 1 vote.
    # median([k_eigengap, k_eigengap, k_dendro]) avoids the 1.5-rounding bug.
    estimates = [k_eigengap, k_eigengap, k_dendro]
    k_fused = int(np.round(np.median(estimates)))
    logger.info(f"Speaker count fusion: eigengap={k_eigengap} (×2), dendrogram={k_dendro} "
                f"→ fused={k_fused}")

    # >>> SPEAKER COUNT FIX: User hint overrides the estimate entirely when provided.
    # (Previously mixed into the median which could still be overridden back.)
    if user_hint is not None and cfg.min_speakers <= user_hint <= cfg.max_speakers:
        logger.info(f"User hint {user_hint} overrides auto-estimate {k_fused}")
        k_fused = user_hint
    else:
        # >>> SPEAKER COUNT FIX: Silhouette validation — rejects weak multi-speaker splits
        k_fused = _silhouette_validate_k(E_proj_norm, k_fused, cfg)

    k_final = max(cfg.min_speakers, min(cfg.max_speakers, k_fused))
    logger.info(f"FINAL speaker count: {k_final}")
    return E_proj_norm, k_final, s, k_eigengap, k_dendro


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 – Kalman Filter for Speaker Tracking in SVD Space
# ══════════════════════════════════════════════════════════════════════════════

class KalmanSpeakerTracker:
    """
    Linear Kalman filter in the SVD embedding space.
    Smooths noisy segment-to-speaker assignments over time.
    """

    def __init__(self, dim: int, cfg: EngineConfig):
        self.d = dim
        self.F = np.eye(dim)
        self.H = np.eye(dim)
        self.Q = cfg.kalman_process_noise * np.eye(dim)
        self.R = cfg.kalman_obs_noise * np.eye(dim)
        self.x = None
        self.P = None
        self.cfg = cfg

    def initialise(self, obs: np.ndarray):
        self.x = obs.copy()
        self.P = np.eye(self.d) * self.cfg.kalman_obs_noise * 2.0

    def predict(self):
        x_pred = self.F @ self.x
        P_pred = self.F @ self.P @ self.F.T + self.Q
        return x_pred, P_pred

    def update(self, obs: np.ndarray) -> Tuple[np.ndarray, float]:
        x_pred, P_pred = self.predict()
        innov = obs - self.H @ x_pred
        S = self.H @ P_pred @ self.H.T + self.R

        try:
            S_inv = np.linalg.inv(S)
            maha2 = float(innov @ S_inv @ innov)
        except np.linalg.LinAlgError:
            maha2 = np.inf

        if np.isfinite(maha2):
            K = P_pred @ self.H.T @ S_inv
            self.x = x_pred + K @ innov
            self.P = (np.eye(self.d) - K @ self.H) @ P_pred
        else:
            self.x = x_pred
            self.P = P_pred

        return self.x.copy(), maha2


def kalman_smooth_segments(
    E_proj_norm: np.ndarray,
    n_speakers: int,
    initial_labels: np.ndarray,
    cfg: EngineConfig
) -> np.ndarray:
    """
    Run per-speaker Kalman filters over the ordered segment embeddings.
    Returns smoothed embeddings [N × d].
    """
    if not cfg.kalman_enabled:
        logger.info("Kalman smoothing DISABLED (cfg.kalman_enabled=False) — using raw embeddings")
        return E_proj_norm.copy()

    N, d = E_proj_norm.shape
    trackers = [KalmanSpeakerTracker(d, cfg) for _ in range(n_speakers)]

    for spk in range(n_speakers):
        idx = np.where(initial_labels == spk)[0]
        if len(idx) > 0:
            centroid = E_proj_norm[idx].mean(axis=0)
            centroid = centroid / (np.linalg.norm(centroid) + 1e-10)
            trackers[spk].initialise(centroid)
        else:
            trackers[spk].initialise(np.zeros(d))

    smoothed = np.zeros_like(E_proj_norm)
    for t in range(N):
        obs = E_proj_norm[t]
        spk = int(initial_labels[t]) if t < len(initial_labels) else 0
        spk = min(spk, n_speakers - 1)
        state, maha2 = trackers[spk].update(obs)
        if maha2 < cfg.kalman_innovation_gate:
            smoothed[t] = state / (np.linalg.norm(state) + 1e-10)
        else:
            smoothed[t] = obs

    logger.info(f"Kalman smoothing: {N} segments, {n_speakers} trackers")
    return smoothed


# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 – Hierarchical Clustering
# ══════════════════════════════════════════════════════════════════════════════

def cluster_segments(E_proj_norm: np.ndarray, n_speakers: int) -> np.ndarray:
    """
    Cluster segment embeddings into n_speakers groups using cosine/average
    AgglomerativeClustering (with Ward + Spectral fallbacks).
    """
    N = E_proj_norm.shape[0]
    if N < 2:
        return np.zeros(N, dtype=int)

    if n_speakers == 1:
        return np.zeros(N, dtype=int)

    n_speakers = min(n_speakers, N)

    try:
        agg = AgglomerativeClustering(
            n_clusters=n_speakers,
            metric='cosine',
            linkage='average'
        )
        labels = agg.fit_predict(E_proj_norm)
    except Exception as e:
        logger.warning(f"Cosine agglomerative clustering failed ({e}), falling back to Ward")
        try:
            Z = linkage(E_proj_norm, method='ward')
            labels = fcluster(Z, t=n_speakers, criterion='maxclust') - 1
        except Exception as e2:
            logger.warning(f"Ward clustering also failed ({e2}), falling back to spectral")
            try:
                sc = SpectralClustering(n_clusters=n_speakers, affinity='cosine',
                                         n_init=5, random_state=42)
                labels = sc.fit_predict(E_proj_norm)
            except Exception:
                labels = np.zeros(N, dtype=int)

    logger.info(f"Clustering: {np.bincount(labels.astype(int))} segments per speaker")
    return labels.astype(int)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 – Propagate Segment Labels to Frame Timeline
# ══════════════════════════════════════════════════════════════════════════════

def propagate_labels_to_frames(
    seg_labels: np.ndarray,
    seg_centers: np.ndarray,
    T_frames: int,
    cfg: EngineConfig
) -> np.ndarray:
    """
    Map segment-level labels back to frame-level timeline using
    nearest-neighbour propagation followed by median smoothing.
    """
    labels_frame = np.zeros(T_frames, dtype=int)

    for t in range(T_frames):
        distances = np.abs(seg_centers - t)
        nearest = int(np.argmin(distances))
        labels_frame[t] = seg_labels[nearest]

    kernel = max(3, int(0.3 * cfg.sample_rate / cfg.hop_length) | 1)
    labels_smooth = medfilt(labels_frame.astype(float), kernel_size=kernel).astype(int)

    min_frames = max(1, int(cfg.segment_min_sec * cfg.sample_rate / cfg.hop_length))
    labels_smooth = _merge_short_label_segments(labels_smooth, min_frames)

    logger.info(f"Frame labels: {np.bincount(labels_smooth)}")
    return labels_smooth


def _merge_short_label_segments(labels: np.ndarray, min_len: int) -> np.ndarray:
    result = labels.copy()
    i = 0
    while i < len(labels):
        lbl = labels[i]
        j = i
        while j < len(labels) and labels[j] == lbl:
            j += 1
        length = j - i
        if length < min_len and i > 0:
            result[i:j] = result[i - 1]
        i = j
    return result


# ══════════════════════════════════════════════════════════════════════════════
# STEP 10 – NMF-Based Separation Masks
# ══════════════════════════════════════════════════════════════════════════════

def nmf_svd_warmstart(S_mel: np.ndarray, cfg: EngineConfig) -> Tuple[np.ndarray, np.ndarray]:
    """NMF with SVD warm-start for fast convergence and good local minima."""
    eps = 1e-10
    V = np.maximum(S_mel, 0)
    n, T = V.shape
    r = cfg.nmf_components

    U, s, Vt = scipy_svd(V, full_matrices=False)
    r_init = min(r, len(s))
    W = np.abs(U[:, :r_init])
    H = np.abs(np.diag(s[:r_init]) @ Vt[:r_init, :])
    if r_init < r:
        extra_w = np.abs(np.random.randn(n, r - r_init)) * 0.01
        extra_h = np.abs(np.random.randn(r - r_init, T)) * 0.01
        W = np.hstack([W, extra_w])
        H = np.vstack([H, extra_h])

    W = np.maximum(W, eps)
    H = np.maximum(H, eps)

    for _ in range(cfg.nmf_max_iter):
        H *= (W.T @ V) / (W.T @ W @ H + cfg.nmf_alpha + eps)
        H = np.maximum(H, eps)
        W *= (V @ H.T) / (W @ H @ H.T + eps)
        W = np.maximum(W, eps)
        scale = np.maximum(W.max(axis=0), eps)
        W /= scale
        H *= scale[:, None]

    return W, H


# ══════════════════════════════════════════════════════════════════════════════
# STEP 11 – Wiener Source Separation
# ══════════════════════════════════════════════════════════════════════════════

def separate_speakers(
    y: np.ndarray,
    labels_frame: np.ndarray,
    n_speakers: int,
    cfg: EngineConfig
) -> List[np.ndarray]:
    """
    Per-speaker audio extraction using Wiener masking on STFT.
    """
    eps = 1e-10

    S_stft = librosa.stft(y, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
                           window="hann", center=True)
    S_mag = np.abs(S_stft)
    F, T_stft = S_mag.shape

    mel_basis = librosa.filters.mel(
        sr=cfg.sample_rate, n_fft=cfg.n_fft,
        n_mels=cfg.n_mels, fmin=cfg.fmin, fmax=cfg.fmax
    )
    S_mel = mel_basis @ S_mag
    S_mel_log = np.log1p(S_mel * 1e4)

    W_nmf, H_nmf = nmf_svd_warmstart(S_mel_log, cfg)

    n_lbl = min(len(labels_frame), T_stft)
    lbl = labels_frame[:n_lbl]

    mel_pinv = np.linalg.pinv(mel_basis)
    S_full_mel = W_nmf @ H_nmf
    S_full_stft = np.maximum(mel_pinv @ S_full_mel, eps)

    speaker_waves = []
    for spk in range(n_speakers):
        spk_mask = (lbl == spk).astype(float)
        spk_frac = spk_mask.mean()

        if spk_frac < 1e-4:
            speaker_waves.append(np.zeros(len(y), dtype=np.float32))
            logger.warning(f"Speaker {spk+1}: no frames → silence")
            continue

        H_spk = H_nmf[:, :n_lbl] * spk_mask[None, :]
        S_spk_mel = W_nmf @ H_spk
        S_spk_stft = np.maximum(mel_pinv @ S_spk_mel, eps)

        ratio = (S_spk_stft ** cfg.wiener_beta /
                 (S_full_stft[:, :n_lbl] ** cfg.wiener_beta + eps))
        ratio = np.clip(ratio, cfg.wiener_floor, 1.0)

        stft_masked = S_stft[:, :n_lbl] * ratio
        wave = librosa.istft(
            stft_masked, hop_length=cfg.hop_length,
            n_fft=cfg.n_fft, window="hann", center=True,
            length=len(y)
        )

        peak = np.abs(wave).max()
        if peak > 1e-8:
            wave = wave / peak * 0.9

        speaker_waves.append(wave.astype(np.float32))
        logger.info(f"  Speaker {spk+1}: {spk_frac*100:.1f}% of frames")

    return speaker_waves


# ══════════════════════════════════════════════════════════════════════════════
# STEP 12 – Export
# ══════════════════════════════════════════════════════════════════════════════

def export_speaker_audio(
    waves: List[np.ndarray],
    out_dir: str,
    cfg: EngineConfig,
    job_id: str
) -> List[Dict]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = []

    for i, wave in enumerate(waves):
        spk_label = f"speaker_{i+1:02d}"
        wav_file = out_path / f"{job_id}_{spk_label}.wav"
        mp3_file = out_path / f"{job_id}_{spk_label}.mp3"

        sf.write(str(wav_file), wave, cfg.sample_rate, subtype="PCM_16")

        mp3_ok = False
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(wav_file),
                 "-ar", str(cfg.sample_rate), "-ab", "192k", str(mp3_file)],
                capture_output=True, check=True, timeout=60
            )
            mp3_ok = mp3_file.exists()
        except Exception as e:
            logger.warning(f"MP3 conversion failed: {e}")

        results.append({
            "speaker": i + 1,
            "label": f"Speaker {i+1}",
            "duration_sec": round(len(wave) / cfg.sample_rate, 2),
            "wav": str(wav_file) if wav_file.exists() else None,
            "mp3": str(mp3_file) if mp3_ok else None,
        })

    return results


# ══════════════════════════════════════════════════════════════════════════════
# Result
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class DiarizationResult:
    job_id: str
    n_speakers: int
    total_duration_sec: float
    speakers: List[Dict]
    singular_values: List[float]
    processing_time_sec: float
    pipeline_log: List[str] = field(default_factory=list)
    vad_speech_ratio: float = 0.0
    eigengap_estimate: int = 0
    dendrogram_estimate: int = 0
    embedding_backend: str = "unknown"
    # ── NEW ─────────────────────────────────────────────────────────────────
    noise_reduction_applied: bool = False
    transcript: Optional[Dict] = None   # keys: turns, text, rttm, srt, n_turns


# ══════════════════════════════════════════════════════════════════════════════
# Master Pipeline
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(
    audio_path: str,
    out_dir: str,
    job_id: str,
    cfg: Optional[EngineConfig] = None,
    user_speaker_hint: Optional[int] = None,
    enable_noise_reduction: bool = True,
    noise_cfg: Optional["NoiseConfig"] = None,
    speaker_names: Optional[Dict[int, str]] = None,
) -> DiarizationResult:

    if cfg is None:
        cfg = EngineConfig()

    t0 = time.time()
    log = []
    noise_reduction_applied = False

    def step(msg: str):
        logger.info(msg)
        log.append(msg)

    # ── 0. Noise Reduction (NEW) ──────────────────────────────────────────
    if enable_noise_reduction and _NOISE_REDUCTION_AVAILABLE:
        step("▶ [0/12] Noise reduction (energy-gate + spectral subtraction)")
        try:
            _nr_cfg = noise_cfg or NoiseConfig(sample_rate=cfg.sample_rate)
            import librosa as _librosa
            y_noisy, _sr = _librosa.load(audio_path, sr=cfg.sample_rate, mono=True)
            y_noisy = y_noisy.astype("float32")
            y_denoised = denoise_audio(y_noisy, sample_rate=cfg.sample_rate, cfg=_nr_cfg)
            # Save denoised to a temp file and use that as the audio source
            import soundfile as _sf
            from pathlib import Path as _Path
            _nr_path = str(_Path(out_dir).parent / f"{job_id}_denoised.wav")
            _Path(out_dir).mkdir(parents=True, exist_ok=True)
            _sf.write(_nr_path, y_denoised, cfg.sample_rate, subtype="PCM_16")
            audio_path = _nr_path
            noise_reduction_applied = True
            step("   → Noise reduction complete; using denoised audio for diarization")
        except Exception as _nr_err:
            step(f"   ⚠ Noise reduction failed ({_nr_err}); continuing with original audio")
    elif enable_noise_reduction and not _NOISE_REDUCTION_AVAILABLE:
        step("   ⚠ [0/12] noise_reduction.py not available — skipping")

    # ── 1. Load ────────────────────────────────────────────────────────────
    step("▶ [1/12] Loading & pre-processing audio")
    y_raw, y_proc = load_and_preprocess_audio(audio_path, cfg)
    total_dur = len(y_raw) / cfg.sample_rate

    # ── 2. VAD ────────────────────────────────────────────────────────────
    step("▶ [2/12] Voice Activity Detection (multi-feature)")
    vad_mask = compute_vad_mask(y_proc, cfg)
    speech_ratio = vad_mask.mean()
    step(f"   → {speech_ratio*100:.1f}% voiced frames")

    # ── 3–4. Frame features + CMVN  (only needed for MFCC fallback) ───────
    _feats_cmvn = None
    _pitch_track = None
    _rms = None

    def _ensure_mfcc_features():
        nonlocal _feats_cmvn, _pitch_track, _rms
        if _feats_cmvn is not None:
            return
        step("▶ [3/12] Extracting MFCC+Δ+ΔΔ + spectral features + pyin pitch (fallback)")
        feats_raw, pt = extract_frame_features(y_proc, cfg)
        step("▶ [4/12] Sliding CMVN channel normalisation (fallback)")
        _feats_cmvn = apply_cmvn(feats_raw, cfg)
        _pitch_track = pt
        _rms = librosa.feature.rms(y=y_raw, frame_length=cfg.n_fft,
                                    hop_length=cfg.hop_length)[0]

    # ── 5. RMS (always needed for Wiener separation later) ────────────────
    rms = librosa.feature.rms(y=y_raw, frame_length=cfg.n_fft,
                               hop_length=cfg.hop_length)[0]

    # ── 6. Segment embeddings ─────────────────────────────────────────────
    embedding_backend = "ecapa"
    try:
        step("▶ [5/12] Computing ECAPA-TDNN segment embeddings (0.8s window)")
        E, seg_centers = extract_segment_embeddings_ecapa(y_raw, vad_mask, cfg)
        step(f"   → {len(E)} segments × {E.shape[1]}-dim ECAPA embeddings")
    except Exception as ecapa_err:
        logger.warning(
            f"ECAPA embedding failed ({ecapa_err}). "
            "Falling back to MFCC+pitch segment embeddings."
        )
        embedding_backend = "mfcc_fallback"
        _ensure_mfcc_features()
        step("▶ [5/12] Computing MFCC segment embeddings (fallback, 0.8s window)")
        E, seg_centers = extract_segment_embeddings(
            _feats_cmvn, _pitch_track, vad_mask, rms, cfg
        )
        step(f"   → {len(E)} segments × {E.shape[1]}-dim MFCC embeddings (fallback)")

    T = len(rms)

    # ── 7. SVD + Speaker Count ────────────────────────────────────────────
    step("▶ [6/12] Rank-adaptive SVD + speaker count estimation")
    E_proj, n_speakers, singular_values, k_eigengap, k_dendro = rank_adaptive_svd_and_estimate(
        E, cfg, user_hint=user_speaker_hint
    )
    step(f"   → Detected {n_speakers} speaker(s) "
         f"(eigengap={k_eigengap}, dendrogram={k_dendro})")

    # ── 8. Initial clustering ─────────────────────────────────────────────
    step("▶ [7/12] Cosine agglomerative clustering on SVD subspace")
    labels_init = cluster_segments(E_proj, n_speakers)

    # ── 9. Kalman smoothing ───────────────────────────────────────────────
    kalman_status = "enabled" if cfg.kalman_enabled else "DISABLED"
    step(f"▶ [8/12] Kalman filter temporal tracking ({kalman_status})")
    E_smooth = kalman_smooth_segments(E_proj, n_speakers, labels_init, cfg)

    # ── 10. Re-cluster on smoothed embeddings ─────────────────────────────
    step("▶ [9/12] Re-clustering on Kalman-smoothed embeddings")
    labels_final = cluster_segments(E_smooth, n_speakers)

    # ── 11. Propagate to frames ───────────────────────────────────────────
    step("▶ [10/12] Propagating segment labels to full frame timeline")
    labels_frame = propagate_labels_to_frames(
        labels_final, seg_centers, T, cfg
    )

    # ── 12. Separation ────────────────────────────────────────────────────
    step("▶ [11/12] Wiener source separation (NMF + SVD warm-start)")
    waves = separate_speakers(y_raw, labels_frame, n_speakers, cfg)

    # ── Export ────────────────────────────────────────────────────────────
    step("▶ [12/12] Exporting WAV + MP3")
    speakers = export_speaker_audio(waves, out_dir, cfg, job_id)

    # ── Transcript (NEW) ──────────────────────────────────────────────────
    transcript = None
    if _TRANSCRIPT_AVAILABLE:
        try:
            step("▶ [+] Building speaker-labelled transcript")
            transcript = transcript_from_labels(
                labels_frame,
                sample_rate=cfg.sample_rate,
                hop_length=cfg.hop_length,
                speaker_names=speaker_names,
                timestamp_format="ms",
                include_timestamps=True,
            )
            step(f"   → {transcript['n_turns']} turns detected")
            # Save transcript files alongside audio
            from pathlib import Path as _Path
            _out = _Path(out_dir)
            _out.mkdir(parents=True, exist_ok=True)
            (_out / f"{job_id}_transcript.txt").write_text(transcript["text"], encoding="utf-8")
            (_out / f"{job_id}_transcript.srt").write_text(transcript["srt"],  encoding="utf-8")
            (_out / f"{job_id}_transcript.rttm").write_text(transcript["rttm"], encoding="utf-8")
            step("   → Saved transcript.txt / .srt / .rttm")
        except Exception as _tr_err:
            step(f"   ⚠ Transcript generation failed ({_tr_err})")

    elapsed = round(time.time() - t0, 2)
    step(
        f"✓ Pipeline complete in {elapsed}s — {n_speakers} speaker(s) detected "
        f"[embedding backend: {embedding_backend}]"
    )

    return DiarizationResult(
        job_id=job_id,
        n_speakers=n_speakers,
        total_duration_sec=round(total_dur, 2),
        speakers=speakers,
        singular_values=[round(float(sv), 5) for sv in singular_values[:10]],
        processing_time_sec=elapsed,
        pipeline_log=log,
        vad_speech_ratio=round(float(speech_ratio), 3),
        eigengap_estimate=k_eigengap,
        dendrogram_estimate=k_dendro,
        embedding_backend=embedding_backend,
        noise_reduction_applied=noise_reduction_applied,
        transcript=transcript,
    )