"""
noise_reduction.py — Standalone Noise Reduction Service
=========================================================
Two complementary strategies applied in sequence:

  1. ENERGY-GATE SUPPRESSION
     Frames whose RMS energy falls below an adaptive threshold (derived from a
     percentile of the signal's own energy distribution) are zeroed out.
     This removes silence-region noise bursts cleanly.

  2. SPECTRAL SUBTRACTION
     Estimate the noise power spectrum from the "quiet" frames identified by
     the energy gate.  Subtract a scaled version of this estimate from every
     STFT frame, then reconstruct via iSTFT + original phase.
     β-order spectral subtraction with a spectral floor prevents musical noise.

USAGE — as a standalone service:
    from noise_reduction import denoise_audio, NoiseConfig
    y_clean = denoise_audio(y_noisy, sample_rate=16000)

USAGE — via CLI:
    python noise_reduction.py input.wav output.wav [--energy-percentile 20]

INTEGRATION with diarization_engine:
    Call denoise_audio() on y_raw BEFORE passing to run_pipeline().
    The engine's own VAD step will then see a cleaner signal.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import librosa
import soundfile as sf
from scipy.signal import medfilt

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class NoiseConfig:
    sample_rate: int = 16_000

    # ── Energy-gate ─────────────────────────────────────────────────────────
    # Frames below this RMS percentile of the whole signal are considered noise.
    # Raise to gate more aggressively; lower to preserve quiet speech.
    energy_percentile: float = 20.0

    # Dilation: extend "speech" decision by ± this many frames to avoid clipping
    # the onset/offset of syllables.
    gate_context_frames: int = 10

    # After gating, blend suppressed frames rather than hard-zero them.
    # 0.0 = hard gate (silence); 1.0 = no gating.  0.05 leaves a whisper.
    gate_residual: float = 0.05

    # ── Spectral subtraction ─────────────────────────────────────────────────
    n_fft: int = 512
    hop_length: int = 160           # 10 ms at 16 kHz

    # β exponent for spectral subtraction: 1 = magnitude, 2 = power.
    # Power (2) removes more noise; magnitude (1) sounds more natural.
    ss_beta: float = 1.5

    # Over-subtraction factor α: larger → more noise removed but more distortion.
    ss_alpha: float = 2.0

    # Spectral floor: fraction of noise estimate kept to prevent zeros.
    ss_floor: float = 0.002

    # Median smoothing kernel applied to estimated noise spectrum (in bins).
    # Reduces spectral spikes in the noise estimate.
    noise_smooth_bins: int = 5

    # Minimum fraction of frames used to estimate noise.
    # Prevents the edge case where almost everything is "speech".
    min_noise_frame_fraction: float = 0.05

    # Temporal smoothing on the gain function (frames).
    gain_smooth_frames: int = 3


# ══════════════════════════════════════════════════════════════════════════════
# Core denoising
# ══════════════════════════════════════════════════════════════════════════════

def _energy_gate_mask(
    y: np.ndarray,
    cfg: NoiseConfig,
) -> np.ndarray:
    """
    Return a boolean mask [T] where True = speech frame (keep).

    Frames below the cfg.energy_percentile of all RMS values are flagged as
    noise.  Context dilation prevents cutting the edges of words.
    """
    rms = librosa.feature.rms(
        y=y,
        frame_length=cfg.n_fft,
        hop_length=cfg.hop_length,
    )[0]  # [T]

    threshold = np.percentile(rms, cfg.energy_percentile)
    speech = rms >= threshold

    # Context dilation
    dilated = speech.copy()
    ctx = cfg.gate_context_frames
    for shift in range(1, ctx + 1):
        dilated[shift:] |= speech[:-shift]
        dilated[:-shift] |= speech[shift:]

    speech_frac = dilated.mean()
    logger.info(
        f"[NR] Energy gate: threshold={threshold:.5f}, "
        f"{speech_frac * 100:.1f}% frames kept as speech"
    )
    return dilated  # [T]  True = speech


def _estimate_noise_spectrum(
    S_mag: np.ndarray,
    speech_mask: np.ndarray,
    cfg: NoiseConfig,
) -> np.ndarray:
    """
    Estimate the noise power spectrum from STFT frames identified as noise.

    S_mag : [F × T]  magnitude spectrogram
    speech_mask : [T]  True = speech frame

    Returns noise_spectrum : [F]  estimated noise magnitude per frequency bin.
    """
    T = S_mag.shape[1]
    mask_len = min(len(speech_mask), T)
    noise_mask = ~speech_mask[:mask_len]

    # Ensure we have enough noise frames; if not, use the quietest frames
    min_frames = max(1, int(cfg.min_noise_frame_fraction * T))
    if noise_mask.sum() < min_frames:
        logger.warning(
            f"[NR] Too few noise frames ({noise_mask.sum()}/{T}); "
            "using bottom energy-percentile frames instead."
        )
        # Use quietest frames regardless of mask
        rms_approx = S_mag.mean(axis=0)[:mask_len]
        idx = np.argsort(rms_approx)[:min_frames]
        noise_frames = S_mag[:, idx]
    else:
        noise_frames = S_mag[:, :mask_len][:, noise_mask]

    noise_spectrum = noise_frames.mean(axis=1)  # [F]

    # Smooth across frequency to reduce spectral spikes
    if cfg.noise_smooth_bins > 1:
        kernel = cfg.noise_smooth_bins if cfg.noise_smooth_bins % 2 == 1 else cfg.noise_smooth_bins + 1
        noise_spectrum = medfilt(noise_spectrum, kernel_size=kernel)

    logger.info(
        f"[NR] Noise spectrum estimated from {noise_mask.sum() if noise_mask.sum() >= min_frames else min_frames} "
        f"frames; mean magnitude={noise_spectrum.mean():.5f}"
    )
    return noise_spectrum.astype(np.float32)


def _spectral_subtract(
    S_stft: np.ndarray,
    noise_spectrum: np.ndarray,
    cfg: NoiseConfig,
) -> np.ndarray:
    """
    Apply β-order spectral subtraction to STFT array.

    S_stft       : [F × T]  complex STFT
    noise_spectrum: [F]     estimated noise magnitude

    Returns denoised complex STFT [F × T].
    """
    S_mag = np.abs(S_stft)           # [F × T]
    S_phase = np.angle(S_stft)       # [F × T]

    β = cfg.ss_beta
    α = cfg.ss_alpha
    floor = cfg.ss_floor

    # β-order subtraction: |Y|^β − α|N|^β, clipped to floor * |N|^β
    S_β = S_mag ** β
    N_β = (noise_spectrum ** β)[:, np.newaxis]  # broadcast over T

    G_β = S_β - α * N_β
    G_floor = floor * N_β
    G_β_clean = np.maximum(G_β, G_floor)

    S_mag_clean = G_β_clean ** (1.0 / β)

    # Temporal smoothing of gain to suppress musical noise
    if cfg.gain_smooth_frames > 1:
        gain = S_mag_clean / (S_mag + 1e-10)     # [F × T]
        kernel = cfg.gain_smooth_frames if cfg.gain_smooth_frames % 2 == 1 else cfg.gain_smooth_frames + 1
        gain_smooth = np.apply_along_axis(
            lambda row: medfilt(row, kernel_size=kernel), axis=1, arr=gain
        )
        S_mag_clean = S_mag * np.maximum(gain_smooth, floor)

    # Reconstruct with original phase
    S_clean = S_mag_clean * np.exp(1j * S_phase)
    return S_clean.astype(np.complex64)


def _apply_energy_gate(
    y: np.ndarray,
    speech_mask: np.ndarray,
    cfg: NoiseConfig,
) -> np.ndarray:
    """
    Zero (or attenuate) sample regions that correspond to non-speech frames.
    """
    # Build a per-sample gain envelope from the per-frame mask
    T = len(speech_mask)
    hop = cfg.hop_length

    gain = np.full(len(y), cfg.gate_residual, dtype=np.float32)

    for t in range(T):
        start = t * hop
        end = min(start + hop, len(y))
        if speech_mask[t]:
            gain[start:end] = 1.0

    # Smooth the gain envelope to avoid clicks at frame boundaries
    # Simple triangular smoothing over ±1 frame
    gain_smooth = gain.copy()
    for delta in range(1, hop + 1):
        w = 1.0 - delta / hop
        gain_smooth[delta:] += w * (gain[:-delta] - gain[delta:]) * 0.3
        gain_smooth[:-delta] += w * (gain[delta:] - gain[:-delta]) * 0.3
    gain_smooth = np.clip(gain_smooth, cfg.gate_residual, 1.0)

    return (y * gain_smooth).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def denoise_audio(
    y: np.ndarray,
    sample_rate: int = 16_000,
    cfg: Optional[NoiseConfig] = None,
) -> np.ndarray:
    """
    Denoise a mono audio array.

    Parameters
    ----------
    y            : float32 mono waveform, already normalised to [-1, 1]
    sample_rate  : must match cfg.sample_rate if cfg is supplied
    cfg          : NoiseConfig; defaults used if None

    Returns
    -------
    y_clean      : float32 denoised waveform, same length as input
    """
    if cfg is None:
        cfg = NoiseConfig(sample_rate=sample_rate)

    y = y.astype(np.float32)
    original_len = len(y)

    # ── 1. Energy-gate mask ────────────────────────────────────────────────
    speech_mask = _energy_gate_mask(y, cfg)

    # ── 2. STFT ────────────────────────────────────────────────────────────
    S_stft = librosa.stft(
        y,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        window="hann",
        center=True,
    )  # [F × T]

    # ── 3. Noise spectrum estimation ───────────────────────────────────────
    S_mag = np.abs(S_stft)
    noise_spectrum = _estimate_noise_spectrum(S_mag, speech_mask, cfg)

    # ── 4. Spectral subtraction ────────────────────────────────────────────
    S_clean = _spectral_subtract(S_stft, noise_spectrum, cfg)

    # ── 5. iSTFT ──────────────────────────────────────────────────────────
    y_ss = librosa.istft(
        S_clean,
        hop_length=cfg.hop_length,
        n_fft=cfg.n_fft,
        window="hann",
        center=True,
        length=original_len,
    ).astype(np.float32)

    # ── 6. Energy gate suppression on top of spectral subtraction ─────────
    y_gated = _apply_energy_gate(y_ss, speech_mask, cfg)

    # ── 7. Normalise to same peak as input ────────────────────────────────
    input_peak = np.abs(y).max()
    output_peak = np.abs(y_gated).max()
    if output_peak > 1e-8 and input_peak > 1e-8:
        y_gated = y_gated * (input_peak / output_peak)

    logger.info(
        f"[NR] Denoising complete: "
        f"input_peak={input_peak:.4f}, output_peak={output_peak:.4f}"
    )
    return y_gated


def denoise_file(
    input_path: str,
    output_path: str,
    cfg: Optional[NoiseConfig] = None,
    sample_rate: int = 16_000,
) -> str:
    """
    Convenience wrapper: load → denoise → save.

    Returns output_path.
    """
    y, sr = librosa.load(input_path, sr=sample_rate, mono=True)
    if cfg is None:
        cfg = NoiseConfig(sample_rate=sr)
    y_clean = denoise_audio(y, sample_rate=sr, cfg=cfg)
    sf.write(output_path, y_clean, sr, subtype="PCM_16")
    logger.info(f"[NR] Saved denoised audio → {output_path}")
    return output_path


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry-point
# ══════════════════════════════════════════════════════════════════════════════

def _cli():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        description="VoiceSplit noise-reduction service"
    )
    parser.add_argument("input",  help="Input audio file (wav/mp3/flac/…)")
    parser.add_argument("output", help="Output WAV path")
    parser.add_argument(
        "--energy-percentile", type=float, default=20.0,
        help="RMS percentile below which frames are treated as noise (default 20)"
    )
    parser.add_argument(
        "--alpha", type=float, default=2.0,
        help="Spectral subtraction over-subtraction factor (default 2.0)"
    )
    parser.add_argument(
        "--beta", type=float, default=1.5,
        help="Spectral subtraction order: 1=magnitude, 2=power (default 1.5)"
    )
    parser.add_argument(
        "--sr", type=int, default=16_000,
        help="Target sample rate (default 16000)"
    )
    args = parser.parse_args()

    cfg = NoiseConfig(
        sample_rate=args.sr,
        energy_percentile=args.energy_percentile,
        ss_alpha=args.alpha,
        ss_beta=args.beta,
    )
    denoise_file(args.input, args.output, cfg=cfg, sample_rate=args.sr)
    print(f"Done → {args.output}")


if __name__ == "__main__":
    _cli()
