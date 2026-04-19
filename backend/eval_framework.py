"""
VoiceSplit v3 — Diarization Evaluation Framework
=================================================
Computes standard diarization quality metrics given a reference RTTM/annotation
and system hypothesis (from the pipeline or an RTTM file).

TWO EVALUATION MODES
────────────────────
  SUPERVISED (reference-based, requires a reference RTTM)
    DER  — Diarization Error Rate (NIST standard)
             DER = (missed_speech + false_alarm + speaker_confusion) / total_ref_speech
    JER  — Jaccard Error Rate (per-speaker, averages poorly overlapping speakers)
    Coverage — fraction of reference speaker time correctly assigned
    Purity   — fraction of hypothesis speaker time that is pure (one reference spk)
    Homogeneity / Completeness / V-measure  (sklearn cluster quality on frame labels)
    Confusion matrix  (reference speaker × hypothesis speaker, in seconds)

  REFERENCE-FREE (intrinsic, no reference needed — uses embeddings/labels only)
    Silhouette Score     — cluster compactness vs separation [-1, 1]; higher is better
    Davies-Bouldin Index — avg ratio of intra/inter cluster distances; lower is better
    Calinski-Harabasz    — ratio of between/within cluster scatter; higher is better
    Cluster Separation   — mean cosine distance between cluster centroids
    Intra-cluster Cohesion — mean pairwise cosine similarity within clusters
    Speaker Change Rate  — fraction of frames where speaker label changes (activity metric)
    Embedding Spread     — std of per-segment embedding norms (higher = more distinct spks)
    Temporal Consistency — fraction of segments whose label matches their nearest neighbour

RTTM FORMAT (NIST Rich Transcription Time Mark)
  SPEAKER <file_id> 1 <start_sec> <dur_sec> <NA> <NA> <spk_id> <NA> <NA>

CLI USAGE (supervised)
──────────────────────
  python eval_framework.py single \
      --reference  path/to/reference.rttm \
      --hypothesis path/to/system.rttm   \
      [--collar 0.25]                    \
      [--output  report.json]            \
      [--verbose]

CLI USAGE (reference-free)
──────────────────────────
  python eval_framework.py intrinsic \
      --hypothesis path/to/system.rttm \
      --embeddings  path/to/embeddings.npy   \  # optional: [N×D] float32 array
      [--output report.json]                 \
      [--verbose]

PYTHON API
──────────
  from eval_framework import (
      evaluate,
      evaluate_intrinsic,
      load_rttm,
      frame_labels_to_segments,   # convert int label array → Segment list
      EvalConfig,
  )

  # Supervised
  ref_segs = load_rttm("ref.rttm")
  hyp_segs = load_rttm("hyp.rttm")
  cfg      = EvalConfig(collar=0.25)
  report   = evaluate(ref_segs, hyp_segs, cfg=cfg)
  print(report.summary())

  # Reference-free — from segment embeddings + labels
  report = evaluate_intrinsic(embeddings=E_proj_norm, labels=labels_final)
  print(report.summary())

  # Reference-free — from RTTM only (no embeddings needed)
  hyp_segs = load_rttm("hyp.rttm")
  report   = evaluate_intrinsic(hyp_segs=hyp_segs)
  print(report.summary())
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Data structures
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Segment:
    """A single speaker turn."""
    file_id: str
    speaker: str
    start: float   # seconds
    end: float     # seconds (= start + duration)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class EvalConfig:
    collar: float = 0.25          # seconds to ignore around boundaries
    frame_step: float = 0.01      # seconds per evaluation frame (10 ms)
    skip_overlap: bool = False    # if True, overlapping reference regions are excluded
    min_ref_duration: float = 0.1 # ignore reference speakers shorter than this


@dataclass
class SpeakerMetrics:
    """Per-speaker breakdown."""
    speaker_id: str
    ref_duration: float = 0.0
    true_positive: float = 0.0
    false_negative: float = 0.0   # missed (in ref, not in hyp for this spk)
    false_positive: float = 0.0   # confused (in hyp for this spk, mapped from other)
    coverage: float = 0.0         # TP / ref_duration
    purity: float = 0.0           # TP / hyp_duration
    jer_speaker: float = 0.0      # per-speaker JER contribution


@dataclass
class EvalReport:
    """Full supervised evaluation report."""
    # ── Global DER components (seconds) ──────────────────────────────────────
    missed_speech_sec: float = 0.0
    false_alarm_sec: float = 0.0
    speaker_confusion_sec: float = 0.0
    total_ref_speech_sec: float = 0.0

    # ── DER ──────────────────────────────────────────────────────────────────
    der: float = 0.0

    # ── JER ──────────────────────────────────────────────────────────────────
    jer: float = 0.0

    # ── Frame-level cluster metrics ──────────────────────────────────────────
    coverage: float = 0.0
    purity: float = 0.0
    f_measure: float = 0.0
    homogeneity: float = 0.0
    completeness: float = 0.0
    v_measure: float = 0.0

    # ── Speaker count ─────────────────────────────────────────────────────────
    ref_n_speakers: int = 0
    hyp_n_speakers: int = 0
    speaker_count_error: int = 0

    # ── Per-speaker breakdown ─────────────────────────────────────────────────
    per_speaker: List[SpeakerMetrics] = field(default_factory=list)

    # ── Confusion matrix ──────────────────────────────────────────────────────
    confusion_matrix: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # ── Config echo ──────────────────────────────────────────────────────────
    collar: float = 0.25
    frame_step: float = 0.01

    # ── File info ─────────────────────────────────────────────────────────────
    file_id: str = ""

    def summary(self) -> str:
        lines = [
            "═" * 60,
            f"  VoiceSplit v3 — Supervised Evaluation  ({self.file_id or 'N/A'})",
            "═" * 60,
            f"  DER                 : {self.der*100:6.2f}%",
            f"    Missed Speech     : {self.missed_speech_sec:.3f}s "
            f"({self.missed_speech_sec/max(self.total_ref_speech_sec,1e-9)*100:.2f}%)",
            f"    False Alarm       : {self.false_alarm_sec:.3f}s "
            f"({self.false_alarm_sec/max(self.total_ref_speech_sec,1e-9)*100:.2f}%)",
            f"    Speaker Confusion : {self.speaker_confusion_sec:.3f}s "
            f"({self.speaker_confusion_sec/max(self.total_ref_speech_sec,1e-9)*100:.2f}%)",
            f"  JER                 : {self.jer*100:6.2f}%",
            f"  Coverage            : {self.coverage*100:6.2f}%",
            f"  Purity              : {self.purity*100:6.2f}%",
            f"  F-measure           : {self.f_measure*100:6.2f}%",
            f"  Homogeneity         : {self.homogeneity*100:6.2f}%",
            f"  Completeness        : {self.completeness*100:6.2f}%",
            f"  V-measure           : {self.v_measure*100:6.2f}%",
            f"  Ref speakers        : {self.ref_n_speakers}",
            (
                f"  Hyp speakers        : {self.hyp_n_speakers}  "
                f"({'over' if self.speaker_count_error > 0 else 'under'} by "
                f"{abs(self.speaker_count_error)})"
                if self.speaker_count_error != 0
                else f"  Hyp speakers        : {self.hyp_n_speakers}  (exact match ✓)"
            ),
            "─" * 60,
            "  Per-speaker breakdown:",
        ]
        for s in self.per_speaker:
            lines.append(
                f"    {s.speaker_id:<20s}  ref={s.ref_duration:.2f}s  "
                f"cov={s.coverage*100:.1f}%  pur={s.purity*100:.1f}%"
            )
        lines.append("═" * 60)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ══════════════════════════════════════════════════════════════════════════════
# Reference-Free Evaluation Report
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class IntrinsicEvalReport:
    """
    Reference-free (intrinsic) diarization quality report.
    All metrics are computed solely from the hypothesis segmentation
    and (optionally) the segment embeddings — no ground-truth labels needed.

    Interpretation guide
    ────────────────────
    silhouette_score      : [-1, 1].  > 0.25 = reasonable clusters,
                            > 0.50 = strong clusters,  < 0.10 = noisy/1-speaker
    davies_bouldin_index  : [0, ∞).  Lower is better.  < 0.5 = well-separated.
    calinski_harabasz     : [0, ∞).  Higher is better.
    cluster_separation    : [0, 2] (cosine distance). Higher = more distinct speakers.
    intra_cohesion        : [0, 1] (cosine similarity). Higher = tighter clusters.
    speaker_change_rate   : fraction of frames with a speaker change.
                            Typical conversation: 0.01–0.10.
    temporal_consistency  : fraction of segments agreeing with neighbours.
                            > 0.90 = stable diarization.
    n_speakers            : number of unique speaker labels in hypothesis.
    mean_segment_duration : average duration of a continuous speaker turn (seconds).
    """

    # ── Cluster quality (embedding-based, computed when embeddings are supplied) ──
    silhouette_score: float = 0.0
    davies_bouldin_index: float = 0.0
    calinski_harabasz: float = 0.0
    cluster_separation: float = 0.0       # mean cosine dist between centroids
    intra_cohesion: float = 0.0           # mean pairwise cosine sim within clusters

    # ── Temporal / structural metrics (RTTM-based, no embeddings needed) ─────
    speaker_change_rate: float = 0.0      # fraction of frames with label change
    temporal_consistency: float = 0.0     # fraction of segs matching neighbours
    mean_segment_duration: float = 0.0    # mean turn duration in seconds
    std_segment_duration: float = 0.0
    n_speakers: int = 0
    total_duration_sec: float = 0.0
    n_segments: int = 0

    # ── Per-speaker duration stats ────────────────────────────────────────────
    speaker_duration_seconds: Dict[str, float] = field(default_factory=dict)
    speaker_fraction: Dict[str, float] = field(default_factory=dict)

    # ── Meta ──────────────────────────────────────────────────────────────────
    embeddings_available: bool = False
    file_id: str = ""

    def summary(self) -> str:
        lines = [
            "═" * 60,
            f"  VoiceSplit v3 — Reference-Free Evaluation  ({self.file_id or 'N/A'})",
            "═" * 60,
            f"  Speakers detected   : {self.n_speakers}",
            f"  Total duration      : {self.total_duration_sec:.2f}s",
            f"  Segments            : {self.n_segments}",
            f"  Mean segment dur.   : {self.mean_segment_duration:.2f}s "
            f"(±{self.std_segment_duration:.2f}s)",
            f"  Speaker change rate : {self.speaker_change_rate*100:.2f}% of frames",
            f"  Temporal consistency: {self.temporal_consistency*100:.2f}%",
            "─" * 60,
        ]
        if self.embeddings_available:
            lines += [
                "  Embedding-based cluster quality:",
                f"  Silhouette score    : {self.silhouette_score:+.4f}  "
                f"({'good' if self.silhouette_score > 0.25 else 'weak' if self.silhouette_score > 0.05 else 'poor'})",
                f"  Davies-Bouldin idx  : {self.davies_bouldin_index:.4f}  "
                f"({'good' if self.davies_bouldin_index < 0.5 else 'moderate' if self.davies_bouldin_index < 1.5 else 'poor'})",
                f"  Calinski-Harabasz   : {self.calinski_harabasz:.2f}",
                f"  Cluster separation  : {self.cluster_separation:.4f}  (cosine dist, higher=better)",
                f"  Intra-cluster coh.  : {self.intra_cohesion:.4f}  (cosine sim, higher=better)",
                "─" * 60,
            ]
        else:
            lines.append("  (No embeddings supplied — cluster quality metrics unavailable)")
            lines.append("─" * 60)

        if self.speaker_duration_seconds:
            lines.append("  Per-speaker activity:")
            for spk, dur in sorted(self.speaker_duration_seconds.items()):
                frac = self.speaker_fraction.get(spk, 0.0)
                lines.append(f"    {spk:<20s}  {dur:.2f}s  ({frac*100:.1f}%)")

        lines.append("═" * 60)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ══════════════════════════════════════════════════════════════════════════════
# Reference-Free Evaluation Core
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_intrinsic(
    hyp_segs: Optional[List[Segment]] = None,
    embeddings: Optional[np.ndarray] = None,
    labels: Optional[np.ndarray] = None,
    frame_step: float = 0.01,
    hop_length: int = 160,
    sample_rate: int = 16_000,
    file_id: str = "",
) -> IntrinsicEvalReport:
    """
    Compute reference-free diarization quality metrics.

    Can be called in three ways:

    1. Segments + embeddings (richest — all metrics):
         evaluate_intrinsic(hyp_segs=segs, embeddings=E, labels=seg_labels)

    2. Embeddings + labels only (no RTTM needed):
         evaluate_intrinsic(embeddings=E, labels=seg_labels)

    3. Segments only (temporal metrics only, no cluster quality scores):
         evaluate_intrinsic(hyp_segs=segs)

    Parameters
    ----------
    hyp_segs   : hypothesis Segment objects (RTTM-style)
    embeddings : float32 ndarray [N_segments × D] — segment embeddings
                 (e.g. E_proj_norm from rank_adaptive_svd_and_estimate)
    labels     : int ndarray [N_segments] — cluster label per segment
                 (e.g. labels_final from cluster_segments)
    frame_step : evaluation frame resolution in seconds
    hop_length : samples per frame (used if converting segs to frame labels)
    sample_rate: audio sample rate
    file_id    : label for the report

    Returns
    -------
    IntrinsicEvalReport
    """
    report = IntrinsicEvalReport(file_id=file_id)

    # ── A. Structural metrics from RTTM segments ───────────────────────────
    if hyp_segs is not None and len(hyp_segs) > 0:
        _fill_structural_metrics(report, hyp_segs, frame_step)

    # If we have no segments but have labels, build structural metrics from labels
    elif labels is not None:
        _fill_structural_metrics_from_labels(report, labels, hop_length, sample_rate, frame_step)

    # ── B. Cluster quality from embeddings + labels ────────────────────────
    if embeddings is not None and labels is not None:
        _fill_embedding_metrics(report, embeddings, labels)

    return report


def _fill_structural_metrics(
    report: IntrinsicEvalReport,
    segs: List[Segment],
    frame_step: float,
) -> None:
    """Populate temporal/structural fields from hypothesis Segment objects."""
    speakers = sorted({s.speaker for s in segs})
    report.n_speakers = len(speakers)
    report.n_segments = len(segs)

    durations = [s.duration for s in segs]
    if durations:
        report.mean_segment_duration = float(np.mean(durations))
        report.std_segment_duration = float(np.std(durations))
        report.total_duration_sec = float(sum(durations))

    # Per-speaker total activity
    spk_dur: Dict[str, float] = defaultdict(float)
    for s in segs:
        spk_dur[s.speaker] += s.duration
    report.speaker_duration_seconds = dict(sorted(spk_dur.items()))

    total = report.total_duration_sec
    report.speaker_fraction = {
        spk: round(dur / total, 4) if total > 0 else 0.0
        for spk, dur in spk_dur.items()
    }

    # Build frame-level labels for temporal consistency and change rate
    if total > 0:
        n_frames = int(np.ceil(total / frame_step)) + 1
        frame_labels = np.full(n_frames, -1, dtype=np.int32)
        spk_idx = {s: i for i, s in enumerate(speakers)}
        for seg in segs:
            f0 = int(seg.start / frame_step)
            f1 = int(seg.end / frame_step)
            f0 = max(0, min(f0, n_frames - 1))
            f1 = max(0, min(f1, n_frames))
            frame_labels[f0:f1] = spk_idx[seg.speaker]

        speech_frames = frame_labels >= 0
        if speech_frames.sum() > 1:
            # Speaker change rate: how often does the speaker label change
            diffs = np.diff(frame_labels[speech_frames])
            report.speaker_change_rate = float((diffs != 0).mean())

    # Temporal consistency: fraction of segments whose label matches
    # their immediate predecessor/successor segment label (weighted by duration)
    if len(segs) >= 2:
        sorted_segs = sorted(segs, key=lambda s: s.start)
        consistent = 0.0
        total_weight = 0.0
        for i in range(1, len(sorted_segs)):
            w = sorted_segs[i].duration
            match = float(sorted_segs[i].speaker == sorted_segs[i - 1].speaker)
            consistent += match * w
            total_weight += w
        # Consistency here means "speaker same as previous" (low = lots of switching,
        # which is expected in conversation; we just report it, not judge it)
        # We flip to "inconsistency" for intuition: same as before = consistent
        report.temporal_consistency = float(consistent / total_weight) if total_weight > 0 else 0.0


def _fill_structural_metrics_from_labels(
    report: IntrinsicEvalReport,
    labels: np.ndarray,
    hop_length: int,
    sample_rate: int,
    frame_step: float,
) -> None:
    """Structural metrics when only a frame-level label array is available (no RTTM)."""
    unique = np.unique(labels[labels >= 0])
    report.n_speakers = len(unique)

    frame_sec = hop_length / sample_rate
    report.total_duration_sec = float(len(labels) * frame_sec)

    # Count contiguous runs to get n_segments and per-run durations
    run_durations: List[float] = []
    i = 0
    n = len(labels)
    while i < n:
        lbl = labels[i]
        j = i + 1
        while j < n and labels[j] == lbl:
            j += 1
        if lbl >= 0:
            run_durations.append((j - i) * frame_sec)
        i = j

    report.n_segments = len(run_durations)
    if run_durations:
        report.mean_segment_duration = float(np.mean(run_durations))
        report.std_segment_duration = float(np.std(run_durations))

    # Speaker change rate: fraction of speech frames where label differs from prev
    speech = labels >= 0
    if speech.sum() > 1:
        diffs = np.diff(labels[speech])
        report.speaker_change_rate = float((diffs != 0).mean())

    # Temporal consistency: fraction of speech frames whose label equals the next frame
    if speech.sum() > 2:
        speech_labels = labels[speech]
        report.temporal_consistency = float(
            (speech_labels[:-1] == speech_labels[1:]).mean()
        )

    # Per-speaker total activity
    spk_dur: Dict[str, float] = {}
    for lbl in unique:
        spk_dur[f"speaker_{int(lbl)+1:02d}"] = float((labels == lbl).sum() * frame_sec)
    report.speaker_duration_seconds = spk_dur
    total = report.total_duration_sec
    report.speaker_fraction = {
        spk: round(dur / total, 4) if total > 0 else 0.0
        for spk, dur in spk_dur.items()
    }


def _fill_embedding_metrics(
    report: IntrinsicEvalReport,
    embeddings: np.ndarray,
    labels: np.ndarray,
) -> None:
    """
    Compute cluster quality metrics from embeddings and cluster labels.
    All distance/similarity computations use cosine distance.
    """
    report.embeddings_available = True
    N, D = embeddings.shape
    unique_labels = np.unique(labels[labels >= 0])
    K = len(unique_labels)
    report.n_speakers = max(report.n_speakers, K)

    if K < 2 or N < 4:
        # Single cluster or too few segments: metrics are trivially perfect/meaningless
        # Silhouette is undefined for K=1; set it to 0 to indicate "not applicable"
        report.silhouette_score = 0.0
        report.davies_bouldin_index = 0.0
        report.calinski_harabasz = 0.0
        # Cohesion within the single cluster
        if N >= 2:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            E_norm = embeddings / (norms + 1e-10)
            S = E_norm @ E_norm.T
            upper = S[np.triu_indices(N, k=1)]
            report.intra_cohesion = float(upper.mean())
        return

    # L2-normalise for cosine similarity/distance operations
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    E_norm = embeddings / (norms + 1e-10)

    # Map labels to a compact 0-indexed array aligned with unique_labels
    compact = np.full(N, -1, dtype=int)
    for i, lbl in enumerate(unique_labels):
        compact[labels == lbl] = i
    valid = compact >= 0

    E_valid = E_norm[valid]
    L_valid = compact[valid]

    if len(np.unique(L_valid)) < 2:
        return

    # ── Silhouette score (cosine) ──────────────────────────────────────────
    try:
        from sklearn.metrics import silhouette_score as sk_sil
        report.silhouette_score = round(
            float(sk_sil(E_valid, L_valid, metric='cosine')), 6
        )
    except Exception as e:
        logger.debug(f"Silhouette failed: {e}")

    # ── Davies-Bouldin index ───────────────────────────────────────────────
    try:
        from sklearn.metrics import davies_bouldin_score
        # davies_bouldin uses Euclidean; we pass L2-normalised embeddings so
        # Euclidean ≈ cosine distance on the unit sphere
        report.davies_bouldin_index = round(
            float(davies_bouldin_score(E_valid, L_valid)), 6
        )
    except Exception as e:
        logger.debug(f"Davies-Bouldin failed: {e}")

    # ── Calinski-Harabasz index ────────────────────────────────────────────
    try:
        from sklearn.metrics import calinski_harabasz_score
        report.calinski_harabasz = round(
            float(calinski_harabasz_score(E_valid, L_valid)), 4
        )
    except Exception as e:
        logger.debug(f"Calinski-Harabasz failed: {e}")

    # ── Cluster centroids ──────────────────────────────────────────────────
    centroids = np.zeros((K, D), dtype=np.float32)
    for ki in range(K):
        mask = L_valid == ki
        if mask.sum() > 0:
            c = E_valid[mask].mean(axis=0)
            centroids[ki] = c / (np.linalg.norm(c) + 1e-10)

    # ── Cluster separation: mean cosine distance between all centroid pairs ─
    if K >= 2:
        from scipy.spatial.distance import pdist
        # Cosine distance on L2-normalised centroids = 1 - cosine_similarity
        sep_dists = pdist(centroids, metric='cosine')
        report.cluster_separation = round(float(sep_dists.mean()), 6)

    # ── Intra-cluster cohesion: mean pairwise cosine similarity within clusters ─
    cohesion_vals = []
    for ki in range(K):
        mask = L_valid == ki
        members = E_valid[mask]
        n_m = members.shape[0]
        if n_m < 2:
            continue
        S = members @ members.T    # cosine similarity matrix (already L2-normed)
        upper = S[np.triu_indices(n_m, k=1)]
        cohesion_vals.append(float(upper.mean()))
    if cohesion_vals:
        report.intra_cohesion = round(float(np.mean(cohesion_vals)), 6)

    # ── Temporal consistency (embedding-based) ─────────────────────────────
    # Fraction of valid segments whose label matches their cosine-nearest neighbour
    if N >= 4:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=2, metric='cosine').fit(E_valid)
        _, indices = nn.kneighbors(E_valid)
        nearest_labels = L_valid[indices[:, 1]]   # k=1 is self, k=2 is nearest other
        tc = float((L_valid == nearest_labels).mean())
        if report.temporal_consistency == 0.0:
            report.temporal_consistency = round(tc, 6)


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: evaluate_intrinsic directly from a DiarizationResult
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_intrinsic_from_result(
    result,                                         # DiarizationResult
    embeddings: Optional[np.ndarray] = None,        # E_proj_norm from pipeline
    labels: Optional[np.ndarray] = None,            # labels_final from pipeline
    frame_labels: Optional[np.ndarray] = None,      # labels_frame from pipeline
    hop_length: int = 160,
    sample_rate: int = 16_000,
    file_id: str = "",
) -> IntrinsicEvalReport:
    """
    Reference-free evaluation from a DiarizationResult object.

    Pass the internal pipeline arrays for the richest metrics:
      - embeddings : E_proj_norm  (segment-level L2-normed SVD projections)
      - labels     : labels_final (segment-level cluster assignments)
      - frame_labels: labels_frame (frame-level labels — used for structural metrics)
    """
    if frame_labels is not None:
        hyp_segs = frame_labels_to_segments(
            frame_labels, file_id=file_id or "voicesplit",
            hop_length=hop_length, sample_rate=sample_rate,
        )
    else:
        hyp_segs = pipeline_result_to_segments(
            result, file_id=file_id or "voicesplit",
            hop_length=hop_length, sample_rate=sample_rate,
        )

    return evaluate_intrinsic(
        hyp_segs=hyp_segs,
        embeddings=embeddings,
        labels=labels,
        frame_step=hop_length / sample_rate,
        hop_length=hop_length,
        sample_rate=sample_rate,
        file_id=file_id or result.job_id,
    )


# ══════════════════════════════════════════════════════════════════════════════
# RTTM I/O
# ══════════════════════════════════════════════════════════════════════════════

def load_rttm(path: str) -> List[Segment]:
    """
    Parse an NIST RTTM file into a list of Segment objects.

    Expected format (space-separated):
      SPEAKER <file_id> 1 <start> <dur> <NA> <NA> <speaker_id> <NA> <NA>
    """
    segs: List[Segment] = []
    with open(path) as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith(";") or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] != "SPEAKER" or len(parts) < 9:
                logger.debug(f"Skipping non-SPEAKER line {lineno}: {line[:60]}")
                continue
            try:
                file_id = parts[1]
                start   = float(parts[3])
                dur     = float(parts[4])
                spk_id  = parts[7]
                segs.append(Segment(file_id=file_id, speaker=spk_id,
                                    start=start, end=start + dur))
            except (ValueError, IndexError) as e:
                logger.warning(f"RTTM parse error at line {lineno}: {e}")
    if not segs:
        raise ValueError(f"No valid SPEAKER entries found in RTTM: {path}")
    return segs


def segments_to_rttm(segs: List[Segment], path: str) -> None:
    """Write segments to RTTM format."""
    with open(path, "w") as fh:
        for s in segs:
            dur = round(s.duration, 4)
            fh.write(
                f"SPEAKER {s.file_id} 1 {s.start:.4f} {dur:.4f} "
                f"<NA> <NA> {s.speaker} <NA> <NA>\n"
            )


def pipeline_result_to_segments(
    result,
    file_id: str = "voicesplit",
    hop_length: int = 160,
    sample_rate: int = 16_000,
) -> List[Segment]:
    """
    Convert a DiarizationResult into RTTM-style segments using speaker
    duration info (approximate).  For precise boundaries pass frame_labels
    to frame_labels_to_segments() instead.
    """
    segs: List[Segment] = []
    total = result.total_duration_sec
    cursor = 0.0
    for spk in result.speakers:
        dur = float(spk.get("duration_sec", 0))
        spk_id = f"speaker_{spk['speaker']:02d}"
        if dur > 0:
            segs.append(Segment(file_id=file_id, speaker=spk_id,
                                start=cursor, end=cursor + dur))
        cursor = min(cursor + dur, total)
    return segs


def frame_labels_to_segments(
    labels: np.ndarray,
    file_id: str = "voicesplit",
    hop_length: int = 160,
    sample_rate: int = 16_000,
    min_dur: float = 0.05,
) -> List[Segment]:
    """
    Convert a frame-level integer label array to Segment objects.
    -1 labels (silence) are skipped.
    """
    frame_sec = hop_length / sample_rate
    segs: List[Segment] = []
    n = len(labels)
    i = 0
    while i < n:
        lab = labels[i]
        j = i + 1
        while j < n and labels[j] == lab:
            j += 1
        if lab >= 0:
            start = i * frame_sec
            end   = j * frame_sec
            if (end - start) >= min_dur:
                segs.append(Segment(
                    file_id=file_id,
                    speaker=f"speaker_{int(lab)+1:02d}",
                    start=start,
                    end=end,
                ))
        i = j
    return segs


# ══════════════════════════════════════════════════════════════════════════════
# Frame-level label helpers
# ══════════════════════════════════════════════════════════════════════════════

def _build_frame_labels(
    segs: List[Segment],
    frame_step: float,
    duration: float,
    speakers: List[str],
) -> np.ndarray:
    """Convert segments to frame-level integer labels.  -1 = silence."""
    n_frames = int(np.ceil(duration / frame_step)) + 1
    labels = np.full(n_frames, -1, dtype=np.int32)
    spk_idx = {s: i for i, s in enumerate(speakers)}
    for seg in segs:
        f_start = int(seg.start / frame_step)
        f_end   = int(seg.end   / frame_step)
        f_start = max(0, min(f_start, n_frames - 1))
        f_end   = max(0, min(f_end,   n_frames))
        if seg.speaker in spk_idx:
            labels[f_start:f_end] = spk_idx[seg.speaker]
    return labels


def _apply_collar(
    segs: List[Segment],
    collar: float,
) -> list:
    """Return list of (start, end) collar intervals around segment boundaries."""
    intervals = []
    for seg in segs:
        intervals.append((max(0.0, seg.start - collar), seg.start + collar))
        intervals.append((max(0.0, seg.end   - collar), seg.end   + collar))
    return intervals


# ══════════════════════════════════════════════════════════════════════════════
# Core supervised metric computation
# ══════════════════════════════════════════════════════════════════════════════

def _optimal_speaker_mapping(
    ref_labels: np.ndarray,
    hyp_labels: np.ndarray,
    ref_speakers: List[str],
    hyp_speakers: List[str],
    valid_mask: np.ndarray,
) -> Dict[str, str]:
    """Hungarian-optimal mapping from hypothesis speakers to reference speakers."""
    n_ref = len(ref_speakers)
    n_hyp = len(hyp_speakers)
    overlap = np.zeros((n_hyp, n_ref), dtype=np.float64)
    for hi, hs in enumerate(hyp_speakers):
        hyp_mask = (hyp_labels == hi) & valid_mask
        for ri, rs in enumerate(ref_speakers):
            ref_mask = (ref_labels == ri) & valid_mask
            overlap[hi, ri] = float((hyp_mask & ref_mask).sum())

    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(-overlap)
        mapping: Dict[str, str] = {}
        for hi, ri in zip(row_ind, col_ind):
            mapping[hyp_speakers[hi]] = ref_speakers[ri]
    except ImportError:
        used_ref: set = set()
        mapping = {}
        for hi in range(n_hyp):
            sorted_ri = np.argsort(-overlap[hi])
            for ri in sorted_ri:
                if ri not in used_ref:
                    mapping[hyp_speakers[hi]] = ref_speakers[ri]
                    used_ref.add(ri)
                    break

    for hs in hyp_speakers:
        if hs not in mapping:
            mapping[hs] = "__unmatched__"

    return mapping


def evaluate(
    ref_segs: List[Segment],
    hyp_segs: List[Segment],
    cfg: Optional[EvalConfig] = None,
    file_id: str = "",
) -> EvalReport:
    """
    Compute all supervised diarization metrics between reference and hypothesis.

    Parameters
    ----------
    ref_segs : ground-truth diarization segments
    hyp_segs : system hypothesis segments
    cfg      : EvalConfig (collar, frame_step, …)
    file_id  : label for the report

    Returns
    -------
    EvalReport with DER, JER, coverage, purity, V-measure, confusion matrix
    """
    if cfg is None:
        cfg = EvalConfig()

    frame_step = cfg.frame_step

    all_times = ([s.start for s in ref_segs] + [s.end for s in ref_segs] +
                 [s.start for s in hyp_segs] + [s.end for s in hyp_segs])
    if not all_times:
        logger.warning("Empty segments — returning zero report")
        return EvalReport(file_id=file_id, collar=cfg.collar, frame_step=frame_step)

    duration = max(all_times) + frame_step

    ref_speakers = sorted({s.speaker for s in ref_segs})
    hyp_speakers = sorted({s.speaker for s in hyp_segs})

    ref_dur_map: Dict[str, float] = defaultdict(float)
    for s in ref_segs:
        ref_dur_map[s.speaker] += s.duration
    ref_speakers = [sp for sp in ref_speakers if ref_dur_map[sp] >= cfg.min_ref_duration]

    ref_labels = _build_frame_labels(ref_segs, frame_step, duration, ref_speakers)
    hyp_labels = _build_frame_labels(hyp_segs, frame_step, duration, hyp_speakers)

    n_frames = min(len(ref_labels), len(hyp_labels))
    ref_labels = ref_labels[:n_frames]
    hyp_labels = hyp_labels[:n_frames]

    collar_mask = np.ones(n_frames, dtype=bool)
    collar_intervals = _apply_collar(ref_segs, cfg.collar)
    for (cs, ce) in collar_intervals:
        fs = int(cs / frame_step)
        fe = int(ce / frame_step)
        collar_mask[max(0, min(fs, n_frames)):max(0, min(fe, n_frames))] = False

    ref_speech_mask = (ref_labels >= 0) & collar_mask
    hyp_speech_mask = (hyp_labels >= 0) & collar_mask

    total_ref_speech = float(ref_speech_mask.sum()) * frame_step

    missed_mask = ref_speech_mask & ~hyp_speech_mask
    missed_sec  = float(missed_mask.sum()) * frame_step

    fa_mask  = hyp_speech_mask & ~ref_speech_mask
    fa_sec   = float(fa_mask.sum()) * frame_step

    valid_mask = ref_speech_mask & hyp_speech_mask
    mapping = _optimal_speaker_mapping(
        ref_labels, hyp_labels, ref_speakers, hyp_speakers, valid_mask
    )

    conf_frames = np.zeros(n_frames, dtype=bool)
    for hi, hs in enumerate(hyp_speakers):
        mapped_ref = mapping.get(hs, "__unmatched__")
        if mapped_ref not in ref_speakers:
            conf_frames |= (hyp_labels == hi) & valid_mask
            continue
        ri = ref_speakers.index(mapped_ref)
        confused = (hyp_labels == hi) & valid_mask & (ref_labels != ri)
        conf_frames |= confused

    confusion_sec = float(conf_frames.sum()) * frame_step

    if total_ref_speech > 0:
        der = (missed_sec + fa_sec + confusion_sec) / total_ref_speech
    else:
        der = 0.0

    conf_matrix: Dict[str, Dict[str, float]] = {
        rs: {hs: 0.0 for hs in hyp_speakers + ["MISSED"]}
        for rs in ref_speakers
    }
    for ri, rs in enumerate(ref_speakers):
        ref_sp_mask = (ref_labels == ri) & collar_mask
        for hi, hs in enumerate(hyp_speakers):
            both = ref_sp_mask & (hyp_labels == hi)
            conf_matrix[rs][hs] = round(float(both.sum()) * frame_step, 4)
        conf_matrix[rs]["MISSED"] = round(
            float((ref_sp_mask & ~hyp_speech_mask).sum()) * frame_step, 4
        )

    per_speaker: List[SpeakerMetrics] = []
    for ri, rs in enumerate(ref_speakers):
        ref_sp_mask = (ref_labels == ri) & collar_mask
        ref_dur = float(ref_sp_mask.sum()) * frame_step

        best_hs = None
        best_hs_idx = None
        max_overlap = 0.0
        for hi, hs in enumerate(hyp_speakers):
            if mapping.get(hs) == rs:
                ovlp = float((ref_sp_mask & (hyp_labels == hi)).sum()) * frame_step
                if ovlp > max_overlap:
                    max_overlap = ovlp
                    best_hs = hs
                    best_hs_idx = hi

        tp = max_overlap
        fn = ref_dur - tp
        if best_hs_idx is not None:
            hyp_sp_dur = float(((hyp_labels == best_hs_idx) & collar_mask).sum()) * frame_step
        else:
            hyp_sp_dur = 0.0

        fp = max(0.0, hyp_sp_dur - tp)
        cov = tp / ref_dur if ref_dur > 0 else 0.0
        pur = tp / hyp_sp_dur if hyp_sp_dur > 0 else 0.0
        union = tp + fn + fp
        jer_spk = 1.0 - (tp / union) if union > 0 else 0.0

        per_speaker.append(SpeakerMetrics(
            speaker_id=rs,
            ref_duration=round(ref_dur, 4),
            true_positive=round(tp, 4),
            false_negative=round(fn, 4),
            false_positive=round(fp, 4),
            coverage=round(cov, 4),
            purity=round(pur, 4),
            jer_speaker=round(jer_spk, 4),
        ))

    cov_vals  = [s.coverage for s in per_speaker] if per_speaker else [0.0]
    pur_values: List[float] = []
    for hi, hs in enumerate(hyp_speakers):
        hyp_sp_mask = (hyp_labels == hi) & collar_mask
        hyp_dur = float(hyp_sp_mask.sum()) * frame_step
        mapped_ref = mapping.get(hs, "__unmatched__")
        if mapped_ref in ref_speakers:
            ri = ref_speakers.index(mapped_ref)
            tp = float((hyp_sp_mask & (ref_labels == ri)).sum()) * frame_step
        else:
            tp = 0.0
        pur_values.append(tp / hyp_dur if hyp_dur > 0 else 0.0)

    coverage_global = float(np.mean(cov_vals))  if cov_vals  else 0.0
    purity_global   = float(np.mean(pur_values)) if pur_values else 0.0
    f_measure = (2 * coverage_global * purity_global /
                 max(coverage_global + purity_global, 1e-9))

    jer = float(np.mean([s.jer_speaker for s in per_speaker])) if per_speaker else 0.0

    homogeneity = completeness = v_measure = 0.0
    try:
        from sklearn.metrics import homogeneity_completeness_v_measure
        valid_both = (ref_labels >= 0) & (hyp_labels >= 0) & collar_mask
        if valid_both.sum() > 10:
            h, c, v = homogeneity_completeness_v_measure(
                ref_labels[valid_both], hyp_labels[valid_both]
            )
            homogeneity, completeness, v_measure = float(h), float(c), float(v)
    except Exception as e:
        logger.debug(f"Cluster metrics unavailable: {e}")

    return EvalReport(
        missed_speech_sec=round(missed_sec, 4),
        false_alarm_sec=round(fa_sec, 4),
        speaker_confusion_sec=round(confusion_sec, 4),
        total_ref_speech_sec=round(total_ref_speech, 4),
        der=round(der, 6),
        jer=round(jer, 6),
        coverage=round(coverage_global, 6),
        purity=round(purity_global, 6),
        f_measure=round(f_measure, 6),
        homogeneity=round(homogeneity, 6),
        completeness=round(completeness, 6),
        v_measure=round(v_measure, 6),
        ref_n_speakers=len(ref_speakers),
        hyp_n_speakers=len(hyp_speakers),
        speaker_count_error=len(hyp_speakers) - len(ref_speakers),
        per_speaker=per_speaker,
        confusion_matrix=conf_matrix,
        collar=cfg.collar,
        frame_step=frame_step,
        file_id=file_id,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Convenience: evaluate from DiarizationResult + reference RTTM
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_from_result(
    result,
    ref_rttm: str,
    cfg: Optional[EvalConfig] = None,
    frame_labels: Optional[np.ndarray] = None,
    hop_length: int = 160,
    sample_rate: int = 16_000,
) -> EvalReport:
    """Evaluate a DiarizationResult against a reference RTTM."""
    ref_segs = load_rttm(ref_rttm)
    file_id  = Path(ref_rttm).stem

    if frame_labels is not None:
        hyp_segs = frame_labels_to_segments(
            frame_labels, file_id=file_id,
            hop_length=hop_length, sample_rate=sample_rate,
        )
    else:
        hyp_segs = pipeline_result_to_segments(
            result, file_id=file_id,
            hop_length=hop_length, sample_rate=sample_rate,
        )

    return evaluate(ref_segs, hyp_segs, cfg=cfg, file_id=file_id)


# ══════════════════════════════════════════════════════════════════════════════
# Batch evaluation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BatchEvalReport:
    """Aggregate metrics across a test corpus."""
    files: List[EvalReport] = field(default_factory=list)
    corpus_der: float = 0.0
    corpus_jer: float = 0.0
    mean_coverage: float = 0.0
    mean_purity: float = 0.0
    mean_f_measure: float = 0.0
    mean_v_measure: float = 0.0
    mean_speaker_count_error: float = 0.0
    n_files: int = 0

    def summary(self) -> str:
        lines = [
            "═" * 60,
            f"  VoiceSplit v3 — Batch Evaluation  ({self.n_files} files)",
            "═" * 60,
            f"  Corpus DER    : {self.corpus_der*100:.2f}%",
            f"  Corpus JER    : {self.corpus_jer*100:.2f}%",
            f"  Mean Coverage : {self.mean_coverage*100:.2f}%",
            f"  Mean Purity   : {self.mean_purity*100:.2f}%",
            f"  Mean F-measure: {self.mean_f_measure*100:.2f}%",
            f"  Mean V-measure: {self.mean_v_measure*100:.2f}%",
            f"  Mean |ΔSpk|   : {self.mean_speaker_count_error:+.2f}",
            "─" * 60,
            "  Per-file DER:",
        ]
        for r in self.files:
            lines.append(f"    {r.file_id:<30s}  DER={r.der*100:.2f}%  "
                         f"spk: ref={r.ref_n_speakers} hyp={r.hyp_n_speakers}")
        lines.append("═" * 60)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "corpus_der": self.corpus_der,
            "corpus_jer": self.corpus_jer,
            "mean_coverage": self.mean_coverage,
            "mean_purity": self.mean_purity,
            "mean_f_measure": self.mean_f_measure,
            "mean_v_measure": self.mean_v_measure,
            "mean_speaker_count_error": self.mean_speaker_count_error,
            "n_files": self.n_files,
            "files": [r.to_dict() for r in self.files],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def batch_evaluate(
    ref_hyp_pairs: Sequence[Tuple[List[Segment], List[Segment]]],
    cfg: Optional[EvalConfig] = None,
    file_ids: Optional[List[str]] = None,
) -> BatchEvalReport:
    """Evaluate multiple reference/hypothesis pairs and return corpus-level metrics."""
    if cfg is None:
        cfg = EvalConfig()

    reports: List[EvalReport] = []
    for i, (ref, hyp) in enumerate(ref_hyp_pairs):
        fid = (file_ids[i] if file_ids and i < len(file_ids) else f"file_{i:03d}")
        try:
            r = evaluate(ref, hyp, cfg=cfg, file_id=fid)
        except Exception as e:
            logger.error(f"Evaluation failed for {fid}: {e}")
            continue
        reports.append(r)

    if not reports:
        return BatchEvalReport()

    total_num = sum(
        r.missed_speech_sec + r.false_alarm_sec + r.speaker_confusion_sec
        for r in reports
    )
    total_den = sum(r.total_ref_speech_sec for r in reports)
    corpus_der = total_num / total_den if total_den > 0 else 0.0

    return BatchEvalReport(
        files=reports,
        corpus_der=round(corpus_der, 6),
        corpus_jer=round(float(np.mean([r.jer for r in reports])), 6),
        mean_coverage=round(float(np.mean([r.coverage for r in reports])), 6),
        mean_purity=round(float(np.mean([r.purity for r in reports])), 6),
        mean_f_measure=round(float(np.mean([r.f_measure for r in reports])), 6),
        mean_v_measure=round(float(np.mean([r.v_measure for r in reports])), 6),
        mean_speaker_count_error=round(
            float(np.mean([r.speaker_count_error for r in reports])), 3),
        n_files=len(reports),
    )


def batch_evaluate_from_rttms(
    rttm_pairs: Sequence[Tuple[str, str]],
    cfg: Optional[EvalConfig] = None,
) -> BatchEvalReport:
    """Convenience: load (ref_rttm, hyp_rttm) path pairs and batch-evaluate."""
    pairs: List[Tuple[List[Segment], List[Segment]]] = []
    file_ids: List[str] = []
    for ref_path, hyp_path in rttm_pairs:
        try:
            pairs.append((load_rttm(ref_path), load_rttm(hyp_path)))
            file_ids.append(Path(ref_path).stem)
        except Exception as e:
            logger.error(f"Could not load RTTM pair ({ref_path}, {hyp_path}): {e}")
    return batch_evaluate(pairs, cfg=cfg, file_ids=file_ids)


# ══════════════════════════════════════════════════════════════════════════════
# Batch reference-free evaluation
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class BatchIntrinsicReport:
    """Aggregate reference-free metrics across a corpus."""
    files: List[IntrinsicEvalReport] = field(default_factory=list)
    mean_silhouette: float = 0.0
    mean_davies_bouldin: float = 0.0
    mean_speaker_change_rate: float = 0.0
    mean_temporal_consistency: float = 0.0
    mean_n_speakers: float = 0.0
    n_files: int = 0

    def summary(self) -> str:
        lines = [
            "═" * 60,
            f"  VoiceSplit v3 — Batch Reference-Free Eval  ({self.n_files} files)",
            "═" * 60,
            f"  Mean silhouette     : {self.mean_silhouette:+.4f}",
            f"  Mean Davies-Bouldin : {self.mean_davies_bouldin:.4f}",
            f"  Mean speaker chg rt : {self.mean_speaker_change_rate*100:.2f}%",
            f"  Mean temp. consist. : {self.mean_temporal_consistency*100:.2f}%",
            f"  Mean n_speakers     : {self.mean_n_speakers:.2f}",
            "─" * 60,
        ]
        for r in self.files:
            lines.append(
                f"    {r.file_id:<28s}  n_spk={r.n_speakers}  "
                f"sil={r.silhouette_score:+.3f}  DB={r.davies_bouldin_index:.3f}"
            )
        lines.append("═" * 60)
        return "\n".join(lines)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(
            {"files": [r.to_dict() for r in self.files],
             "mean_silhouette": self.mean_silhouette,
             "mean_davies_bouldin": self.mean_davies_bouldin,
             "mean_speaker_change_rate": self.mean_speaker_change_rate,
             "mean_temporal_consistency": self.mean_temporal_consistency,
             "mean_n_speakers": self.mean_n_speakers,
             "n_files": self.n_files},
            indent=indent,
        )


def batch_evaluate_intrinsic(
    hyp_segs_list: Sequence[List[Segment]],
    embeddings_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    labels_list: Optional[Sequence[Optional[np.ndarray]]] = None,
    file_ids: Optional[List[str]] = None,
) -> BatchIntrinsicReport:
    """
    Reference-free batch evaluation.

    Parameters
    ----------
    hyp_segs_list   : one List[Segment] per file
    embeddings_list : optional per-file embeddings arrays
    labels_list     : optional per-file label arrays (must pair with embeddings_list)
    file_ids        : optional file labels

    Returns
    -------
    BatchIntrinsicReport
    """
    reports: List[IntrinsicEvalReport] = []
    N = len(hyp_segs_list)
    for i in range(N):
        fid = (file_ids[i] if file_ids and i < len(file_ids) else f"file_{i:03d}")
        E = embeddings_list[i] if embeddings_list else None
        L = labels_list[i] if labels_list else None
        try:
            r = evaluate_intrinsic(
                hyp_segs=hyp_segs_list[i],
                embeddings=E,
                labels=L,
                file_id=fid,
            )
        except Exception as e:
            logger.error(f"Intrinsic eval failed for {fid}: {e}")
            continue
        reports.append(r)

    if not reports:
        return BatchIntrinsicReport()

    sil_vals = [r.silhouette_score for r in reports if r.embeddings_available]
    db_vals  = [r.davies_bouldin_index for r in reports if r.embeddings_available]
    return BatchIntrinsicReport(
        files=reports,
        mean_silhouette=round(float(np.mean(sil_vals)) if sil_vals else 0.0, 6),
        mean_davies_bouldin=round(float(np.mean(db_vals)) if db_vals else 0.0, 6),
        mean_speaker_change_rate=round(float(np.mean([r.speaker_change_rate for r in reports])), 6),
        mean_temporal_consistency=round(float(np.mean([r.temporal_consistency for r in reports])), 6),
        mean_n_speakers=round(float(np.mean([r.n_speakers for r in reports])), 3),
        n_files=len(reports),
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="eval_framework",
        description="VoiceSplit v3 — Diarization Evaluation Framework",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    sub = p.add_subparsers(dest="command", required=True)

    # ── single (supervised) ──────────────────────────────────────────────
    single = sub.add_parser("single", help="Supervised eval: one ref/hyp RTTM pair")
    single.add_argument("--reference",  "-r", required=True, help="Reference RTTM file")
    single.add_argument("--hypothesis", "-H", required=True, help="Hypothesis RTTM file")
    single.add_argument("--collar",    "-c", type=float, default=0.25)
    single.add_argument("--frame-step", "-f", type=float, default=0.01)
    single.add_argument("--output",    "-o", default=None)
    single.add_argument("--verbose",   "-v", action="store_true")

    # ── batch (supervised) ───────────────────────────────────────────────
    batch = sub.add_parser("batch", help="Supervised batch eval from RTTM directories")
    batch.add_argument("--ref-dir",  required=True)
    batch.add_argument("--hyp-dir",  required=True)
    batch.add_argument("--collar",   type=float, default=0.25)
    batch.add_argument("--frame-step", type=float, default=0.01)
    batch.add_argument("--output",   default=None)
    batch.add_argument("--verbose",  action="store_true")

    # ── intrinsic (reference-free) ───────────────────────────────────────
    intrinsic = sub.add_parser(
        "intrinsic",
        help=(
            "Reference-free eval from hypothesis RTTM only.\n"
            "Computes structural + (optionally) embedding-based cluster metrics."
        ),
    )
    intrinsic.add_argument("--hypothesis", "-H", required=True,
                           help="Hypothesis RTTM file")
    intrinsic.add_argument("--embeddings", "-e", default=None,
                           help="Path to .npy file containing [N×D] segment embeddings")
    intrinsic.add_argument("--labels", "-l", default=None,
                           help="Path to .npy file containing [N] integer cluster labels")
    intrinsic.add_argument("--output", "-o", default=None)
    intrinsic.add_argument("--verbose", "-v", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> None:
    p = _build_cli()
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "single":
        cfg = EvalConfig(collar=args.collar, frame_step=args.frame_step)
        ref_segs = load_rttm(args.reference)
        hyp_segs = load_rttm(args.hypothesis)
        report   = evaluate(ref_segs, hyp_segs, cfg=cfg,
                             file_id=Path(args.reference).stem)
        print(report.summary())
        if args.output:
            Path(args.output).write_text(report.to_json())
            print(f"\nReport written to: {args.output}")

    elif args.command == "batch":
        cfg = EvalConfig(collar=args.collar, frame_step=args.frame_step)
        ref_dir = Path(args.ref_dir)
        hyp_dir = Path(args.hyp_dir)
        pairs: List[Tuple[str, str]] = []
        for ref_rttm in sorted(ref_dir.glob("*.rttm")):
            hyp_rttm = hyp_dir / ref_rttm.name
            if hyp_rttm.exists():
                pairs.append((str(ref_rttm), str(hyp_rttm)))
            else:
                logger.warning(f"No hypothesis for {ref_rttm.name} — skipping")

        if not pairs:
            print("ERROR: No matching RTTM pairs found.", file=sys.stderr)
            sys.exit(1)

        report = batch_evaluate_from_rttms(pairs, cfg=cfg)
        print(report.summary())
        if args.output:
            Path(args.output).write_text(report.to_json())
            print(f"\nBatch report written to: {args.output}")

    elif args.command == "intrinsic":
        hyp_segs = load_rttm(args.hypothesis)

        embeddings = None
        labels = None
        if args.embeddings:
            embeddings = np.load(args.embeddings)
            logger.info(f"Embeddings loaded: {embeddings.shape}")
        if args.labels:
            labels = np.load(args.labels)
            logger.info(f"Labels loaded: {labels.shape}")

        report = evaluate_intrinsic(
            hyp_segs=hyp_segs,
            embeddings=embeddings,
            labels=labels,
            file_id=Path(args.hypothesis).stem,
        )
        print(report.summary())
        if args.output:
            Path(args.output).write_text(report.to_json())
            print(f"\nIntrinsic report written to: {args.output}")


if __name__ == "__main__":
    main()