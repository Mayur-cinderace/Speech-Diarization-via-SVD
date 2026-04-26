"""
transcript_formatter.py — Speaker-Labelled Dialogue Formatter
==============================================================
Converts the frame-level speaker labels produced by diarization_engine.py
into a clean, human-readable transcript:

    Speaker 1: [00:00 – 00:04]
    Speaker 2: [00:04 – 00:09]
    Speaker 1: [00:09 – 00:15]
    ...

It also returns a structured list of turn dicts (for JSON export / API use).

USAGE — programmatic:
    from transcript_formatter import build_transcript, TranscriptConfig
    turns  = build_transcript(labels_frame, sample_rate=16000, hop_length=160)
    text   = format_transcript_text(turns)

USAGE — from a DiarizationResult:
    from transcript_formatter import transcript_from_result
    text = transcript_from_result(result, labels_frame, cfg)
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any

import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class TranscriptConfig:
    sample_rate: int = 16_000
    hop_length: int = 160           # must match EngineConfig.hop_length

    # Merge consecutive turns from the same speaker if the gap is shorter
    # than this many seconds (avoids fragmented micro-turns from smoothing noise).
    merge_gap_sec: float = 0.3

    # Discard turns shorter than this (likely artefacts).
    min_turn_sec: float = 0.2

    # Speaker label style: "Speaker 1", "Speaker 2", …
    # Override with a dict like {0: "Alice", 1: "Bob"} for named speakers.
    speaker_names: Optional[Dict[int, str]] = None

    # Timestamp format: "hms" → "00:01:23", "ms" → "01:23", "sec" → "83.4s"
    timestamp_format: str = "ms"


# ══════════════════════════════════════════════════════════════════════════════
# Data types
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Turn:
    speaker_id: int          # 0-indexed
    speaker_label: str       # "Speaker 1", "Alice", …
    start_sec: float
    end_sec: float

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speaker_id":    self.speaker_id,
            "speaker_label": self.speaker_label,
            "start_sec":     round(self.start_sec, 3),
            "end_sec":       round(self.end_sec, 3),
            "duration_sec":  round(self.duration_sec, 3),
        }


# ══════════════════════════════════════════════════════════════════════════════
# Core builder
# ══════════════════════════════════════════════════════════════════════════════

def _speaker_name(speaker_id: int, cfg: TranscriptConfig) -> str:
    if cfg.speaker_names and speaker_id in cfg.speaker_names:
        return cfg.speaker_names[speaker_id]
    return f"Speaker {speaker_id + 1}"


def _fmt_time(sec: float, fmt: str) -> str:
    sec = max(0.0, sec)
    if fmt == "sec":
        return f"{sec:.1f}s"
    total_s = int(sec)
    ms = int((sec - total_s) * 10)
    minutes, seconds = divmod(total_s, 60)
    if fmt == "ms":
        return f"{minutes:02d}:{seconds:02d}"
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def build_transcript(
    labels_frame: np.ndarray,
    cfg: Optional[TranscriptConfig] = None,
) -> List[Turn]:
    """
    Convert a frame-level speaker label array → list of Turn objects.

    Parameters
    ----------
    labels_frame : int ndarray [T]  — 0-indexed speaker id per frame
    cfg          : TranscriptConfig (defaults if None)

    Returns
    -------
    turns : List[Turn] in chronological order
    """
    if cfg is None:
        cfg = TranscriptConfig()

    frame_dur = cfg.hop_length / cfg.sample_rate  # seconds per frame
    T = len(labels_frame)

    # ── 1. Raw runs ─────────────────────────────────────────────────────────
    raw_turns: List[Turn] = []
    i = 0
    while i < T:
        spk = int(labels_frame[i])
        j = i + 1
        while j < T and int(labels_frame[j]) == spk:
            j += 1
        start_sec = i * frame_dur
        end_sec = j * frame_dur
        raw_turns.append(Turn(
            speaker_id=spk,
            speaker_label=_speaker_name(spk, cfg),
            start_sec=start_sec,
            end_sec=end_sec,
        ))
        i = j

    # ── 2. Merge short same-speaker gaps ────────────────────────────────────
    merged: List[Turn] = []
    for turn in raw_turns:
        if (
            merged
            and merged[-1].speaker_id == turn.speaker_id
            and (turn.start_sec - merged[-1].end_sec) <= cfg.merge_gap_sec
        ):
            # Extend the previous turn
            merged[-1] = Turn(
                speaker_id=merged[-1].speaker_id,
                speaker_label=merged[-1].speaker_label,
                start_sec=merged[-1].start_sec,
                end_sec=turn.end_sec,
            )
        else:
            merged.append(turn)

    # ── 3. Drop sub-minimum turns ────────────────────────────────────────────
    final = [t for t in merged if t.duration_sec >= cfg.min_turn_sec]

    return final


# ══════════════════════════════════════════════════════════════════════════════
# Formatting
# ══════════════════════════════════════════════════════════════════════════════

def format_transcript_text(
    turns: List[Turn],
    cfg: Optional[TranscriptConfig] = None,
    include_timestamps: bool = True,
) -> str:
    """
    Render a list of turns as a plain-text transcript.

    Example output:
        Speaker 1: [00:00 – 00:04]
        Speaker 2: [00:04 – 00:09]
        Speaker 1: [00:09 – 00:15]

    When include_timestamps=False:
        Speaker 1:
        Speaker 2:
        Speaker 1:
    """
    if cfg is None:
        cfg = TranscriptConfig()

    lines: List[str] = []
    fmt = cfg.timestamp_format

    for turn in turns:
        if include_timestamps:
            ts = (
                f"[{_fmt_time(turn.start_sec, fmt)} – "
                f"{_fmt_time(turn.end_sec, fmt)}]"
            )
            lines.append(f"{turn.speaker_label}: {ts}")
        else:
            lines.append(f"{turn.speaker_label}:")

    return "\n".join(lines)


def format_transcript_json(turns: List[Turn]) -> List[Dict[str, Any]]:
    """Return a list of turn dicts suitable for JSON serialisation."""
    return [t.to_dict() for t in turns]


def format_transcript_rttm(turns: List[Turn], file_id: str = "audio") -> str:
    """
    Export turns in RTTM format (useful for evaluation with eval_framework).

    SPEAKER <file_id> 1 <onset> <duration> <NA> <NA> <speaker_label> <NA> <NA>
    """
    lines = []
    for t in turns:
        dur = round(t.duration_sec, 3)
        onset = round(t.start_sec, 3)
        lines.append(
            f"SPEAKER {file_id} 1 {onset} {dur} <NA> <NA> {t.speaker_label.replace(' ', '_')} <NA> <NA>"
        )
    return "\n".join(lines)


def format_transcript_srt(turns: List[Turn]) -> str:
    """
    Export turns as an SRT subtitle file (speaker labels as subtitles).
    """
    def _srt_time(sec: float) -> str:
        ms = int((sec % 1) * 1000)
        total_s = int(sec)
        minutes, seconds = divmod(total_s, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"

    blocks = []
    for i, turn in enumerate(turns, 1):
        blocks.append(
            f"{i}\n"
            f"{_srt_time(turn.start_sec)} --> {_srt_time(turn.end_sec)}\n"
            f"{turn.speaker_label}\n"
        )
    return "\n".join(blocks)


# ══════════════════════════════════════════════════════════════════════════════
# Convenience wrapper — works directly with DiarizationResult
# ══════════════════════════════════════════════════════════════════════════════

def transcript_from_labels(
    labels_frame: np.ndarray,
    sample_rate: int = 16_000,
    hop_length: int = 160,
    speaker_names: Optional[Dict[int, str]] = None,
    timestamp_format: str = "ms",
    include_timestamps: bool = True,
) -> Dict[str, Any]:
    """
    One-call convenience function.

    Returns a dict with:
        "turns"   : List[dict]    (structured, JSON-serialisable)
        "text"    : str           (plain-text dialogue)
        "rttm"    : str           (RTTM-format string)
        "srt"     : str           (SRT subtitle string)
        "n_turns" : int
    """
    cfg = TranscriptConfig(
        sample_rate=sample_rate,
        hop_length=hop_length,
        speaker_names=speaker_names,
        timestamp_format=timestamp_format,
    )
    turns = build_transcript(labels_frame, cfg)
    return {
        "turns":   format_transcript_json(turns),
        "text":    format_transcript_text(turns, cfg, include_timestamps=include_timestamps),
        "rttm":    format_transcript_rttm(turns),
        "srt":     format_transcript_srt(turns),
        "n_turns": len(turns),
    }
