"""Shared data contracts and hotcue palette for mixxx-auto-cue."""

from __future__ import annotations

from dataclasses import dataclass

HOTCUE_SLOTS: dict[int, tuple[str, int]] = {
    0: ("Intro", 0x22C55E),
    1: ("Build 1", 0xEAB308),
    2: ("DROP 1", 0xEF4444),
    3: ("Break", 0x3B82F6),
    4: ("Build 2", 0xF97316),
    5: ("DROP 2", 0xEC4899),
    6: ("Switch", 0x06B6D4),
    7: ("Outro", 0xA855F7),
}


@dataclass(slots=True)
class HotcueSpec:
    """Represents a single Mixxx hotcue placement."""

    slot: int
    label: str
    color: int
    time_sec: float
    frame: int
    position: int
    bar_index: int
    grid_error_ms: float = 0.0
    bass_energy: float = 0.0


@dataclass(slots=True)
class TrackAnalysis:
    """Beatgrid and hotcue analysis results for one Mixxx library track."""

    track_id: int
    title: str
    artist: str | None
    path: str
    samplerate: int
    duration_sec: float
    bpm: float
    first_beat_frame: int
    first_beat_sec: float
    hotcues: list[HotcueSpec]
    old_bpm: float | None = None
    method: str = "beat_this+kick"
    confidence: float = 1.0


__all__ = ["HOTCUE_SLOTS", "HotcueSpec", "TrackAnalysis"]
