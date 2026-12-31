"""Synthetic audio verification tests for mixxx_auto_cue.analyzer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mixxx_auto_cue.analyzer import _fit_constant_tempo, analyze_track


def _add_kick(buf: np.ndarray, start_sec: float, sr: int, amp: float = 0.85, base_hz: float = 60.0) -> None:
    """Synthesize a crisp sub-bass kick starting exactly at start_sec."""
    dur_sec = 0.22
    n = int(round(dur_sec * sr))
    i0 = int(round(start_sec * sr))
    if i0 < 0 or i0 >= len(buf):
        return
    i1 = min(len(buf), i0 + n)
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    # Fast pitch sweep from 160 Hz down to base_hz + sharp exponential attack
    inst_freq = base_hz + 100.0 * np.exp(-t / 0.018)
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / sr
    env = np.exp(-t / 0.075)
    # Minimal click transient for front-edge sharpness
    click = 0.25 * np.exp(-t / 0.003)
    buf[i0:i1] += (amp * env * np.sin(phase) + amp * click * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)


def _add_hihat_or_snare(
    buf: np.ndarray,
    start_sec: float,
    sr: int,
    rng: np.random.Generator,
    amp: float = 0.25,
    decay_sec: float = 0.045,
) -> None:
    """Synthesize a high-frequency noise burst (hi-hat / snare / riser hit)."""
    dur_sec = decay_sec * 4.0
    n = int(round(dur_sec * sr))
    i0 = int(round(start_sec * sr))
    if i0 < 0 or i0 >= len(buf):
        return
    i1 = min(len(buf), i0 + n)
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    noise = rng.standard_normal(i1 - i0)
    # Simple first-difference high-pass tilt so energy sits cleanly above 4 kHz
    hp = np.diff(noise, prepend=0.0)
    env = np.exp(-t / decay_sec)
    buf[i0:i1] += (amp * env * hp).astype(np.float32)


def _add_sub_note(buf: np.ndarray, start_sec: float, dur_sec: float, sr: int, freq: float, amp: float) -> None:
    """Add a sustained sub-bass sine tone."""
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(buf), int(round((start_sec + dur_sec) * sr)))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    fade = np.minimum(1.0, t / 0.015) * np.minimum(1.0, (t[-1] - t) / 0.015)
    buf[i0:i1] += (amp * fade * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _add_pad_chord(buf: np.ndarray, start_sec: float, dur_sec: float, sr: int, freqs: tuple[float, ...], amp: float) -> None:
    """Add a mid-range harmonic pad chord."""
    i0 = max(0, int(round(start_sec * sr)))
    i1 = min(len(buf), int(round((start_sec + dur_sec) * sr)))
    if i1 <= i0:
        return
    t = np.arange(i1 - i0, dtype=np.float64) / sr
    wave = np.zeros_like(t)
    for f in freqs:
        wave += np.sin(2.0 * np.pi * f * t)
    wave /= max(1, len(freqs))
    buf[i0:i1] += (amp * wave).astype(np.float32)


def _circular_dist_sec(a: float, b: float, mod: float) -> float:
    """Shortest signed distance between a and b modulo mod."""
    return ((a - b + 0.5 * mod) % mod) - 0.5 * mod


def _make_edm_128_wav(out_path: Path, sr: int = 44100, first_beat: float = 0.750) -> Path:
    """Build a 72-bar 128.0 BPM EDM track with distinct Intro/Build/Drop/Break/Outro."""
    bpm = 128.0
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur
    n_bars = 72
    total_sec = first_beat + n_bars * bar_dur + 0.5
    rng = np.random.default_rng(128)
    y = np.zeros(int(round(total_sec * sr)), dtype=np.float32)

    for b in range(n_bars):
        b_start = first_beat + b * bar_dur
        if 0 <= b < 8:
            # Intro: light 4/4 kick + soft chord
            for beat in range(4):
                _add_kick(y, b_start + beat * beat_dur, sr, amp=0.22)
            _add_pad_chord(y, b_start, bar_dur, sr, (220.0, 261.63, 329.63), amp=0.05)
        elif 8 <= b < 16:
            # Build 1: no sub-bass, rising snare/hi-hat roll
            frac = (b - 8) / 7.0
            subdiv = 2 if b < 12 else 4
            for step in range(4 * subdiv):
                _add_hihat_or_snare(
                    y,
                    b_start + step * (beat_dur / subdiv),
                    sr,
                    rng,
                    amp=0.10 + 0.22 * frac,
                    decay_sec=0.032,
                )
            _add_pad_chord(y, b_start, bar_dur, sr, (246.94, 293.66, 369.99), amp=0.08 + 0.06 * frac)
        elif 16 <= b < 32:
            # DROP 1: heavy kick + sustained sub-bass + bright hats + chords
            for beat in range(4):
                _add_kick(y, b_start + beat * beat_dur, sr, amp=0.90)
                _add_hihat_or_snare(y, b_start + (beat + 0.5) * beat_dur, sr, rng, amp=0.18, decay_sec=0.03)
            _add_sub_note(y, b_start, bar_dur, sr, freq=55.0 if (b % 2 == 0) else 49.0, amp=0.45)
            _add_pad_chord(y, b_start, bar_dur, sr, (220.0, 329.63, 440.0), amp=0.14)
        elif 32 <= b < 40:
            # Breakdown: soft pad only (dramatic valley)
            _add_pad_chord(y, b_start, bar_dur, sr, (174.61, 220.0, 261.63), amp=0.07)
        elif 40 <= b < 48:
            # Build 2: rising snare/hat roll, no sub-bass
            frac = (b - 40) / 7.0
            subdiv = 2 if b < 44 else 4
            for step in range(4 * subdiv):
                _add_hihat_or_snare(
                    y,
                    b_start + step * (beat_dur / subdiv),
                    sr,
                    rng,
                    amp=0.10 + 0.24 * frac,
                    decay_sec=0.032,
                )
            _add_pad_chord(y, b_start, bar_dur, sr, (261.63, 329.63, 392.0), amp=0.09 + 0.06 * frac)
        elif 48 <= b < 64:
            # DROP 2: heavy kick + sub-bass + hats
            for beat in range(4):
                _add_kick(y, b_start + beat * beat_dur, sr, amp=0.92)
                _add_hihat_or_snare(y, b_start + (beat + 0.5) * beat_dur, sr, rng, amp=0.20, decay_sec=0.03)
            _add_sub_note(y, b_start, bar_dur, sr, freq=55.0 if (b % 2 == 0) else 61.74, amp=0.47)
            _add_pad_chord(y, b_start, bar_dur, sr, (246.94, 329.63, 493.88), amp=0.15)
        else:
            # Outro: sparse soft kick fade
            fade = max(0.25, 1.0 - (b - 64) / 8.0)
            for beat in range(4):
                _add_kick(y, b_start + beat * beat_dur, sr, amp=0.20 * fade)
            _add_pad_chord(y, b_start, bar_dur, sr, (220.0, 261.63, 329.63), amp=0.04 * fade)

    y = np.clip(y, -0.98, 0.98)
    sf.write(str(out_path), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    return out_path


def _make_hiphop_92_wav(out_path: Path, sr: int = 44100, first_beat: float = 0.500) -> Path:
    """Build a 48-bar 92.0 BPM Hip-Hop boom-bap track."""
    bpm = 92.0
    beat_dur = 60.0 / bpm
    bar_dur = 4.0 * beat_dur
    n_bars = 48
    total_sec = first_beat + n_bars * bar_dur + 0.5
    rng = np.random.default_rng(92)
    y = np.zeros(int(round(total_sec * sr)), dtype=np.float32)

    for b in range(n_bars):
        b_start = first_beat + b * bar_dur
        if 0 <= b < 8:
            # Intro: light hats + gentle pad
            for beat in range(4):
                _add_hihat_or_snare(y, b_start + beat * beat_dur, sr, rng, amp=0.09, decay_sec=0.022)
            _add_pad_chord(y, b_start, bar_dur, sr, (196.0, 246.94, 293.66), amp=0.05)
        elif 8 <= b < 12:
            # Build 1: snare build, no sub-bass
            for step in range(8):
                _add_hihat_or_snare(y, b_start + step * 0.5 * beat_dur, sr, rng, amp=0.16, decay_sec=0.04)
            _add_pad_chord(y, b_start, bar_dur, sr, (220.0, 261.63, 329.63), amp=0.08)
        elif 12 <= b < 24:
            # DROP 1 / Hook: boom-bap kick on 0 and 2, snare on 1 and 3, heavy sub
            _add_kick(y, b_start + 0.0 * beat_dur, sr, amp=0.92, base_hz=58.0)
            _add_kick(y, b_start + 2.0 * beat_dur, sr, amp=0.80, base_hz=58.0)
            _add_hihat_or_snare(y, b_start + 1.0 * beat_dur, sr, rng, amp=0.25, decay_sec=0.055)
            _add_hihat_or_snare(y, b_start + 3.0 * beat_dur, sr, rng, amp=0.25, decay_sec=0.055)
            _add_sub_note(y, b_start, bar_dur, sr, freq=49.0 if (b % 2 == 0) else 55.0, amp=0.45)
            _add_pad_chord(y, b_start, bar_dur, sr, (196.0, 293.66, 392.0), amp=0.12)
        elif 24 <= b < 28:
            # Breakdown: soft pad only
            _add_pad_chord(y, b_start, bar_dur, sr, (164.81, 196.0, 246.94), amp=0.06)
        elif 28 <= b < 32:
            # Build 2: hats + snare riser
            for step in range(8):
                _add_hihat_or_snare(y, b_start + step * 0.5 * beat_dur, sr, rng, amp=0.17, decay_sec=0.04)
        elif 32 <= b < 44:
            # DROP 2 / Final Hook
            _add_kick(y, b_start + 0.0 * beat_dur, sr, amp=0.94, base_hz=58.0)
            _add_kick(y, b_start + 2.0 * beat_dur, sr, amp=0.82, base_hz=58.0)
            _add_hihat_or_snare(y, b_start + 1.0 * beat_dur, sr, rng, amp=0.26, decay_sec=0.055)
            _add_hihat_or_snare(y, b_start + 3.0 * beat_dur, sr, rng, amp=0.26, decay_sec=0.055)
            _add_sub_note(y, b_start, bar_dur, sr, freq=55.0 if (b % 2 == 0) else 49.0, amp=0.46)
            _add_pad_chord(y, b_start, bar_dur, sr, (220.0, 293.66, 440.0), amp=0.13)
        else:
            # Outro
            _add_pad_chord(y, b_start, bar_dur, sr, (196.0, 246.94, 293.66), amp=0.05)

    y = np.clip(y, -0.98, 0.98)
    sf.write(str(out_path), np.stack([y, y], axis=1), sr, subtype="PCM_16")
    return out_path


def test_edm_128_bpm_beatgrid_and_drops(tmp_path: Path) -> None:
    wav_path = _make_edm_128_wav(tmp_path / "edm_128.wav", sr=44100, first_beat=0.750)
    res = analyze_track(
        path=wav_path,
        samplerate=44100,
        track_id=101,
        title="Synthetic 128 EDM",
        artist="TestBot",
        model_path=None,
    )

    assert res.method == "librosa+kick"
    assert abs(res.bpm - 128.0) <= 0.1, f"Expected ~128.0 BPM, got {res.bpm}"

    bar_dur = 4.0 * 60.0 / 128.0
    phase_err_ms = abs(_circular_dist_sec(res.first_beat_sec, 0.750, bar_dur)) * 1000.0
    assert phase_err_ms <= 6.0, f"first_beat_sec={res.first_beat_sec:.6f}s off by {phase_err_ms:.2f}ms (mod bar_dur={bar_dur:.4f}s)"

    by_slot = {hc.slot: hc for hc in res.hotcues}
    assert 2 in by_slot, f"Missing DROP 1 in hotcues: {res.hotcues}"
    assert 5 in by_slot, f"Missing DROP 2 in hotcues: {res.hotcues}"

    # Verify DROP 1 & DROP 2 within +-1 bar of bars 16 and 48 (accounting for first_beat_sec rounding)
    drop1_bar_abs = round((by_slot[2].time_sec - 0.750) / bar_dur)
    drop2_bar_abs = round((by_slot[5].time_sec - 0.750) / bar_dur)
    assert abs(drop1_bar_abs - 16) <= 1, f"DROP 1 landed at abs bar {drop1_bar_abs} (expected 16)"
    assert abs(drop2_bar_abs - 48) <= 1, f"DROP 2 landed at abs bar {drop2_bar_abs} (expected 48)"

    # Verify hotcue ordering, spacing, stereo position math, and sub-0.05ms grid lock
    ordered = sorted(res.hotcues, key=lambda c: c.slot)
    for idx, hc in enumerate(ordered):
        assert hc.grid_error_ms < 0.05, f"Slot {hc.slot} grid error {hc.grid_error_ms:.4f}ms >= 0.05ms"
        frame_float = res.first_beat_frame + (hc.bar_index * 4) * res.samplerate * 60.0 / res.bpm
        assert hc.position == int(round(2.0 * frame_float))
        if idx > 0:
            prev = ordered[idx - 1]
            assert hc.bar_index - prev.bar_index >= 4, (
                f"Hotcues {prev.label} (bar {prev.bar_index}) and {hc.label} (bar {hc.bar_index}) too close"
            )
            assert hc.time_sec > prev.time_sec


def test_hiphop_92_bpm_beatgrid_and_cues(tmp_path: Path) -> None:
    wav_path = _make_hiphop_92_wav(tmp_path / "hiphop_92.wav", sr=44100, first_beat=0.500)
    res = analyze_track(
        path=wav_path,
        samplerate=44100,
        track_id=102,
        title="Synthetic 92 HipHop",
        artist="TestMC",
        model_path=None,
    )

    assert res.method == "librosa+kick"
    assert abs(res.bpm - 92.0) <= 0.1, f"Expected ~92.0 BPM, got {res.bpm}"

    bar_dur = 4.0 * 60.0 / 92.0
    phase_err_ms = abs(_circular_dist_sec(res.first_beat_sec, 0.500, bar_dur)) * 1000.0
    assert phase_err_ms <= 6.0, f"first_beat_sec={res.first_beat_sec:.6f}s off by {phase_err_ms:.2f}ms"

    assert len(res.hotcues) >= 4
    ordered = sorted(res.hotcues, key=lambda c: c.slot)
    for idx, hc in enumerate(ordered):
        assert hc.grid_error_ms < 0.05
        if idx > 0:
            assert hc.bar_index - ordered[idx - 1].bar_index >= 4
            assert hc.time_sec > ordered[idx - 1].time_sec


def test_fit_constant_tempo_bimodal_dubstep_beats() -> None:
    """Bimodal half-time (70 BPM) + full-time (140 BPM) + noisy fast intro recovers 140.00 BPM."""
    rng = np.random.default_rng(206)
    p140 = 60.0 / 140.0  # 0.428571s
    p70 = 60.0 / 70.0    # 0.857143s
    anchor = 1.234

    # Noisy fast intro/riser ticks (300 BPM / 0.26-0.36s) pushing median(valid_dts) into the empty valley
    intro_dts = rng.uniform(0.26, 0.36, size=70)
    intro_beats = np.cumsum(intro_dts)

    # Full-time 140 BPM build/drop section aligned to anchor
    k_full = np.arange(70, 130)
    full_beats = anchor + k_full * p140 + rng.normal(0.0, 0.004, size=k_full.size)

    # Half-time 70 BPM dubstep drop section aligned to the SAME 140 BPM grid (even k)
    k_half = np.arange(130, 390, 2)  # 130 beats at 0.857s spacing
    half_beats = anchor + k_half * p140 + rng.normal(0.0, 0.004, size=k_half.size)

    beats = np.sort(np.concatenate([intro_beats, full_beats, half_beats]))
    dts = np.diff(beats)
    valid_dts = dts[(dts > 0.25) & (dts < 1.5)]
    dt_med = float(np.median(valid_dts))
    # Verify test genuinely reproduces the empty-valley median trap between 140 BPM and 70 BPM
    assert 0.50 <= dt_med <= 0.75, f"Expected median in valley [0.50, 0.75], got {dt_med:.3f}s"
    assert np.sum((valid_dts >= 0.50) & (valid_dts <= 0.75)) == 0
    assert np.sum(np.abs(valid_dts - p70) < 0.05) >= 120
    assert np.sum(np.abs(valid_dts - p140) < 0.05) >= 50

    bpm, _, inlier_ratio = _fit_constant_tempo(beats)
    assert abs(bpm - 140.0) <= 0.1, f"Expected 140.00 ± 0.1 BPM on bimodal dubstep beats, got {bpm:.4f}"
    # 190 real 140/70 BPM beats match out of 260 total (~0.73+ inliers)
    assert inlier_ratio >= 0.72, f"Expected high inlier_ratio on bimodal beats, got {inlier_ratio:.3f}"
