"""Audio MIR analyzer: constant beatgrid, sub-ms kick-phase locking, and 8-slot hotcue placement."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from . import HOTCUE_SLOTS, HotcueSpec, TrackAnalysis

logger = logging.getLogger(__name__)

ANALYSIS_SR = 44100
FEATURE_SR = 22050
KICK_HOP = 128          # ~2.902 ms per frame at 44.1 kHz
KICK_WIN = 512          # ~11.6 ms Hann RMS window suppresses 60 Hz cycle ripple
FEATURE_HOP = 512       # ~23.22 ms per frame at 22.05 kHz
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "beat_this-final0.ckpt"

MIN_BPM = 72.0
MAX_BPM = 180.0
MIN_CUE_BAR_GAP = 4

_FALLBACK_SLOTS: dict[int, tuple[str, int]] = {
    0: ("Intro", 0x22C55E),
    1: ("Build 1", 0xEAB308),
    2: ("DROP 1", 0xEF4444),
    3: ("Break", 0x3B82F6),
    4: ("Build 2", 0xF97316),
    5: ("DROP 2", 0xEC4899),
    6: ("Switch", 0x06B6D4),
    7: ("Outro", 0xA855F7),
}

_TRACKER_LOCK = threading.Lock()
_TRACKER_CACHE: dict[str, Any] = {}


def _slot_label_color(slot: int) -> tuple[str, int]:
    """Read (label, color) from shared HOTCUE_SLOTS regardless of container shape."""
    entry: Any = None
    if isinstance(HOTCUE_SLOTS, dict):
        entry = HOTCUE_SLOTS.get(slot)
    elif isinstance(HOTCUE_SLOTS, (list, tuple)):
        if 0 <= slot < len(HOTCUE_SLOTS):
            item = HOTCUE_SLOTS[slot]
            if isinstance(item, dict):
                return str(item["label"]), int(item["color"])
            if len(item) == 3:
                return str(item[1]), int(item[2])
            if len(item) == 2:
                return str(item[0]), int(item[1])
    if isinstance(entry, dict):
        return str(entry["label"]), int(entry["color"])
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return str(entry[-2]), int(entry[-1])
    return _FALLBACK_SLOTS[slot]


def _get_beat_tracker(model_path: str | Path) -> Any:
    """Return a cached per-process File2Beats instance for the given checkpoint."""
    resolved = str(Path(model_path).expanduser().resolve())
    with _TRACKER_LOCK:
        tracker = _TRACKER_CACHE.get(resolved)
        if tracker is None:
            from beat_this.inference import File2Beats

            tracker = File2Beats(checkpoint_path=resolved, device="cpu", dbn=False)
            _TRACKER_CACHE[resolved] = tracker
        return tracker


def _resample_audio(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D float32 audio cleanly using soxr if available, else librosa."""
    if orig_sr == target_sr or y.size == 0:
        return np.ascontiguousarray(y, dtype=np.float32)
    try:
        import soxr

        return np.ascontiguousarray(soxr.resample(y, orig_sr, target_sr), dtype=np.float32)
    except Exception:
        return np.ascontiguousarray(
            librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr), dtype=np.float32
        )


def _load_audio_mono(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode audio once and return (y_44k, y_22k) as mono float32 arrays."""
    y_raw: np.ndarray
    sr_raw: int
    try:
        data, sr_raw = sf.read(str(path), dtype="float32", always_2d=True)
        y_raw = data.mean(axis=1)
    except Exception:
        # Fallback for codecs soundfile cannot decode directly (e.g. m4a/aac)
        y_raw, sr_raw = librosa.load(str(path), sr=ANALYSIS_SR, mono=True)
        y_raw = np.asarray(y_raw, dtype=np.float32)

    if y_raw.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    # Remove DC offset to keep sub-bass filter clean
    y_raw = y_raw - float(np.mean(y_raw))
    y_44k = _resample_audio(y_raw, int(sr_raw), ANALYSIS_SR)
    y_22k = _resample_audio(y_44k, ANALYSIS_SR, FEATURE_SR)
    return y_44k, y_22k


def _bandpass(y: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter safe for short signals."""
    nyq = 0.5 * sr
    lo = max(1.0 / nyq, low_hz / nyq)
    hi = min(0.99, high_hz / nyq)
    if lo >= hi or y.size < 32:
        return np.zeros_like(y, dtype=np.float32)
    sos = butter(order, [lo, hi], btype="bandpass", output="sos")
    padlen = min(3 * (2 * len(sos) + 1), y.size - 1)
    return sosfiltfilt(sos, y.astype(np.float64), padlen=padlen).astype(np.float32)


def _frame_rms(y: np.ndarray, win_len: int, hop_len: int) -> np.ndarray:
    """Centered Hann-weighted RMS envelope at hop_len resolution."""
    if y.size == 0:
        return np.zeros(1, dtype=np.float32)
    half = win_len // 2
    padded = np.pad(y.astype(np.float64), (half, half), mode="constant")
    n_frames = 1 + max(0, (len(y) - 1) // hop_len)
    window = np.hanning(win_len)
    win_norm = float(np.sum(window)) + 1e-12
    sq = padded * padded
    # Frame indices centered at k * hop_len
    starts = np.arange(n_frames) * hop_len
    # Compute via strided view when possible for speed & low memory
    max_start = len(sq) - win_len
    starts = np.clip(starts, 0, max(0, max_start))
    stride = sq.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        sq,
        shape=(n_frames, win_len),
        strides=(stride * hop_len, stride),
    ) if max_start >= (n_frames - 1) * hop_len else np.stack([sq[s : s + win_len] for s in starts])
    energy = (frames @ window) / win_norm
    return np.sqrt(np.maximum(energy, 0.0)).astype(np.float32)


def _compute_kick_envelope(y_44k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ripple-free Hilbert kick envelope, attack flux, and front-edge score at 44.1 kHz."""
    # 25-220 Hz captures real pitch-swept EDM/Hip-Hop kick attacks (150-220 Hz -> 45-65 Hz)
    y_kick = _bandpass(y_44k, ANALYSIS_SR, 25.0, 220.0, order=4)
    # Decimate 4x (11,025 Hz; Nyquist 5,512 Hz >> 220 Hz) for fast, ripple-free Hilbert envelope
    y_dec = y_kick[::4].astype(np.float64)
    if y_dec.size == 0:
        z = np.zeros(1, dtype=np.float64)
        return z, z, z
    env_full = np.abs(hilbert(y_dec))
    hop_d = max(1, KICK_HOP // 4)
    env = gaussian_filter1d(env_full[::hop_d], sigma=1.2)

    # Half-wave rectified positive attack derivative (linear + log blend so quiet intro kicks register)
    raw_flux = np.maximum(0.0, np.diff(env, prepend=env[0]))
    med = float(np.percentile(env, 50)) + 1e-6
    log_env = np.log1p(env / med)
    log_flux = np.maximum(0.0, np.diff(log_env, prepend=log_env[0]))

    p95_raw = float(np.percentile(raw_flux, 95)) + 1e-9
    p95_log = float(np.percentile(log_flux, 95)) + 1e-9
    flux = 0.65 * np.clip(raw_flux / p95_raw, 0.0, 4.0) + 0.35 * np.clip(log_flux / p95_log, 0.0, 4.0)
    flux = gaussian_filter1d(flux.astype(np.float64), sigma=0.7)

    fps = (ANALYSIS_SR / 4.0) / hop_d
    times = np.arange(len(flux), dtype=np.float64) / fps
    # Front-edge attack emphasis: flux(t) + 0.35 * flux(t + 5ms) - 0.15 * flux(t - 15ms)
    flux_p5 = np.interp(times + 0.005, times, flux, left=0.0, right=0.0)
    flux_m15 = np.interp(times - 0.015, times, flux, left=0.0, right=0.0)
    front_score = np.maximum(0.0, flux + 0.35 * flux_p5 - 0.15 * flux_m15)
    return env, flux, front_score


def _robust_normalize(arr: np.ndarray, low_pct: float = 5.0, high_pct: float = 95.0) -> np.ndarray:
    """Scale array to [0, 1] using robust percentiles."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    if hi - lo < 1e-9:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _track_beats_librosa(y_22k: np.ndarray, old_bpm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Fallback beat tracker combining sub-bass kick flux and full-band spectral flux."""
    hop = 256
    fps = FEATURE_SR / hop
    y_kick = _bandpass(y_22k, FEATURE_SR, 25.0, 150.0, order=4)
    kick_env = _frame_rms(y_kick, win_len=512, hop_len=hop)
    kick_flux = np.maximum(0.0, np.diff(kick_env, prepend=kick_env[0]))
    kick_flux = _robust_normalize(kick_flux, 10.0, 98.0)

    spec_env = librosa.onset.onset_strength(y=y_22k, sr=FEATURE_SR, hop_length=hop, aggregate=np.median)
    spec_env = _robust_normalize(spec_env, 10.0, 98.0)

    n = min(len(kick_flux), len(spec_env))
    onset_env = 0.65 * kick_flux[:n] + 0.35 * spec_env[:n]

    start_bpm = float(old_bpm) if old_bpm and MIN_BPM <= old_bpm <= MAX_BPM else 124.0
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=FEATURE_SR,
        hop_length=hop,
        start_bpm=start_bpm,
        tightness=140.0,
        units="frames",
    )
    beat_times = np.asarray(beat_frames, dtype=np.float64) / fps

    # Refine tempo using autocorrelation of kick_flux if beats look sparse
    if beat_times.size < 4:
        tempo_val = float(np.atleast_1d(tempo)[0]) if np.size(tempo) > 0 else start_bpm
        if not np.isfinite(tempo_val) or tempo_val <= 0:
            tempo_val = start_bpm
        while tempo_val < MIN_BPM:
            tempo_val *= 2.0
        while tempo_val > MAX_BPM:
            tempo_val /= 2.0
        period = 60.0 / tempo_val
        dur = len(y_22k) / FEATURE_SR
        beat_times = np.arange(0.0, dur, period, dtype=np.float64)
    return beat_times, np.array([], dtype=np.float64)


def _track_beats(
    path: Path,
    y_22k: np.ndarray,
    model_path: str | Path | None,
    old_bpm: float | None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Run neural beat_this tracker when available, falling back to librosa+kick."""
    if model_path is not None:
        mp = Path(model_path)
        if mp.is_file():
            try:
                from beat_this.inference import Audio2Beats

                tracker = _get_beat_tracker(mp)
                beats, downbeats = Audio2Beats.__call__(tracker, y_22k, FEATURE_SR)
                beats_arr = np.asarray(beats, dtype=np.float64)
                downbeats_arr = np.asarray(downbeats, dtype=np.float64)
                if beats_arr.size >= 4:
                    return np.sort(beats_arr), np.sort(downbeats_arr), "beat_this+kick"
                logger.warning("beat_this returned fewer than 4 beats for %s; falling back", path)
            except Exception as exc:
                logger.warning("beat_this failed for %s (%s); falling back to librosa", path, exc)
    beats_arr, downbeats_arr = _track_beats_librosa(y_22k, old_bpm=old_bpm)
    return np.sort(beats_arr), np.sort(downbeats_arr), "librosa+kick"


def _fit_constant_tempo(beats: np.ndarray) -> tuple[float, float, float]:
    """Estimate exact constant BPM, anchor beat phase, and inlier ratio via RANSAC-style linear fit."""
    if beats.size < 2:
        return 120.0, 0.0, 0.0

    dts = np.diff(beats)
    valid_dts = dts[(dts > 0.25) & (dts < 1.5)]
    if valid_dts.size == 0:
        return 120.0, float(beats[0]), 0.0

    min_period = 60.0 / MAX_BPM
    dt_med = float(np.median(valid_dts))

    # Build candidate initial periods to defeat bimodal beat intervals (e.g. half-time + full-time dubstep)
    raw_seeds: list[float] = [dt_med]
    bin_edges = np.arange(0.25, 1.50 + 0.025, 0.025)
    counts, _ = np.histogram(valid_dts, bins=bin_edges)
    peak_seeds: list[float] = []
    for b_idx in np.argsort(counts)[::-1]:
        if counts[b_idx] <= 0 or len(peak_seeds) >= 4:
            break
        center = 0.5 * float(bin_edges[b_idx] + bin_edges[b_idx + 1])
        local = valid_dts[np.abs(valid_dts - center) <= 0.03]
        if local.size == 0:
            continue
        p_local = float(np.median(local))
        if all(abs(p_local - existing) / existing > 0.015 for existing in peak_seeds):
            peak_seeds.append(p_local)
    raw_seeds.extend(peak_seeds)

    # Include half-periods so half-time (e.g. 70 BPM) and full-time (140 BPM) beats align on one integer grid
    expanded: list[float] = []
    for p in raw_seeds:
        expanded.append(p)
        if p * 0.5 >= 0.30:
            expanded.append(p * 0.5)

    # Restrict to <= MAX_BPM (avoid 2x harmonics artificially doubling tolerance) and deduplicate within 1.5%
    candidate_dts: list[float] = []
    for p in expanded:
        if p < min_period - 1e-6:
            continue
        if all(abs(p - c) / c > 0.015 for c in candidate_dts):
            candidate_dts.append(p)
    if not candidate_dts:
        fallback_p = dt_med
        while fallback_p < min_period - 1e-6:
            fallback_p *= 2.0
        candidate_dts.append(fallback_p)

    sample_indices = np.linspace(0, beats.size - 1, min(15, beats.size), dtype=int)

    def _evaluate_candidate(dt_cand: float) -> tuple[float, float, float, float]:
        # Multi-beat span median defeats beat-tracker frame quantization (beat_this 20ms, librosa 11.6ms)
        dt_init = dt_cand
        for span in (16, 8, 4):
            if beats.size > span + 8:
                span_dts = (beats[span:] - beats[:-span]) / float(span)
                valid_span = span_dts[np.abs(span_dts - dt_cand) <= 0.12 * dt_cand]
                if valid_span.size >= 4:
                    dt_init = float(np.median(valid_span))
                    break
        else:
            tight = valid_dts[np.abs(valid_dts - dt_cand) <= 0.10 * dt_cand]
            if tight.size >= 3:
                dt_init = float(np.median(tight))

        # Pick anchor beat with strongest local consensus
        best_inliers = np.array([], dtype=bool)
        best_k = np.array([], dtype=np.int64)
        for idx in sample_indices:
            b_ref = beats[idx]
            k = np.rint((beats - b_ref) / dt_init).astype(np.int64)
            residuals = np.abs(beats - (b_ref + k * dt_init))
            inliers = residuals <= 0.08 * dt_init
            if np.sum(inliers) > np.sum(best_inliers):
                best_inliers = inliers
                best_k = k

        if np.sum(best_inliers) >= 4:
            k_in = best_k[best_inliers].astype(np.float64)
            t_in = beats[best_inliers]
            if np.ptp(k_in) > 0:
                slope, intercept = np.polyfit(k_in, t_in, 1)
            else:
                slope, intercept = dt_init, float(np.median(t_in))
            if not np.isfinite(slope) or slope <= 0:
                slope, intercept = dt_init, float(beats[0])
            # Re-run one tighter refinement pass
            k_ref = np.rint((beats - intercept) / slope).astype(np.int64)
            res_ref = np.abs(beats - (intercept + k_ref * slope))
            inliers2 = res_ref <= 0.05 * slope
            if np.sum(inliers2) >= 4 and np.ptp(k_ref[inliers2]) > 0:
                slope2, intercept2 = np.polyfit(k_ref[inliers2].astype(np.float64), beats[inliers2], 1)
                if np.isfinite(slope2) and slope2 > 0:
                    slope, intercept = slope2, intercept2
                inlier_ratio = float(np.mean(inliers2))
            else:
                inlier_ratio = float(np.mean(best_inliers))
            period = float(slope)
            t0 = float(intercept % period)
        else:
            period = dt_init
            t0 = float(beats[0] % period)
            inlier_ratio = float(np.mean(np.abs(valid_dts - dt_init) <= 0.10 * dt_init))

        angles = 2.0 * np.pi * ((beats - t0) % period) / period
        circ_r = float(np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles))))
        return period, t0, inlier_ratio, circ_r

    best_period = candidate_dts[0]
    best_t0 = 0.0
    best_inlier_ratio = -1.0
    best_score = (-1.0, -1.0)
    for dt_cand in candidate_dts:
        period, t0, inlier_ratio, circ_r = _evaluate_candidate(dt_cand)
        if period < min_period * 0.995:
            continue
        score = (inlier_ratio, circ_r)
        if score > best_score:
            best_score = score
            best_period = period
            best_t0 = t0
            best_inlier_ratio = inlier_ratio

    if best_inlier_ratio < 0.0:
        best_period, best_t0, best_inlier_ratio, _ = _evaluate_candidate(candidate_dts[0])

    bpm = 60.0 / best_period
    # Fold octave strictly into [72, 180] BPM
    while bpm < MIN_BPM:
        bpm *= 2.0
    while bpm > MAX_BPM:
        bpm /= 2.0
    folded_period = 60.0 / bpm
    best_t0 = float(best_t0 % folded_period)
    return bpm, best_t0, best_inlier_ratio


def _circular_beat_phase(beats: np.ndarray, period: float) -> float:
    """Compute circular mean beat phase modulo period."""
    if beats.size == 0:
        return 0.0
    angles = 2.0 * np.pi * (beats % period) / period
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    if mean_angle < 0.0:
        mean_angle += 2.0 * np.pi
    return mean_angle * period / (2.0 * np.pi)


def _score_bpm_candidate(
    bpm: float,
    bpm_raw: float,
    beats: np.ndarray,
    front_score: np.ndarray,
    duration_sec: float,
    fps: float,
    times: np.ndarray,
) -> tuple[float, float, float]:
    """Score a constant BPM candidate by global kick-transient fold, drift consistency, and beat lock."""
    period = 60.0 / bpm
    n_bins = max(256, min(2048, int(round(period / 0.0005))))
    bin_phases = np.linspace(0.0, period, n_bins, endpoint=False)

    # Vectorized phase folding of kick attack curve across entire track
    n_beats_total = int(duration_sec / period)
    if n_beats_total < 4:
        return 0.0, 0.0, 1.0

    # Sample active beat indices (use every beat up to 600 beats for speed)
    k_all = np.arange(n_beats_total, dtype=np.float64)
    # Build coarse 1.0 ms phase profile for BPM scoring
    n_coarse = max(128, int(round(period / 0.001)))
    coarse_phases = np.linspace(0.0, period, n_coarse, endpoint=False)
    sample_t = coarse_phases[:, None] + k_all[None, :] * period
    valid = sample_t < duration_sec
    vals = np.interp(np.clip(sample_t, 0.0, max(0.0, duration_sec - 1e-6)), times, front_score, left=0.0, right=0.0)
    vals *= valid
    profile_all = vals.sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)
    mean_prof = float(np.mean(profile_all)) + 1e-9
    peak_idx = int(np.argmax(profile_all))
    peak_val = float(profile_all[peak_idx])
    snr = peak_val / mean_prof
    t0_best = float(coarse_phases[peak_idx])

    # Drift consistency: compare peak phase in first quarter vs last quarter of track
    q = max(4, n_beats_total // 4)
    prof_first = vals[:, :q].mean(axis=1)
    prof_last = vals[:, -q:].mean(axis=1)
    if float(np.max(prof_first)) > 1e-6 and float(np.max(prof_last)) > 1e-6:
        p1 = float(coarse_phases[int(np.argmax(prof_first))])
        p2 = float(coarse_phases[int(np.argmax(prof_last))])
        phase_diff = ((p2 - p1 + 0.5 * period) % period) - 0.5 * period
        drift_cons = math.cos(2.0 * math.pi * phase_diff / period)
    else:
        drift_cons = 0.0

    # Beat-tracker alignment score
    if beats.size >= 4:
        res = np.abs(((beats - t0_best + 0.5 * period) % period) - 0.5 * period)
        bt_score = float(np.mean(np.exp(-0.5 * (res / 0.020) ** 2)))
    else:
        bt_score = 0.5

    # Mild tie-break favoring exact studio integer / .5 BPM only within ±0.22 BPM
    bonus = 0.0
    if abs(bpm - bpm_raw) <= 0.22:
        if abs(bpm - round(bpm)) < 1e-6:
            bonus = 0.025
        elif abs(bpm * 2.0 - round(bpm * 2.0)) < 1e-6:
            bonus = 0.012

    # Combined score (normalized kick sharpness + drift lock + beat tracker consensus)
    kick_term = math.tanh(0.35 * max(0.0, snr - 1.0))
    total = (0.48 * kick_term + 0.24 * max(-1.0, drift_cons) + 0.28 * bt_score) * (1.0 + bonus)
    _ = (bin_phases, fps)
    return total, t0_best, snr


def _kick_comb_refine_bpm(
    bpm_center: float,
    front_score: np.ndarray,
    duration_sec: float,
    times: np.ndarray,
    half_span: float = 3.0,
) -> float:
    """Refine BPM directly on the 44.1 kHz kick attack curve to defeat hop-frame quantization."""
    def comb_snr(bpm_c: float) -> float:
        period = 60.0 / bpm_c
        n_beats_total = int(duration_sec / period)
        if n_beats_total < 4:
            return 0.0
        k_all = np.arange(n_beats_total, dtype=np.float64)
        n_coarse = max(128, int(round(period / 0.002)))
        coarse_phases = np.linspace(0.0, period, n_coarse, endpoint=False)
        sample_t = coarse_phases[:, None] + k_all[None, :] * period
        valid = sample_t < duration_sec
        vals = np.interp(
            np.clip(sample_t, 0.0, max(0.0, duration_sec - 1e-6)),
            times,
            front_score,
            left=0.0,
            right=0.0,
        )
        vals *= valid
        prof = vals.sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)
        mean_p = float(np.mean(prof)) + 1e-9
        return float(np.max(prof)) / mean_p

    lo = max(MIN_BPM, bpm_center - half_span)
    hi = min(MAX_BPM, bpm_center + half_span)
    coarse_grid = np.arange(lo, hi + 0.001, 0.25, dtype=np.float64)
    if coarse_grid.size == 0:
        return bpm_center
    coarse_scores = [comb_snr(float(b)) for b in coarse_grid]
    best_coarse = float(coarse_grid[int(np.argmax(coarse_scores))])

    f_lo = max(MIN_BPM, best_coarse - 0.35)
    f_hi = min(MAX_BPM, best_coarse + 0.35)
    fine_grid = np.arange(f_lo, f_hi + 0.001, 0.05, dtype=np.float64)
    fine_scores = [comb_snr(float(b)) for b in fine_grid]
    return float(fine_grid[int(np.argmax(fine_scores))])


def _select_constant_bpm(
    bpm_raw: float,
    beats: np.ndarray,
    front_score: np.ndarray,
    duration_sec: float,
    fps: float,
    times: np.ndarray,
    method: str = "beat_this+kick",
) -> tuple[float, float, float]:
    """Select exact constant BPM among raw/comb fit and studio-quantized integer/.5 candidates."""
    # Always comb-refine on the 44.1 kHz Hilbert kick envelope to defeat 20ms/11.6ms frame quantization
    span = 3.0 if method == "librosa+kick" else 2.5
    bpm_ref = _kick_comb_refine_bpm(bpm_raw, front_score, duration_sec, times, half_span=span)

    candidates: list[float] = [round(bpm_ref, 4)]
    if abs(bpm_raw - bpm_ref) > 0.05:
        candidates.append(round(bpm_raw, 4))
    for anchor in (bpm_ref, bpm_raw):
        int_bpm = float(round(anchor))
        half_bpm = float(round(anchor * 2.0) / 2.0)
        if MIN_BPM <= int_bpm <= MAX_BPM and abs(anchor - int_bpm) <= 0.35:
            candidates.append(int_bpm)
        if MIN_BPM <= half_bpm <= MAX_BPM and abs(anchor - half_bpm) <= 0.25:
            candidates.append(half_bpm)
    # Deduplicate keeping order
    unique_cands: list[float] = []
    for c in candidates:
        if all(abs(c - u) > 1e-5 for u in unique_cands):
            unique_cands.append(c)

    best_bpm = unique_cands[0]
    best_score = -1e9
    best_t0 = 0.0
    best_snr = 1.0
    for c in unique_cands:
        score, t0_c, snr_c = _score_bpm_candidate(c, bpm_ref, beats, front_score, duration_sec, fps, times)
        if score > best_score:
            best_score = score
            best_bpm = c
            best_t0 = t0_c
            best_snr = snr_c
    return best_bpm, best_t0, best_snr


def _refine_kick_phase(
    bpm: float,
    beats: np.ndarray,
    front_score: np.ndarray,
    times: np.ndarray,
    duration_sec: float,
    method: str,
) -> tuple[float, float]:
    """Sweep beat phase in 0.5 ms (then 0.05 ms) steps to lock onto the front edge of kicks."""
    period = 60.0 / bpm
    n_beats_total = int(duration_sec / period)
    if n_beats_total < 2:
        return 0.0, 1.0

    k_all = np.arange(n_beats_total, dtype=np.float64)

    def eval_phases(phases: np.ndarray) -> np.ndarray:
        sample_t = phases[:, None] + k_all[None, :] * period
        valid = sample_t < duration_sec
        vals = np.interp(
            np.clip(sample_t, 0.0, max(0.0, duration_sec - 1e-6)),
            times,
            front_score,
            left=0.0,
            right=0.0,
        )
        vals *= valid
        return vals.sum(axis=1) / np.maximum(valid.sum(axis=1), 1.0)

    # Full-period baseline mean for SNR computation
    full_grid = np.linspace(0.0, period, max(128, int(round(period / 0.002))), endpoint=False)
    full_vals = eval_phases(full_grid)
    baseline = float(np.mean(full_vals)) + 1e-9

    if method == "beat_this+kick" and beats.size >= 4:
        t0_anchor = _circular_beat_phase(beats, period)
        half_win = 0.08 * period
        offsets = np.arange(-half_win, half_win + 0.0005, 0.0005, dtype=np.float64)
        cand_phases = (t0_anchor + offsets) % period
        scores = eval_phases(cand_phases)
        # Mild Gaussian prior around beat_this phase prevents jumping onto offbeat claps
        prior = np.exp(-0.5 * (offsets / (0.045 * period)) ** 2)
        weighted = scores * (0.85 + 0.15 * prior)
        best_idx = int(np.argmax(weighted))
        t0_coarse = float(cand_phases[best_idx])
        peak_val = float(scores[best_idx])
    else:
        # Global sweep at 0.5 ms across full period
        cand_phases = np.arange(0.0, period, 0.0005, dtype=np.float64)
        scores = eval_phases(cand_phases)
        best_idx = int(np.argmax(scores))
        t0_coarse = float(cand_phases[best_idx])
        peak_val = float(scores[best_idx])

    # Fine 0.05 ms refinement around best phase
    fine_offsets = np.arange(-0.002, 0.00205, 0.00005, dtype=np.float64)
    fine_phases = (t0_coarse + fine_offsets) % period
    fine_scores = eval_phases(fine_phases)
    fine_idx = int(np.argmax(fine_scores))
    t0_final = float(fine_phases[fine_idx]) % period
    snr = max(peak_val, float(fine_scores[fine_idx])) / baseline
    return t0_final, snr


def _select_bar1_offset(
    t0: float,
    period: float,
    downbeats: np.ndarray,
    y_22k: np.ndarray,
    bass_22k: np.ndarray,
    kick_flux_44k: np.ndarray,
    times_44k: np.ndarray,
    duration_sec: float,
    chroma_frames: np.ndarray,
    chroma_fps: float,
) -> tuple[int, float]:
    """Determine which beat modulo 4 (0, 1, 2, 3) is Bar 1 downbeat."""
    bar_dur = 4.0 * period
    n_total_beats = int((duration_sec - t0) // period)
    if n_total_beats < 8:
        return 0, 0.5

    beat_times = t0 + np.arange(n_total_beats, dtype=np.float64) * period

    # Precompute per-beat energy features (full RMS, bass RMS, kick attack, chroma novelty)
    beat_full = np.zeros(n_total_beats, dtype=np.float64)
    beat_bass = np.zeros(n_total_beats, dtype=np.float64)
    beat_kick = np.interp(beat_times, times_44k, kick_flux_44k, left=0.0, right=0.0)
    beat_chroma = np.zeros((n_total_beats, chroma_frames.shape[0]), dtype=np.float64)

    for i, bt in enumerate(beat_times):
        s0 = max(0, int(round(bt * FEATURE_SR)))
        s1 = min(len(y_22k), int(round((bt + period) * FEATURE_SR)))
        if s1 > s0:
            beat_full[i] = float(np.sqrt(np.mean(y_22k[s0:s1] ** 2)))
            beat_bass[i] = float(np.sqrt(np.mean(bass_22k[s0:s1] ** 2)))
        c0 = max(0, int(round(bt * chroma_fps)))
        c1 = min(chroma_frames.shape[1], max(c0 + 1, int(round((bt + period) * chroma_fps))))
        if c0 < chroma_frames.shape[1]:
            vec = chroma_frames[:, c0:c1].mean(axis=1)
            norm = float(np.linalg.norm(vec))
            beat_chroma[i] = vec / norm if norm > 1e-9 else vec

    # Acoustic jump scores for each beat modulo 4
    jump_scores = np.zeros(4, dtype=np.float64)
    kick_scores = np.zeros(4, dtype=np.float64)
    chroma_scores = np.zeros(4, dtype=np.float64)
    big_jump_scores = np.zeros(4, dtype=np.float64)

    # Bar-windowed positive jumps (compare next 4 beats vs previous 4 beats)
    energy_combo = 0.55 * _robust_normalize(beat_bass) + 0.45 * _robust_normalize(beat_full)
    bar_jumps = np.zeros(n_total_beats, dtype=np.float64)
    for i in range(4, n_total_beats - 3):
        prev_e = float(np.mean(energy_combo[i - 4 : i]))
        next_e = float(np.mean(energy_combo[i : i + 4]))
        delta = next_e - prev_e
        step = energy_combo[i] - energy_combo[i - 1]
        bar_jumps[i] = max(0.0, delta) + 0.6 * max(0.0, step)

    for offset in range(4):
        idx = np.arange(offset, n_total_beats, 4)
        if idx.size == 0:
            continue
        kick_scores[offset] = float(np.mean(beat_kick[idx]))
        jumps_o = bar_jumps[idx]
        if jumps_o.size > 0:
            jump_scores[offset] = float(np.mean(jumps_o))
            # Top-5 biggest energy jumps (drops/entries) are huge Bar-1 cues
            top_k = min(5, jumps_o.size)
            big_jump_scores[offset] = float(np.mean(np.sort(jumps_o)[-top_k:]))
        valid_c = idx[idx >= 4]
        valid_c = valid_c[valid_c < n_total_beats - 3]
        if valid_c.size > 0:
            dists = []
            for j in valid_c:
                v_prev = beat_chroma[j - 4 : j].mean(axis=0)
                v_next = beat_chroma[j : j + 4].mean(axis=0)
                n1 = float(np.linalg.norm(v_prev))
                n2 = float(np.linalg.norm(v_next))
                if n1 > 1e-9 and n2 > 1e-9:
                    dists.append(1.0 - float(np.dot(v_prev, v_next) / (n1 * n2)))
            if dists:
                chroma_scores[offset] = float(np.mean(dists))

    def norm4(v: np.ndarray) -> np.ndarray:
        s = float(np.sum(v))
        return v / s if s > 1e-12 else np.full(4, 0.25)

    acoustic_score = (
        0.42 * norm4(big_jump_scores)
        + 0.23 * norm4(jump_scores)
        + 0.20 * norm4(kick_scores)
        + 0.15 * norm4(chroma_scores)
    )

    if downbeats.size >= 2:
        votes = np.zeros(4, dtype=np.float64)
        for d in downbeats:
            if d < 0.0 or d > duration_sec:
                continue
            b_idx = int(round((d - t0) / period))
            if 0 <= b_idx < n_total_beats:
                # Distance guard: only count downbeats reasonably close to the locked grid
                dist = abs(d - (t0 + b_idx * period))
                if dist <= 0.18 * period:
                    w = 0.25 + energy_combo[b_idx]
                    votes[b_idx % 4] += w
        if float(np.sum(votes)) > 0.0:
            db_norm = norm4(votes)
            combined = 0.72 * db_norm + 0.28 * acoustic_score
            best_offset = int(np.argmax(combined))
            dominance = float(db_norm[best_offset])
            _ = bar_dur
            return best_offset, dominance

    best_offset = int(np.argmax(acoustic_score))
    dominance = float(acoustic_score[best_offset])
    _ = bar_dur
    return best_offset, dominance


def _compute_bar_features(
    y_22k: np.ndarray,
    bass_22k: np.ndarray,
    high_22k: np.ndarray,
    kick_flux_44k: np.ndarray,
    times_44k: np.ndarray,
    chroma_frames: np.ndarray,
    mfcc_frames: np.ndarray,
    feat_fps: float,
    first_beat_sec: float,
    bar_dur: float,
    duration_sec: float,
) -> dict[str, np.ndarray]:
    """Extract bar-level energy, spectral, and Foote checkerboard novelty features."""
    n_bars = int((duration_sec - first_beat_sec) // bar_dur)
    if n_bars < 1:
        n_bars = 1

    bass_rms = np.zeros(n_bars, dtype=np.float64)
    full_rms = np.zeros(n_bars, dtype=np.float64)
    high_rms = np.zeros(n_bars, dtype=np.float64)
    perc_flux = np.zeros(n_bars, dtype=np.float64)
    bar_chroma = np.zeros((n_bars, chroma_frames.shape[0]), dtype=np.float64)
    bar_mfcc = np.zeros((n_bars, mfcc_frames.shape[0]), dtype=np.float64)

    for b in range(n_bars):
        t0 = first_beat_sec + b * bar_dur
        t1 = min(duration_sec, t0 + bar_dur)
        s0 = max(0, int(round(t0 * FEATURE_SR)))
        s1 = min(len(y_22k), max(s0 + 1, int(round(t1 * FEATURE_SR))))
        if s1 > s0:
            bass_rms[b] = float(np.sqrt(np.mean(bass_22k[s0:s1] ** 2)))
            full_rms[b] = float(np.sqrt(np.mean(y_22k[s0:s1] ** 2)))
            high_rms[b] = float(np.sqrt(np.mean(high_22k[s0:s1] ** 2)))

        k0 = int(np.searchsorted(times_44k, t0))
        k1 = int(np.searchsorted(times_44k, t1))
        if k1 > k0:
            perc_flux[b] = float(np.mean(kick_flux_44k[k0:k1]))

        f0 = max(0, int(round(t0 * feat_fps)))
        f1 = min(chroma_frames.shape[1], max(f0 + 1, int(round(t1 * feat_fps))))
        if f0 < chroma_frames.shape[1]:
            bar_chroma[b] = chroma_frames[:, f0:f1].mean(axis=1)
        f1m = min(mfcc_frames.shape[1], max(f0 + 1, int(round(t1 * feat_fps))))
        if f0 < mfcc_frames.shape[1]:
            bar_mfcc[b] = mfcc_frames[:, f0:f1m].mean(axis=1)

    full_dbfs = 20.0 * np.log10(np.maximum(full_rms, 1e-7))
    bass_n = _robust_normalize(bass_rms)
    full_n = _robust_normalize(full_rms)
    high_n = _robust_normalize(high_rms)
    perc_n = _robust_normalize(perc_flux)

    # Bar-synchronous Foote checkerboard novelty on concatenated L2-normalized Chroma + MFCC
    chroma_norm = bar_chroma / (np.linalg.norm(bar_chroma, axis=1, keepdims=True) + 1e-9)
    mfcc_centered = bar_mfcc - np.mean(bar_mfcc, axis=0, keepdims=True)
    mfcc_norm = mfcc_centered / (np.linalg.norm(mfcc_centered, axis=1, keepdims=True) + 1e-9)
    feat = np.concatenate([chroma_norm, mfcc_norm], axis=1)
    feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-9)

    ssm = feat @ feat.T
    novelty = np.zeros(n_bars, dtype=np.float64)
    half_L = min(8, max(2, n_bars // 8))
    if n_bars > 4:
        idx = np.arange(-half_L, half_L, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(idx, idx)
        gauss = np.exp(-(gx * gx + gy * gy) / (2.0 * (0.5 * half_L) ** 2))
        sign = np.where((gx * gy) >= 0.0, 1.0, -1.0)
        kernel = gauss * sign
        for b in range(1, n_bars):
            lo = max(0, b - half_L)
            hi = min(n_bars, b + half_L)
            k_lo = half_L - (b - lo)
            k_hi = half_L + (hi - b)
            sub_s = ssm[lo:hi, lo:hi]
            sub_k = kernel[k_lo:k_hi, k_lo:k_hi]
            novelty[b] = float(np.sum(sub_s * sub_k)) / (float(np.sum(np.abs(sub_k))) + 1e-9)
        novelty = np.maximum(0.0, novelty)
    novelty_n = _robust_normalize(novelty, 0.0, 98.0)

    return {
        "n_bars": np.array([n_bars], dtype=np.int64),
        "bass_rms": bass_rms,
        "full_rms": full_rms,
        "high_rms": high_rms,
        "full_dbfs": full_dbfs,
        "bass_n": bass_n,
        "full_n": full_n,
        "high_n": high_n,
        "perc_n": perc_n,
        "novelty_n": novelty_n,
    }


def _phrase_bonus(b: int, intro_bar: int) -> float:
    """Encourage structural cues on 8-bar and 4-bar phrase boundaries."""
    rel = b - intro_bar
    if rel % 8 == 0:
        return 0.12
    if rel % 4 == 0:
        return 0.06
    return 0.0


def _compute_drop_scores(feats: dict[str, np.ndarray], intro_bar: int) -> np.ndarray:
    """Score every bar for sub-bass drop / chorus entry likelihood."""
    n_bars = int(feats["n_bars"][0])
    bass_n = feats["bass_n"]
    full_n = feats["full_n"]
    novelty_n = feats["novelty_n"]
    scores = np.zeros(n_bars, dtype=np.float64)

    for b in range(1, n_bars):
        p0 = max(0, b - 4)
        n1 = min(n_bars, b + 8)
        n_short = min(n_bars, b + 4)
        delta_bass = float(np.mean(bass_n[b:n_short])) - float(np.mean(bass_n[p0:b]))
        delta_full = float(np.mean(full_n[b:n_short])) - float(np.mean(full_n[p0:b]))
        sustained_bass = float(np.mean(bass_n[b:n1]))
        sustained_full = float(np.mean(full_n[b:n1]))
        local_bass_step = float(bass_n[b] - bass_n[b - 1])
        scores[b] = (
            0.30 * sustained_bass
            + 0.14 * sustained_full
            + 0.25 * max(0.0, delta_bass)
            + 0.11 * max(0.0, delta_full)
            + 0.14 * max(0.0, local_bass_step)
            + 0.10 * float(novelty_n[b])
            + _phrase_bonus(b, intro_bar)
        )
    return scores


def _place_hotcues(
    feats: dict[str, np.ndarray],
    bpm: float,
    samplerate: int,
    first_beat_frame: int,
) -> list[HotcueSpec]:
    """Place up to 8 chronologically ordered Bar-1 hotcues spaced >= 4 bars apart."""
    n_bars = int(feats["n_bars"][0])
    bass_n = feats["bass_n"]
    full_n = feats["full_n"]
    high_n = feats["high_n"]
    full_dbfs = feats["full_dbfs"]
    novelty_n = feats["novelty_n"]

    chosen: dict[int, int] = {}

    # HC 1: Intro (slot 0) - first bar with audible musical energy
    audible = np.where(full_dbfs > -42.0)[0]
    intro = int(audible[0]) if audible.size > 0 else 0
    if intro > n_bars - 1:
        intro = 0
    chosen[0] = intro

    if n_bars < 8:
        return _build_hotcue_specs(chosen, bass_n, bpm, samplerate, first_beat_frame)

    drop_scores = _compute_drop_scores(feats, intro)

    # HC 3: DROP 1 (slot 2) - first major drop/chorus peak in [10%..62%]
    d1_lo = max(intro + MIN_CUE_BAR_GAP, int(math.floor(0.10 * n_bars)))
    d1_hi = min(n_bars - 2, max(d1_lo + 1, int(math.ceil(0.62 * n_bars))))
    drop1: int | None = None
    if d1_lo < d1_hi:
        win = drop_scores[d1_lo:d1_hi]
        max_s = float(np.max(win))
        # Find local peaks; pick the earliest strong peak (>= 0.80 * max_s) so we don't skip Drop 1 for Drop 2
        peaks, _ = find_peaks(win, distance=MIN_CUE_BAR_GAP, prominence=0.04)
        strong_peaks = [d1_lo + int(p) for p in peaks if win[p] >= 0.80 * max_s]
        if strong_peaks:
            drop1 = strong_peaks[0]
        else:
            drop1 = d1_lo + int(np.argmax(win))
        chosen[2] = drop1

    # HC 2: Build 1 (slot 1) - rising highs / low bass phrase before DROP 1
    if drop1 is not None and drop1 - intro >= 2 * MIN_CUE_BAR_GAP:
        b1_lo = intro + MIN_CUE_BAR_GAP
        b1_hi = drop1 - MIN_CUE_BAR_GAP + 1  # inclusive of drop1 - 4
        best_b1 = max(b1_lo, drop1 - 8)
        best_s = -1e9
        for b in range(b1_lo, b1_hi):
            p0 = max(0, b - 2)
            n1 = min(drop1, b + 4)
            high_jump = float(np.mean(high_n[b:n1])) - float(np.mean(high_n[p0:b])) if b > p0 else float(np.mean(high_n[b:n1]))
            low_bass = 1.0 - float(np.mean(bass_n[b:n1]))
            # Rising slope of highs into drop1
            dist_to_d1 = drop1 - b
            dist_pref = 0.14 if dist_to_d1 in (8, 16) else (0.07 if dist_to_d1 % 4 == 0 else 0.0)
            score = (
                0.35 * max(0.0, high_jump)
                + 0.25 * low_bass
                + 0.20 * float(high_n[b])
                + 0.15 * float(novelty_n[b])
                + dist_pref
                + _phrase_bonus(b, intro)
            )
            if score > best_s:
                best_s = score
                best_b1 = b
        chosen[1] = best_b1

    # HC 6: DROP 2 (slot 5) - locate before Break so Break stays cleanly between Drop 1 & Drop 2
    drop2: int | None = None
    if drop1 is not None:
        d2_lo = max(drop1 + 16, int(math.floor(0.45 * n_bars)))
        if d2_lo >= n_bars - 4:
            d2_lo = drop1 + 12
        d2_hi = min(n_bars - 2, int(math.ceil(0.88 * n_bars)))
        if d2_lo < d2_hi:
            win2 = drop_scores[d2_lo:d2_hi]
            # Require a meaningful bass drop or contrast before DROP 2
            best_rel = int(np.argmax(win2))
            cand_d2 = d2_lo + best_rel
            if float(win2[best_rel]) >= 0.35 * float(drop_scores[drop1]):
                drop2 = cand_d2
                chosen[5] = drop2

    # HC 4: Break (slot 3) - lowest energy valley / breakdown between DROP 1 and DROP 2 (or 80% mark)
    brk: int | None = None
    if drop1 is not None:
        br_lo = drop1 + 8
        br_hi = (drop2 - MIN_CUE_BAR_GAP + 1) if drop2 is not None else min(n_bars - 4, int(math.ceil(0.80 * n_bars)))
        if br_lo >= br_hi and drop2 is not None and drop2 - drop1 >= 2 * MIN_CUE_BAR_GAP:
            br_lo = drop1 + MIN_CUE_BAR_GAP
        if br_lo < br_hi:
            best_br = br_lo
            best_s = -1e9
            for b in range(br_lo, br_hi):
                p0 = max(drop1, b - 4)
                n1 = min(n_bars, b + 4)
                bass_drop = float(np.mean(bass_n[p0:b])) - float(np.mean(bass_n[b:n1]))
                full_drop = float(np.mean(full_n[p0:b])) - float(np.mean(full_n[b:n1]))
                valley = 1.0 - (0.65 * float(np.mean(bass_n[b:n1])) + 0.35 * float(np.mean(full_n[b:n1])))
                step_down = max(0.0, float(bass_n[b - 1] - bass_n[b]))
                score = (
                    0.35 * valley
                    + 0.25 * max(0.0, bass_drop)
                    + 0.12 * max(0.0, full_drop)
                    + 0.16 * step_down
                    + 0.12 * float(novelty_n[b])
                    + _phrase_bonus(b, intro)
                )
                if score > best_s:
                    best_s = score
                    best_br = b
            brk = best_br
            chosen[3] = brk

    # HC 5: Build 2 (slot 4) - riser/build phrase between Break and DROP 2
    if brk is not None and drop2 is not None and drop2 - brk >= 2 * MIN_CUE_BAR_GAP:
        b2_lo = brk + MIN_CUE_BAR_GAP
        b2_hi = drop2 - MIN_CUE_BAR_GAP + 1
        best_b2 = max(b2_lo, drop2 - 8)
        best_s = -1e9
        for b in range(b2_lo, b2_hi):
            p0 = max(brk, b - 2)
            n1 = min(drop2, b + 4)
            high_jump = float(np.mean(high_n[b:n1])) - float(np.mean(high_n[p0:b])) if b > p0 else float(np.mean(high_n[b:n1]))
            low_bass = 1.0 - float(np.mean(bass_n[b:n1]))
            dist_to_d2 = drop2 - b
            dist_pref = 0.14 if dist_to_d2 in (8, 16) else (0.07 if dist_to_d2 % 4 == 0 else 0.0)
            score = (
                0.35 * max(0.0, high_jump)
                + 0.25 * low_bass
                + 0.20 * float(high_n[b])
                + 0.15 * float(novelty_n[b])
                + dist_pref
                + _phrase_bonus(b, intro)
            )
            if score > best_s:
                best_s = score
                best_b2 = b
        chosen[4] = best_b2

    # HC 8: Outro (slot 7) - clean mix-out downbeat near [76%..94%]
    last_placed = max(chosen.values())
    last_active = int(audible[-1]) if audible.size > 0 else (n_bars - 1)
    out_lo = max(last_placed + MIN_CUE_BAR_GAP, int(math.floor(0.76 * n_bars)))
    if drop2 is not None:
        out_lo = max(out_lo, drop2 + 8)
        if out_lo >= n_bars - 2:
            out_lo = drop2 + MIN_CUE_BAR_GAP
    out_hi = min(n_bars - 1, max(out_lo + 1, int(math.ceil(0.94 * n_bars))))
    outro: int | None = None
    if out_lo < out_hi:
        best_out = min(out_hi - 1, max(out_lo, last_active - 8))
        best_s = -1e9
        for b in range(out_lo, out_hi):
            p0 = max(0, b - 4)
            n1 = min(n_bars, b + 4)
            bass_step = float(np.mean(bass_n[p0:b])) - float(np.mean(bass_n[b:n1]))
            full_step = float(np.mean(full_n[p0:b])) - float(np.mean(full_n[b:n1]))
            local_step = max(0.0, float(bass_n[b - 1] - bass_n[b]))
            quiet_after = 1.0 - (0.60 * float(np.mean(bass_n[b:n1])) + 0.40 * float(np.mean(full_n[b:n1])))
            score = (
                0.32 * max(0.0, bass_step)
                + 0.16 * max(0.0, full_step)
                + 0.20 * local_step
                + 0.18 * quiet_after
                + 0.14 * float(novelty_n[b])
                + _phrase_bonus(b, intro)
            )
            if score > best_s:
                best_s = score
                best_out = b
        outro = best_out
        chosen[7] = outro

    # HC 7: Switch (slot 6) - secondary bridge / beat switch / 3rd climax between DROP 2 and Outro
    if drop2 is not None and outro is not None:
        sw_lo = drop2 + 8
        sw_hi = outro - MIN_CUE_BAR_GAP + 1
        if sw_lo < sw_hi:
            best_sw = sw_lo
            best_s = -1e9
            for b in range(sw_lo, sw_hi):
                p0 = max(drop2, b - 4)
                n1 = min(outro, b + 4)
                contrast = abs(float(np.mean(bass_n[b:n1])) - float(np.mean(bass_n[p0:b])))
                score = (
                    0.45 * float(novelty_n[b])
                    + 0.40 * contrast
                    + 0.15 * float(drop_scores[b])
                    + _phrase_bonus(b, intro)
                )
                if score > best_s:
                    best_s = score
                    best_sw = b
            chosen[6] = best_sw

    # Final chronological & spacing sanity guard
    final_chosen: dict[int, int] = {}
    prev_bar = -MIN_CUE_BAR_GAP
    for slot in sorted(chosen):
        b = chosen[slot]
        if b - prev_bar >= MIN_CUE_BAR_GAP and 0 <= b < n_bars:
            final_chosen[slot] = b
            prev_bar = b

    return _build_hotcue_specs(final_chosen, bass_n, bpm, samplerate, first_beat_frame)


def _build_hotcue_specs(
    chosen: dict[int, int],
    bass_n: np.ndarray,
    bpm: float,
    samplerate: int,
    first_beat_frame: int,
) -> list[HotcueSpec]:
    """Convert chosen {slot: bar_index} mapping into grid-locked HotcueSpec objects."""
    specs: list[HotcueSpec] = []
    frames_per_beat = samplerate * 60.0 / bpm
    for slot in sorted(chosen):
        bar_idx = int(chosen[slot])
        label, color = _slot_label_color(slot)
        frame_float = first_beat_frame + (bar_idx * 4) * frames_per_beat
        frame = int(round(frame_float))
        position = int(round(2.0 * frame_float))
        time_sec = float(frame_float / samplerate)
        grid_error_ms = float(abs(frame - frame_float) / samplerate * 1000.0)
        bass_energy = float(bass_n[bar_idx]) if 0 <= bar_idx < len(bass_n) else 0.0
        specs.append(
            HotcueSpec(
                slot=slot,
                label=label,
                color=color,
                time_sec=time_sec,
                frame=frame,
                position=position,
                bar_index=bar_idx,
                grid_error_ms=grid_error_ms,
                bass_energy=bass_energy,
            )
        )
    return specs


def analyze_track(
    path: str | Path,
    samplerate: int,
    track_id: int = 0,
    title: str = "",
    artist: str | None = None,
    old_bpm: float | None = None,
    duration_sec: float | None = None,
    model_path: str | Path | None = DEFAULT_MODEL_PATH,
) -> TrackAnalysis:
    """Analyze a track for constant BeatGrid-2.0 kick-phase lock and up to 8 Bar-1 hotcues."""
    audio_path = Path(path)
    y_44k, y_22k = _load_audio_mono(audio_path)
    actual_dur = float(len(y_44k) / ANALYSIS_SR)
    if duration_sec is None or duration_sec <= 0.0:
        duration_sec = actual_dur
    else:
        # Never read past actual decoded samples
        actual_dur = min(actual_dur, float(duration_sec))

    # Step 1: Kick transient envelope at 44.1 kHz
    _, kick_flux_44k, front_score = _compute_kick_envelope(y_44k)
    fps_44k = ANALYSIS_SR / KICK_HOP
    times_44k = np.arange(len(front_score), dtype=np.float64) / fps_44k

    # Step 2: Beat & downbeat tracking
    beats, downbeats, method = _track_beats(audio_path, y_22k, model_path=model_path, old_bpm=old_bpm)

    # Step 3: Exact constant BPM fit + drift-verified studio quantization
    bpm_raw, _, inlier_ratio = _fit_constant_tempo(beats)
    bpm, _, _ = _select_constant_bpm(
        bpm_raw=bpm_raw,
        beats=beats,
        front_score=front_score,
        duration_sec=actual_dur,
        fps=fps_44k,
        times=times_44k,
        method=method,
    )
    period = 60.0 / bpm
    bar_dur = 4.0 * period

    # Step 4: Sub-ms kick transient front-edge phase lock
    t0_beat, kick_snr = _refine_kick_phase(
        bpm=bpm,
        beats=beats,
        front_score=front_score,
        times=times_44k,
        duration_sec=actual_dur,
        method=method,
    )

    # Precompute band-split 22.05 kHz signals and spectral/chroma/MFCC features once
    bass_22k = _bandpass(y_22k, FEATURE_SR, 25.0, 120.0, order=4)
    high_22k = _bandpass(y_22k, FEATURE_SR, 4000.0, 12000.0, order=4)
    feat_fps = FEATURE_SR / FEATURE_HOP
    chroma_frames = librosa.feature.chroma_stft(y=y_22k, sr=FEATURE_SR, hop_length=FEATURE_HOP)
    mfcc_frames = librosa.feature.mfcc(y=y_22k, sr=FEATURE_SR, hop_length=FEATURE_HOP, n_mfcc=13)

    # Step 5: Bar-1 downbeat phase selection (0..3)
    bar_offset, db_dominance = _select_bar1_offset(
        t0=t0_beat,
        period=period,
        downbeats=downbeats,
        y_22k=y_22k,
        bass_22k=bass_22k,
        kick_flux_44k=kick_flux_44k,
        times_44k=times_44k,
        duration_sec=actual_dur,
        chroma_frames=chroma_frames,
        chroma_fps=feat_fps,
    )

    first_beat_sec = (t0_beat + bar_offset * period) % bar_dur
    if first_beat_sec < 0.0:
        first_beat_sec += bar_dur
    first_beat_frame = int(round(first_beat_sec * samplerate))
    if first_beat_frame < 0:
        first_beat_frame = 0
    # Keep first_beat_sec synchronized with exact rounded frame for downstream display
    first_beat_sec_exact = float(first_beat_frame / samplerate)

    # Step 6: Bar-level features & Hotcues 1..8
    feats = _compute_bar_features(
        y_22k=y_22k,
        bass_22k=bass_22k,
        high_22k=high_22k,
        kick_flux_44k=kick_flux_44k,
        times_44k=times_44k,
        chroma_frames=chroma_frames,
        mfcc_frames=mfcc_frames,
        feat_fps=feat_fps,
        first_beat_sec=first_beat_sec_exact,
        bar_dur=bar_dur,
        duration_sec=actual_dur,
    )
    hotcues = _place_hotcues(feats, bpm=bpm, samplerate=samplerate, first_beat_frame=first_beat_frame)

    # Confidence in [0, 1] combining beat consistency, kick SNR, and downbeat consensus
    snr_score = math.tanh(0.35 * max(0.0, kick_snr - 1.0))
    confidence = float(np.clip(0.40 * inlier_ratio + 0.35 * snr_score + 0.25 * db_dominance, 0.0, 1.0))

    return TrackAnalysis(
        track_id=int(track_id),
        title=title or audio_path.stem,
        artist=artist,
        path=str(audio_path),
        samplerate=int(samplerate),
        duration_sec=float(duration_sec),
        bpm=float(bpm),
        first_beat_frame=first_beat_frame,
        first_beat_sec=first_beat_sec_exact,
        hotcues=hotcues,
        old_bpm=float(old_bpm) if old_bpm is not None else None,
        method=method,
        confidence=confidence,
    )
