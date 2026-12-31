"""Unit tests for Mixxx BeatMap-1.0 protobuf encoding/decoding and DB write support."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pytest

from mixxx_auto_cue import HOTCUE_SLOTS, HotcueSpec
from mixxx_auto_cue.beatgrid_proto import (
    _encode_varint,
    decode_beatmap_10,
    encode_beatmap_10,
)
from mixxx_auto_cue.mixxx_db import MixxxDB

REAL_DB_PATH = Path("~/.mixxx/mixxxdb.sqlite").expanduser().resolve()


def _copy_real_db_to_tmp(tmp_path: Path, name: str = "beatmap_test.sqlite") -> Path:
    dest = tmp_path / name
    src_conn = sqlite3.connect(f"file:{REAL_DB_PATH}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(dest))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()
    return dest


def test_encode_beatmap_10_exact_wire_bytes() -> None:
    # Frame 0: beat_msg = 08 00 (len 2) -> 0A 02 08 00
    # Frame 300 (0xAC 0x02): beat_msg = 08 AC 02 (len 3) -> 0A 03 08 AC 02
    # Frame 24000 (0xC0 0xBB 0x01): beat_msg = 08 C0 BB 01 (len 4) -> 0A 04 08 C0 BB 01
    frames = [0, 300, 24000]
    blob = encode_beatmap_10(frames)
    expected = bytes.fromhex("0A020800" "0A0308AC02" "0A0408C0BB01")
    assert blob == expected
    assert decode_beatmap_10(blob) == frames


def test_beatmap_10_roundtrip_list_and_ndarray() -> None:
    # Simulate a variable-tempo beat map: 92 BPM -> ramp -> 122 BPM at 48 kHz
    sr = 48000
    p1 = 60.0 / 92.0
    p2 = 60.0 / 122.0
    ramp = np.linspace(p1, p2, 20)
    periods = np.concatenate([np.full(50, p1), ramp, np.full(60, p2)])
    times = np.concatenate([[0.05], 0.05 + np.cumsum(periods)])
    frames_np = np.round(times * sr).astype(np.int64)
    frames_list = [int(f) for f in frames_np]

    blob_list = encode_beatmap_10(frames_list)
    blob_np = encode_beatmap_10(frames_np)
    assert blob_list == blob_np
    assert decode_beatmap_10(blob_np) == frames_list


def test_decode_beatmap_10_ignores_optional_fields() -> None:
    # Construct Beat messages with optional enabled (field 2, varint) and source (field 3, varint)
    def beat_msg(frame: int, enabled: int | None = None, source: int | None = None) -> bytes:
        inner = bytearray(b"\x08" + _encode_varint(frame))
        if enabled is not None:
            inner.extend(b"\x10" + _encode_varint(enabled))  # field 2, wire 0
        if source is not None:
            inner.extend(b"\x18" + _encode_varint(source))   # field 3, wire 0
        return b"\x0a" + _encode_varint(len(inner)) + bytes(inner)

    blob = beat_msg(100, enabled=1, source=0) + beat_msg(24100, enabled=0, source=2) + beat_msg(48100)
    assert decode_beatmap_10(blob) == [100, 24100, 48100]


def test_beatmap_10_validation_errors() -> None:
    with pytest.raises(ValueError, match="at least 2"):
        encode_beatmap_10([])
    with pytest.raises(ValueError, match="at least 2"):
        encode_beatmap_10([1000])
    with pytest.raises(ValueError, match="non-negative"):
        encode_beatmap_10([-1, 1000])
    with pytest.raises(ValueError, match="strictly increasing"):
        encode_beatmap_10([1000, 1000])
    with pytest.raises(ValueError, match="strictly increasing"):
        encode_beatmap_10([2000, 1000])
    with pytest.raises(ValueError, match="integer"):
        encode_beatmap_10([1000.5, 2000.0])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="integer"):
        encode_beatmap_10([False, True])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="1D"):
        encode_beatmap_10(np.array([[0, 1000], [2000, 3000]]))

    with pytest.raises(ValueError, match="empty"):
        decode_beatmap_10(b"")
    with pytest.raises(ValueError, match="truncated"):
        decode_beatmap_10(b"\x0a\x04\x08\x01")
    with pytest.raises(ValueError, match="missing frame_position"):
        decode_beatmap_10(b"\x0a\x02\x10\x01")
    with pytest.raises(ValueError, match="unexpected BeatMap field"):
        decode_beatmap_10(b"\x12\x02\x08\x00")


def test_mixxx_db_write_beatmap_and_cues(tmp_path: Path) -> None:
    tmp_db = _copy_real_db_to_tmp(tmp_path)
    db = MixxxDB(tmp_db, allow_tmp_db=True)

    conn = sqlite3.connect(str(tmp_db))
    non_hotcues_before = conn.execute(
        "SELECT id, type, position, length, hotcue, label, color FROM cues WHERE track_id = 1 AND type != 1 ORDER BY id"
    ).fetchall()
    conn.close()

    beat_frames = [1200, 32504, 63808, 95112, 118718, 142325]
    hotcues = [
        HotcueSpec(
            slot=0,
            label=HOTCUE_SLOTS[0][0],
            color=HOTCUE_SLOTS[0][1],
            time_sec=beat_frames[0] / 48000.0,
            frame=beat_frames[0],
            position=beat_frames[0] * 2,
            bar_index=0,
        ),
        HotcueSpec(
            slot=5,
            label=HOTCUE_SLOTS[5][0],
            color=HOTCUE_SLOTS[5][1],
            time_sec=beat_frames[4] / 48000.0,
            frame=beat_frames[4],
            position=beat_frames[4] * 2,
            bar_index=1,
        ),
    ]

    db.write_beatmap_and_cues(
        track_id=1,
        beat_frames=beat_frames,
        nominal_bpm=92.0,
        hotcues=hotcues,
        overwrite_hotcues=True,
    )

    conn = sqlite3.connect(str(tmp_db))
    row = conn.execute(
        "SELECT bpm, beats, beats_version, beats_sub_version, bpm_lock, cuepoint FROM library WHERE id = 1"
    ).fetchone()
    non_hotcues_after = conn.execute(
        "SELECT id, type, position, length, hotcue, label, color FROM cues WHERE track_id = 1 AND type != 1 ORDER BY id"
    ).fetchall()
    hotcues_after = conn.execute(
        "SELECT hotcue, label, color, position, length FROM cues WHERE track_id = 1 AND type = 1 ORDER BY hotcue"
    ).fetchall()
    conn.close()

    assert row[0] == pytest.approx(92.0)
    assert decode_beatmap_10(row[1]) == beat_frames
    assert row[2] == "BeatMap-1.0"
    assert row[3] == ""
    assert row[4] == 1
    assert row[5] == round(2.0 * beat_frames[0])
    assert non_hotcues_after == non_hotcues_before
    assert hotcues_after == [
        (0, "Intro", 0x22C55E, beat_frames[0] * 2, 0),
        (5, "DROP 2", 0xEC4899, beat_frames[4] * 2, 0),
    ]
    assert db.verify_integrity()

    with pytest.raises(ValueError, match="nominal_bpm"):
        db.write_beatmap_and_cues(1, beat_frames, -1.0, hotcues)
    with pytest.raises(ValueError, match="not found"):
        db.write_beatmap_and_cues(999999, beat_frames, 92.0, hotcues)
