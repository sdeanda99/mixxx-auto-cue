"""Tests for BeatGrid-2.0 protobuf, MixxxDB safe operations, and library classifier."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import subprocess

import pytest

from mixxx_auto_cue import HOTCUE_SLOTS, HotcueSpec, TrackAnalysis
from mixxx_auto_cue.beatgrid_proto import decode_beatgrid_20, encode_beatgrid_20
from mixxx_auto_cue.classifier import classify_library
from mixxx_auto_cue.export_pacu import export_db_for_host
from mixxx_auto_cue.mixxx_db import DEFAULT_DB_PATH, MixxxDB

REAL_DB_PATH = Path("~/.mixxx/mixxxdb.sqlite").expanduser().resolve()

# These read the author's own library (specific track ids, 80+ beatgrids).
needs_author_library = pytest.mark.skipif(
    not REAL_DB_PATH.is_file(), reason="needs the author's Mixxx library at ~/.mixxx"
)


def _copy_real_db_to_tmp(tmp_path: Path, name: str = "mixxxdb_copy.sqlite") -> Path:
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


def test_hotcue_palette_contract() -> None:
    expected = {
        0: ("Intro", 0x22C55E),
        1: ("Build 1", 0xEAB308),
        2: ("DROP 1", 0xEF4444),
        3: ("Break", 0x3B82F6),
        4: ("Build 2", 0xF97316),
        5: ("DROP 2", 0xEC4899),
        6: ("Switch", 0x06B6D4),
        7: ("Outro", 0xA855F7),
    }
    assert HOTCUE_SLOTS == expected


@needs_author_library
def test_beatgrid_proto_known_vectors_and_real_db_roundtrip() -> None:
    assert encode_beatgrid_20(92.0, 6192).hex().upper() == "0A09090000000000005740120308B030"
    assert decode_beatgrid_20(bytes.fromhex("0A09090000000000005740120308B030")) == (92.0, 6192)
    assert decode_beatgrid_20(bytes.fromhex("0A09090000000000806140120308F410")) == (140.0, 2164)

    conn = sqlite3.connect(f"file:{REAL_DB_PATH}?mode=ro", uri=True)
    try:
        pilot_ids = (1, 16, 29, 47, 50)
        rows = conn.execute(
            f"SELECT id, bpm, beats FROM library WHERE id IN ({','.join('?' * len(pilot_ids))}) ORDER BY id",
            pilot_ids,
        ).fetchall()
        assert [r[0] for r in rows] == list(pilot_ids)
        for track_id, db_bpm, blob in rows:
            bpm, frame = decode_beatgrid_20(blob)
            assert bpm == pytest.approx(db_bpm), f"track {track_id} bpm mismatch"
            assert frame >= 0
            assert encode_beatgrid_20(bpm, frame) == blob, f"track {track_id} byte-for-byte mismatch"

        all_rows = conn.execute(
            "SELECT id, bpm, beats FROM library WHERE beats_version = 'BeatGrid-2.0' AND beats IS NOT NULL"
        ).fetchall()
        assert len(all_rows) >= 80
        for track_id, db_bpm, blob in all_rows:
            bpm, frame = decode_beatgrid_20(blob)
            assert bpm == pytest.approx(db_bpm), f"track {track_id} bpm mismatch"
            assert encode_beatgrid_20(bpm, frame) == blob, f"track {track_id} byte-for-byte mismatch"
    finally:
        conn.close()


def test_beatgrid_proto_edge_cases() -> None:
    clamped = encode_beatgrid_20(128.0, -500)
    assert decode_beatgrid_20(clamped) == (128.0, 0)

    large_frame = 20_000_000
    assert decode_beatgrid_20(encode_beatgrid_20(174.5, large_frame)) == (174.5, large_frame)

    with pytest.raises(ValueError):
        encode_beatgrid_20(0.0, 100)
    with pytest.raises(ValueError):
        encode_beatgrid_20(float("nan"), 100)
    with pytest.raises(ValueError):
        decode_beatgrid_20(b"")
    with pytest.raises(ValueError):
        decode_beatgrid_20(b"\x0a\x09\x09\x00\x00")


def _make_sample_analysis(
    track_id: int = 1,
    bpm: float = 128.0,
    first_beat_frame: int = 4410,
    slots: list[int] | None = None,
) -> TrackAnalysis:
    use_slots = [0, 1, 2, 7] if slots is None else slots
    hotcues = [
        HotcueSpec(
            slot=s,
            label=HOTCUE_SLOTS[s][0],
            color=HOTCUE_SLOTS[s][1],
            time_sec=float(s * 10 + 1),
            frame=(s * 10 + 1) * 44100,
            position=(s * 10 + 1) * 44100 * 2,
            bar_index=s * 8,
            grid_error_ms=0.5,
            bass_energy=0.8,
        )
        for s in use_slots
    ]
    return TrackAnalysis(
        track_id=track_id,
        title="Test",
        artist="Artist",
        path="/tmp/test.wav",
        samplerate=44100,
        duration_sec=240.0,
        bpm=bpm,
        first_beat_frame=first_beat_frame,
        first_beat_sec=first_beat_frame / 44100.0,
        hotcues=hotcues,
        old_bpm=92.0,
    )


@needs_author_library
def test_mixxx_db_overwrite_and_non_hotcue_preservation(tmp_path: Path) -> None:
    tmp_db = _copy_real_db_to_tmp(tmp_path)
    db = MixxxDB(tmp_db, allow_tmp_db=True)

    tracks = db.get_tracks([1, 16, 29])
    assert [t["id"] for t in tracks] == [1, 16, 29]
    assert db.get_tracks([]) == []
    assert len(db.get_tracks()) == 800

    conn = sqlite3.connect(str(tmp_db))
    non_hotcues_before = conn.execute(
        "SELECT id, type, position, length, hotcue, label, color FROM cues WHERE track_id = 1 AND type != 1 ORDER BY id"
    ).fetchall()
    hotcues_before = conn.execute(
        "SELECT hotcue FROM cues WHERE track_id = 1 AND type = 1 ORDER BY hotcue"
    ).fetchall()
    conn.close()
    assert len(non_hotcues_before) >= 4
    assert [r[0] for r in hotcues_before] == [1, 2]

    analysis = _make_sample_analysis(track_id=1, bpm=126.5, first_beat_frame=8820, slots=[0, 2, 5])
    db.apply_track_analysis(analysis, overwrite_hotcues=True, update_main_cue=False)

    conn = sqlite3.connect(str(tmp_db))
    row = conn.execute(
        "SELECT bpm, beats, beats_version, beats_sub_version, bpm_lock FROM library WHERE id = 1"
    ).fetchone()
    non_hotcues_after = conn.execute(
        "SELECT id, type, position, length, hotcue, label, color FROM cues WHERE track_id = 1 AND type != 1 ORDER BY id"
    ).fetchall()
    hotcues_after = conn.execute(
        "SELECT hotcue, label, color, position, length FROM cues WHERE track_id = 1 AND type = 1 ORDER BY hotcue"
    ).fetchall()
    conn.close()

    assert row[0] == pytest.approx(126.5)
    assert decode_beatgrid_20(row[1]) == (126.5, 8820)
    assert row[2] == "BeatGrid-2.0"
    assert row[3] == ""
    assert row[4] == 1
    assert non_hotcues_after == non_hotcues_before
    assert [(r[0], r[1], r[2]) for r in hotcues_after] == [
        (0, "Intro", 0x22C55E),
        (2, "DROP 1", 0xEF4444),
        (5, "DROP 2", 0xEC4899),
    ]
    assert all(r[4] == 0 for r in hotcues_after)
    assert db.verify_integrity()


@needs_author_library
def test_mixxx_db_preserve_existing_hotcues_and_update_main_cue(tmp_path: Path) -> None:
    tmp_db = _copy_real_db_to_tmp(tmp_path)
    db = MixxxDB(tmp_db, allow_tmp_db=True)

    conn = sqlite3.connect(str(tmp_db))
    orig_slot1 = conn.execute(
        "SELECT position, label, color FROM cues WHERE track_id = 1 AND type = 1 AND hotcue = 1"
    ).fetchone()
    conn.close()
    assert orig_slot1 is not None

    analysis = _make_sample_analysis(track_id=1, bpm=130.0, first_beat_frame=2048, slots=[0, 1, 2, 3])
    db.apply_track_analysis(analysis, overwrite_hotcues=False, update_main_cue=True)

    conn = sqlite3.connect(str(tmp_db))
    new_slot1 = conn.execute(
        "SELECT position, label, color FROM cues WHERE track_id = 1 AND type = 1 AND hotcue = 1"
    ).fetchone()
    slots = [
        r[0]
        for r in conn.execute(
            "SELECT hotcue FROM cues WHERE track_id = 1 AND type = 1 ORDER BY hotcue"
        ).fetchall()
    ]
    main_cue_pos = conn.execute(
        "SELECT position FROM cues WHERE track_id = 1 AND type = 2"
    ).fetchone()[0]
    cuepoint = conn.execute("SELECT cuepoint FROM library WHERE id = 1").fetchone()[0]
    conn.close()

    assert new_slot1 == orig_slot1
    assert slots == [0, 1, 2, 3]
    expected_pos = analysis.hotcues[0].position
    assert main_cue_pos == expected_pos
    assert cuepoint == expected_pos
    assert db.verify_integrity()


@needs_author_library
def test_mixxx_db_crates_backup_and_restore(tmp_path: Path) -> None:
    tmp_db = _copy_real_db_to_tmp(tmp_path)
    db = MixxxDB(tmp_db, allow_tmp_db=True)

    backup_path = db.backup()
    assert backup_path.exists()
    assert ".bak-" in backup_path.name

    crate_id = db.ensure_crate("EDM + Hip-Hop (Auto-Cued)")
    assert db.ensure_crate("EDM + Hip-Hop (Auto-Cued)") == crate_id

    db.add_to_crate(crate_id, [1, 16, 29])
    db.add_to_crate(crate_id, [16, 47, 50, 1])

    conn = sqlite3.connect(str(tmp_db))
    crate_count = conn.execute("SELECT count FROM crates WHERE id = ?", (crate_id,)).fetchone()[0]
    actual_count = conn.execute(
        "SELECT COUNT(*) FROM crate_tracks WHERE crate_id = ?", (crate_id,)
    ).fetchone()[0]
    conn.close()
    assert crate_count == 5
    assert actual_count == 5
    assert db.verify_integrity()

    MixxxDB.restore(backup_path, tmp_db)
    conn = sqlite3.connect(str(tmp_db))
    restored_crates = conn.execute(
        "SELECT COUNT(*) FROM crates WHERE name = 'EDM + Hip-Hop (Auto-Cued)'"
    ).fetchone()[0]
    conn.close()
    assert restored_crates == 0
    assert db.verify_integrity()


def test_mixxx_db_refuses_write_when_mixxx_running(monkeypatch: pytest.MonkeyPatch) -> None:
    # The guard only protects the live library, wherever this platform keeps it.
    db = MixxxDB(DEFAULT_DB_PATH)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode=0),
    )
    with pytest.raises(RuntimeError, match="Mixxx is currently running"):
        db.ensure_mixxx_closed(timeout_sec=0.0)


@needs_author_library
def test_classifier_against_real_library(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest = classify_library(REAL_DB_PATH, out_manifest=manifest_path)

    assert manifest_path.exists()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["summary"] == manifest["summary"]
    assert manifest["summary"]["total"] == 800
    assert manifest["summary"]["selected"] == (
        manifest["summary"]["edm"] + manifest["summary"]["hip_hop"]
    )

    by_id = {t["track_id"]: t for t in manifest["tracks"]}

    for tid in (1, 16, 29, 47):
        assert by_id[tid]["category"] == "EDM", f"expected EDM for {tid}: {by_id[tid]}"
    assert by_id[50]["category"] == "Hip-Hop", f"expected Hip-Hop for 50: {by_id[50]}"

    for tid in (8, 17, 25, 33, 34, 56, 458, 460, 551):
        assert by_id[tid]["category"] == "Excluded", f"expected Excluded for {tid}: {by_id[tid]}"

    assert by_id[697]["category"] == "EDM", f"Votabias should not be excluded: {by_id[697]}"


@needs_author_library
def test_export_db_for_host(tmp_path: Path) -> None:
    src_db = _copy_real_db_to_tmp(tmp_path, name="src.sqlite")
    out_db = tmp_path / "exported" / "pacu_mixxxdb.sqlite"

    src_before = src_db.read_bytes()
    result = export_db_for_host(
        src_db=src_db,
        out_db=out_db,
        old_prefix="/home/slientbob/",
        new_prefix="/home/pacu-7050/",
    )

    assert result["tracks_rewritten"] == 800
    assert result["directories_rewritten"] == 1
    assert result["out_db"] == str(out_db)
    assert src_db.read_bytes() == src_before

    conn = sqlite3.connect(f"file:{out_db}?mode=ro", uri=True)
    try:
        old_loc_count = conn.execute(
            "SELECT COUNT(*) FROM track_locations WHERE location LIKE '/home/slientbob/%'"
        ).fetchone()[0]
        new_loc_count = conn.execute(
            "SELECT COUNT(*) FROM track_locations WHERE location LIKE '/home/pacu-7050/Music/Mixxx/%'"
        ).fetchone()[0]
        new_dir_count = conn.execute(
            "SELECT COUNT(*) FROM track_locations WHERE directory LIKE '/home/pacu-7050/Music/Mixxx%'"
        ).fetchone()[0]
        dir_rows = [
            r[0] for r in conn.execute("SELECT directory FROM directories").fetchall()
        ]
        integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    finally:
        conn.close()

    assert old_loc_count == 0
    assert new_loc_count == 800
    assert new_dir_count == 800
    assert dir_rows == ["/home/pacu-7050/Music/Mixxx"]
    assert integrity == "ok"

    with pytest.raises(ValueError, match="differ"):
        export_db_for_host(src_db, src_db)

