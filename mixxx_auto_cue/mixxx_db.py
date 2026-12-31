"""Safe SQLite reader/writer for Mixxx's ``mixxxdb.sqlite`` library."""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import sqlite3
import subprocess
import time
from typing import Any

from . import HotcueSpec, TrackAnalysis
from .beatgrid_proto import encode_beatgrid_20, encode_beatmap_10

DEFAULT_DB_PATH = Path("~/.mixxx/mixxxdb.sqlite")
DEFAULT_CRATE_NAME = "EDM + Hip-Hop (Auto-Cued)"


def _is_mixxx_running() -> bool:
    result = subprocess.run(
        ["pgrep", "-x", "mixxx"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def _resolve_real_db() -> Path:
    return DEFAULT_DB_PATH.expanduser().resolve()


class MixxxDB:
    """Wrapper around Mixxx's SQLite database with backups and safety checks."""

    def __init__(
        self,
        db_path: str | Path = "~/.mixxx/mixxxdb.sqlite",
        *,
        allow_tmp_db: bool = False,
    ) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.allow_tmp_db = allow_tmp_db

    @property
    def is_real_db(self) -> bool:
        return self.db_path == _resolve_real_db()

    def _connect_ro(self) -> sqlite3.Connection:
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _connect_rw(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def ensure_mixxx_closed(
        self,
        timeout_sec: float = 0.0,
        poll_interval: float = 0.25,
    ) -> None:
        """Refuse to write to the live Mixxx database while Mixxx is running."""
        if self.allow_tmp_db or not self.is_real_db:
            return

        deadline = time.monotonic() + max(0.0, timeout_sec)
        while _is_mixxx_running():
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    "Mixxx is currently running. Close Mixxx before writing to "
                    f"{self.db_path}."
                )
            time.sleep(poll_interval)

    def backup(self, backup_path: str | Path | None = None) -> Path:
        """Create a consistent SQLite backup copy and return its path."""
        if backup_path is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            dest = self.db_path.parent / f"{self.db_path.name}.bak-{stamp}"
        else:
            dest = Path(backup_path).expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)

        src_conn = self._connect_ro()
        try:
            dst_conn = sqlite3.connect(str(dest))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        return dest

    def get_tracks(self, track_ids: list[int] | None = None) -> list[dict[str, Any]]:
        """Return active library tracks joined with their file paths."""
        if track_ids is not None and len(track_ids) == 0:
            return []

        base_sql = """
            SELECT
                l.id,
                l.artist,
                l.title,
                l.album,
                l.genre,
                l.bpm,
                l.samplerate,
                l.channels,
                l.duration,
                l.beats_version,
                l.bpm_lock,
                tl.location AS path
            FROM library l
            JOIN track_locations tl ON l.location = tl.id
            WHERE l.mixxx_deleted = 0
        """
        params: list[Any] = []
        if track_ids is not None:
            placeholders = ",".join("?" for _ in track_ids)
            base_sql += f" AND l.id IN ({placeholders})"
            params.extend(int(tid) for tid in track_ids)
        base_sql += " ORDER BY l.id"

        conn = self._connect_ro()
        try:
            rows = conn.execute(base_sql, params).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def apply_track_analysis(
        self,
        analysis: TrackAnalysis,
        overwrite_hotcues: bool = True,
        update_main_cue: bool = False,
    ) -> None:
        """Write BeatGrid-2.0, locked BPM, and hotcues for one track."""
        self.ensure_mixxx_closed()
        beats_blob = encode_beatgrid_20(analysis.bpm, analysis.first_beat_frame)

        conn = self._connect_rw()
        try:
            with conn:
                exists = conn.execute(
                    "SELECT id FROM library WHERE id = ?",
                    (analysis.track_id,),
                ).fetchone()
                if exists is None:
                    raise ValueError(f"Track id {analysis.track_id} not found in library")

                conn.execute(
                    """
                    UPDATE library
                    SET bpm = ?,
                        beats = ?,
                        beats_version = 'BeatGrid-2.0',
                        beats_sub_version = '',
                        bpm_lock = 1
                    WHERE id = ?
                    """,
                    (float(analysis.bpm), beats_blob, analysis.track_id),
                )

                if overwrite_hotcues:
                    conn.execute(
                        "DELETE FROM cues WHERE track_id = ? AND type = 1",
                        (analysis.track_id,),
                    )
                    existing_slots: set[int] = set()
                else:
                    rows = conn.execute(
                        "SELECT hotcue FROM cues WHERE track_id = ? AND type = 1",
                        (analysis.track_id,),
                    ).fetchall()
                    existing_slots = {int(r["hotcue"]) for r in rows}

                for hc in analysis.hotcues:
                    if not overwrite_hotcues and hc.slot in existing_slots:
                        continue
                    conn.execute(
                        """
                        INSERT INTO cues (track_id, type, position, length, hotcue, label, color)
                        VALUES (?, 1, ?, 0, ?, ?, ?)
                        """,
                        (
                            analysis.track_id,
                            hc.position,
                            int(hc.slot),
                            hc.label,
                            int(hc.color),
                        ),
                    )
                    existing_slots.add(int(hc.slot))

                if update_main_cue and analysis.hotcues:
                    primary = min(analysis.hotcues, key=lambda h: h.slot)
                    conn.execute(
                        "UPDATE library SET cuepoint = ? WHERE id = ?",
                        (primary.position, analysis.track_id),
                    )
                    main_row = conn.execute(
                        "SELECT id FROM cues WHERE track_id = ? AND type = 2 LIMIT 1",
                        (analysis.track_id,),
                    ).fetchone()
                    if main_row is not None:
                        conn.execute(
                            "UPDATE cues SET position = ? WHERE id = ?",
                            (primary.position, main_row["id"]),
                        )
                    else:
                        conn.execute(
                            """
                            INSERT INTO cues (track_id, type, position, length, hotcue, label, color)
                            VALUES (?, 2, ?, 0, -1, '', ?)
                            """,
                            (analysis.track_id, primary.position, int(primary.color)),
                        )
        finally:
            conn.close()

    def write_beatmap_and_cues(
        self,
        track_id: int,
        beat_frames: list[int],
        nominal_bpm: float,
        hotcues: list[HotcueSpec],
        overwrite_hotcues: bool = True,
    ) -> None:
        """Write variable-tempo BeatMap-1.0, locked nominal BPM, and hotcues for one track."""
        self.ensure_mixxx_closed()
        bpm_f = float(nominal_bpm)
        if not math.isfinite(bpm_f) or bpm_f <= 0.0:
            raise ValueError(f"nominal_bpm must be finite and positive, got {nominal_bpm!r}")
        beats_blob = encode_beatmap_10(beat_frames)
        tid = int(track_id)

        conn = self._connect_rw()
        try:
            with conn:
                exists = conn.execute(
                    "SELECT id FROM library WHERE id = ?",
                    (tid,),
                ).fetchone()
                if exists is None:
                    raise ValueError(f"Track id {tid} not found in library")

                conn.execute(
                    """
                    UPDATE library
                    SET bpm = ?,
                        beats = ?,
                        beats_version = 'BeatMap-1.0',
                        beats_sub_version = '',
                        bpm_lock = 1
                    WHERE id = ?
                    """,
                    (bpm_f, beats_blob, tid),
                )

                if overwrite_hotcues:
                    conn.execute(
                        "DELETE FROM cues WHERE track_id = ? AND type = 1",
                        (tid,),
                    )
                    existing_slots: set[int] = set()
                else:
                    rows = conn.execute(
                        "SELECT hotcue FROM cues WHERE track_id = ? AND type = 1",
                        (tid,),
                    ).fetchall()
                    existing_slots = {int(r["hotcue"]) for r in rows}

                for hc in hotcues:
                    if not overwrite_hotcues and hc.slot in existing_slots:
                        continue
                    conn.execute(
                        """
                        INSERT INTO cues (track_id, type, position, length, hotcue, label, color)
                        VALUES (?, 1, ?, 0, ?, ?, ?)
                        """,
                        (
                            tid,
                            int(hc.position),
                            int(hc.slot),
                            hc.label,
                            int(hc.color),
                        ),
                    )
                    existing_slots.add(int(hc.slot))

                if hotcues:
                    primary = min(hotcues, key=lambda h: h.slot)
                    cuepoint = int(round(2.0 * primary.frame))
                    conn.execute(
                        "UPDATE library SET cuepoint = ? WHERE id = ?",
                        (cuepoint, tid),
                    )
        finally:
            conn.close()

    def ensure_crate(self, name: str = DEFAULT_CRATE_NAME) -> int:
        """Return the crate ID for ``name``, creating it if missing."""
        self.ensure_mixxx_closed()
        conn = self._connect_rw()
        try:
            with conn:
                row = conn.execute(
                    "SELECT id FROM crates WHERE name = ?",
                    (name,),
                ).fetchone()
                if row is not None:
                    return int(row["id"])
                cur = conn.execute(
                    """
                    INSERT INTO crates (name, count, show, locked, autodj_source)
                    VALUES (?, 0, 1, 0, 0)
                    """,
                    (name,),
                )
                assert cur.lastrowid is not None
                return int(cur.lastrowid)
        finally:
            conn.close()

    def add_to_crate(self, crate_id: int, track_ids: list[int]) -> None:
        """Add tracks to a crate (ignoring duplicates) and sync ``crates.count``."""
        self.ensure_mixxx_closed()
        conn = self._connect_rw()
        try:
            with conn:
                for tid in track_ids:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO crate_tracks (crate_id, track_id)
                        VALUES (?, ?)
                        """,
                        (int(crate_id), int(tid)),
                    )
                (count,) = conn.execute(
                    "SELECT COUNT(*) FROM crate_tracks WHERE crate_id = ?",
                    (int(crate_id),),
                ).fetchone()
                conn.execute(
                    "UPDATE crates SET count = ? WHERE id = ?",
                    (int(count), int(crate_id)),
                )
        finally:
            conn.close()

    def verify_integrity(self) -> bool:
        """Return True iff SQLite ``PRAGMA integrity_check`` reports ``ok``."""
        conn = self._connect_ro()
        try:
            rows = conn.execute("PRAGMA integrity_check").fetchall()
            return len(rows) == 1 and str(rows[0][0]).lower() == "ok"
        finally:
            conn.close()

    @staticmethod
    def restore(backup_path: str | Path, target_db: str | Path) -> None:
        """Restore a SQLite backup into ``target_db`` safely."""
        src = Path(backup_path).expanduser().resolve()
        dst = Path(target_db).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(f"Backup file not found: {src}")
        if dst == _resolve_real_db() and _is_mixxx_running():
            raise RuntimeError(
                f"Mixxx is currently running. Close Mixxx before restoring {dst}."
            )

        dst.parent.mkdir(parents=True, exist_ok=True)
        src_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        try:
            dst_conn = sqlite3.connect(str(dst))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()

        check_conn = sqlite3.connect(f"file:{dst}?mode=ro", uri=True)
        try:
            rows = check_conn.execute("PRAGMA integrity_check").fetchall()
            if not (len(rows) == 1 and str(rows[0][0]).lower() == "ok"):
                raise RuntimeError(f"Restored DB failed integrity check: {rows}")
        finally:
            check_conn.close()
