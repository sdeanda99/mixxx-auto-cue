"""Export a Mixxx SQLite library with rewritten home/music path prefixes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3


def export_db_for_host(
    src_db: str | Path,
    out_db: str | Path,
    old_prefix: str = "/home/slientbob/",
    new_prefix: str = "/home/pacu-7050/",
) -> dict[str, int | str]:
    """Copy ``src_db`` to ``out_db`` and rewrite path prefixes for another host."""
    src_path = Path(src_db).expanduser().resolve()
    out_path = Path(out_db).expanduser().resolve()

    if not src_path.exists():
        raise FileNotFoundError(f"Source database not found: {src_path}")
    if src_path == out_path:
        raise ValueError("out_db must differ from src_db")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    src_conn = sqlite3.connect(f"file:{src_path}?mode=ro", uri=True)
    try:
        dst_conn = sqlite3.connect(str(out_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
    finally:
        src_conn.close()

    conn = sqlite3.connect(str(out_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }

        tracks_rewritten = 0
        directories_rewritten = 0
        prefix_len = len(old_prefix)

        with conn:
            if "track_locations" in tables:
                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(track_locations)").fetchall()
                }
                if "location" in cols:
                    cur = conn.execute(
                        """
                        UPDATE track_locations
                        SET location = ? || substr(location, ?)
                        WHERE substr(location, 1, ?) = ?
                        """,
                        (new_prefix, prefix_len + 1, prefix_len, old_prefix),
                    )
                    tracks_rewritten = cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0
                if "directory" in cols:
                    conn.execute(
                        """
                        UPDATE track_locations
                        SET directory = ? || substr(directory, ?)
                        WHERE substr(directory, 1, ?) = ?
                        """,
                        (new_prefix, prefix_len + 1, prefix_len, old_prefix),
                    )

            if "directories" in tables:
                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(directories)").fetchall()
                }
                if "directory" in cols:
                    cur = conn.execute(
                        """
                        UPDATE directories
                        SET directory = ? || substr(directory, ?)
                        WHERE substr(directory, 1, ?) = ?
                        """,
                        (new_prefix, prefix_len + 1, prefix_len, old_prefix),
                    )
                    directories_rewritten = cur.rowcount if cur.rowcount is not None and cur.rowcount > 0 else 0

        integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
        if not (len(integrity_rows) == 1 and str(integrity_rows[0][0]).lower() == "ok"):
            raise RuntimeError(f"Exported DB failed integrity check: {integrity_rows}")
    finally:
        conn.close()

    return {
        "tracks_rewritten": tracks_rewritten,
        "directories_rewritten": directories_rewritten,
        "out_db": str(out_db),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a Mixxx SQLite database with rewritten path prefixes.",
    )
    parser.add_argument("--src", required=True, help="Source mixxxdb.sqlite path")
    parser.add_argument("--out", required=True, help="Destination SQLite path")
    parser.add_argument(
        "--old-prefix",
        default="/home/slientbob/",
        help="Path prefix to replace (default: /home/slientbob/)",
    )
    parser.add_argument(
        "--new-prefix",
        default="/home/pacu-7050/",
        help="Replacement path prefix (default: /home/pacu-7050/)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = export_db_for_host(
        src_db=args.src,
        out_db=args.out,
        old_prefix=args.old_prefix,
        new_prefix=args.new_prefix,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
