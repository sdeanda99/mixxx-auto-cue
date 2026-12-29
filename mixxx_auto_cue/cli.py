"""CLI entry point for mixxx-auto-cue."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Any

from . import TrackAnalysis
from .analyzer import DEFAULT_MODEL_PATH, analyze_track
from .classifier import classify_library
from .mixxx_db import DEFAULT_CRATE_NAME, DEFAULT_DB_PATH, MixxxDB

PILOT_TRACK_IDS = [1, 29, 47, 16, 50]


def _fmt_time(sec: float) -> str:
    """Format seconds as mm:ss.ms (millisecond precision)."""
    total_ms = int(round(max(0.0, sec) * 1000.0))
    minutes, rem_ms = divmod(total_ms, 60_000)
    seconds, ms = divmod(rem_ms, 1000)
    return f"{minutes:02d}:{seconds:02d}.{ms:03d}"


def _parse_track_ids(raw: str) -> list[int]:
    ids: list[int] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        ids.append(int(token))
    if not ids:
        raise ValueError("No valid track IDs provided to --tracks.")
    return ids


def _load_manifest_track_ids(manifest_path: str | Path) -> list[int]:
    p = Path(manifest_path).expanduser().resolve()
    data = json.loads(p.read_text(encoding="utf-8"))
    tracks = data.get("tracks", [])
    return [
        int(t["track_id"])
        for t in tracks
        if t.get("category") in ("EDM", "Hip-Hop")
    ]


def _analyze_worker(
    row: dict[str, Any],
    model_path: str | None,
) -> TrackAnalysis:
    return analyze_track(
        path=row["path"],
        samplerate=int(row["samplerate"] or 44100),
        track_id=int(row["id"]),
        title=row.get("title") or "",
        artist=row.get("artist"),
        old_bpm=float(row["bpm"]) if row.get("bpm") else None,
        duration_sec=float(row["duration"]) if row.get("duration") else None,
        model_path=model_path,
    )


def _print_analysis_table(analyses: list[TrackAnalysis]) -> None:
    if not analyses:
        print("No tracks analyzed.")
        return

    print("")
    header = (
        f"{'ID':>4}  {'Artist - Title':<42}  {'BPM (Old -> New)':<20}  "
        f"{'1st Beat':<10}  {'Method/Conf':<19}"
    )
    print(header)
    print("-" * len(header))

    for a in analyses:
        artist_title = f"{a.artist} - {a.title}" if a.artist else a.title
        if len(artist_title) > 42:
            artist_title = artist_title[:39] + "..."
        old_str = f"{a.old_bpm:.2f}" if a.old_bpm is not None else "n/a"
        bpm_str = f"{old_str} -> {a.bpm:.2f}"
        first_str = f"{a.first_beat_sec:.3f}s"
        mc_str = f"{a.method} ({a.confidence:.2f})"
        print(
            f"{a.track_id:>4}  {artist_title:<42}  {bpm_str:<20}  "
            f"{first_str:<10}  {mc_str:<19}"
        )
        if a.hotcues:
            cue_parts = [
                f"HC{hc.slot + 1} {hc.label}: {_fmt_time(hc.time_sec)} (Bar {hc.bar_index}, err {hc.grid_error_ms:.3f}ms)"
                for hc in sorted(a.hotcues, key=lambda c: c.slot)
            ]
            # Print cues in readable 2-per-line chunks
            for i in range(0, len(cue_parts), 2):
                print("      " + "  |  ".join(cue_parts[i : i + 2]))
        else:
            print("      (no hotcues placed)")
    print("")


def _print_classify_summary(manifest: dict[str, Any], out_manifest: Path) -> None:
    s = manifest["summary"]
    print(f"Classified {s['total']} tracks from {manifest['db_path']}")
    print(
        f"  Selected: {s['selected']}  "
        f"(EDM: {s['edm']}, Hip-Hop: {s['hip_hop']}, Excluded: {s['excluded']})"
    )
    print(f"  Manifest written to: {out_manifest}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mixxx-auto-cue",
        description="Constant BeatGrid-2.0 kick-phase locker and 8-slot hotcue generator for Mixxx.",
    )
    parser.add_argument(
        "--db",
        default=str(DEFAULT_DB_PATH),
        help=f"Path to Mixxx SQLite database (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Classify the Mixxx library (read-only) into EDM, Hip-Hop, and Excluded.",
    )
    parser.add_argument(
        "--manifest",
        default="edm_hiphop_manifest.json",
        help="Output manifest path for --classify (default: edm_hiphop_manifest.json).",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=f"Run on pilot track IDs: {','.join(str(x) for x in PILOT_TRACK_IDS)}.",
    )
    parser.add_argument(
        "--tracks",
        default=None,
        help="Comma-separated list of Mixxx track IDs to analyze (e.g. 1,29,47).",
    )
    parser.add_argument(
        "--new",
        action="store_true",
        help="Analyze every track that has no hotcues and no locked BPM.",
    )
    parser.add_argument(
        "--from-manifest",
        default=None,
        help="Analyze all EDM and Hip-Hop tracks listed in a manifest JSON file.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze and print results without modifying the database.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing hotcues (type=1) on analyzed tracks.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a SQLite backup before modifying the database.",
    )
    parser.add_argument(
        "--crate",
        default=DEFAULT_CRATE_NAME,
        help=f'Mixxx crate name for processed tracks (default: "{DEFAULT_CRATE_NAME}").',
    )
    parser.add_argument(
        "--restore",
        default=None,
        help="Restore a SQLite backup file into --db and exit.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes for parallel analysis (default: 1).",
    )
    parser.add_argument(
        "--no-neural",
        action="store_true",
        help="Disable neural beat_this tracker and use librosa+kick fallback.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    db_path = Path(args.db).expanduser().resolve()

    if args.restore is not None:
        backup_path = Path(args.restore).expanduser().resolve()
        MixxxDB.restore(backup_path, db_path)
        print(f"Restored {backup_path} -> {db_path} (integrity check OK)")
        return 0

    if args.classify:
        out_manifest = Path(args.manifest).expanduser().resolve()
        manifest = classify_library(db_path, out_manifest=out_manifest)
        _print_classify_summary(manifest, out_manifest)
        if not (args.pilot or args.tracks or args.from_manifest or args.new):
            return 0

    # Determine selected track IDs
    selected_ids: list[int] = []
    if args.pilot:
        selected_ids.extend(PILOT_TRACK_IDS)
    if args.tracks:
        selected_ids.extend(_parse_track_ids(args.tracks))
    if args.from_manifest:
        selected_ids.extend(_load_manifest_track_ids(args.from_manifest))

    if args.new:
        new_ids = MixxxDB(db_path).new_track_ids()
        if not new_ids and not selected_ids:
            print("No new tracks: everything in the library already has cues.")
            return 0
        selected_ids.extend(new_ids)

    # Deduplicate preserving order
    seen: set[int] = set()
    track_ids: list[int] = []
    for tid in selected_ids:
        if tid not in seen:
            seen.add(tid)
            track_ids.append(tid)

    if not track_ids:
        parser.print_help()
        return 1

    db = MixxxDB(db_path)
    if not args.dry_run:
        # Fail now rather than after minutes of analysis.
        db.ensure_mixxx_closed()
    rows = db.get_tracks(track_ids)
    if not rows:
        print(f"No matching active tracks found in {db_path} for IDs: {track_ids}", file=sys.stderr)
        return 1

    found_ids = {int(r["id"]) for r in rows}
    missing = [tid for tid in track_ids if tid not in found_ids]
    if missing:
        print(f"Warning: Track IDs not found or deleted: {missing}", file=sys.stderr)

    model_path: str | None = None if args.no_neural else str(DEFAULT_MODEL_PATH)
    if model_path is not None and not Path(model_path).is_file():
        print(
            f"Warning: Neural checkpoint not found at {model_path}; using librosa+kick fallback.",
            file=sys.stderr,
        )
        model_path = None

    analyses: list[TrackAnalysis] = []
    failures: list[tuple[int, str]] = []
    workers = max(1, int(args.workers))

    if workers == 1 or len(rows) == 1:
        for row in rows:
            tid = int(row["id"])
            try:
                analyses.append(_analyze_worker(row, model_path))
            except Exception as exc:
                failures.append((tid, str(exc)))
                print(f"Error analyzing track {tid}: {exc}", file=sys.stderr)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(_analyze_worker, row, model_path): int(row["id"]) for row in rows}
            for fut in as_completed(fut_map):
                tid = fut_map[fut]
                try:
                    analyses.append(fut.result())
                except Exception as exc:
                    failures.append((tid, str(exc)))
                    print(f"Error analyzing track {tid}: {exc}", file=sys.stderr)

    # Sort output by input track ID order
    order = {tid: idx for idx, tid in enumerate(track_ids)}
    analyses.sort(key=lambda a: order.get(a.track_id, 10**9))

    _print_analysis_table(analyses)

    if args.dry_run:
        print(f"Dry run complete: {len(analyses)} succeeded, {len(failures)} failed. Database untouched.")
        return 0 if analyses else 1

    if not analyses:
        print("No tracks succeeded; database untouched.", file=sys.stderr)
        return 1

    db.ensure_mixxx_closed()
    if not args.no_backup:
        bak = db.backup()
        print(f"Backup created: {bak}")

    for analysis in analyses:
        db.apply_track_analysis(analysis, overwrite_hotcues=args.overwrite)

    crate_id = db.ensure_crate(args.crate)
    db.add_to_crate(crate_id, [a.track_id for a in analyses])

    ok = db.verify_integrity()
    print(
        f"Updated {len(analyses)} track(s) in {db_path} | crate='{args.crate}' (id={crate_id}) | "
        f"integrity={'ok' if ok else 'FAILED'} | failures={len(failures)}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
