# mixxx-auto-cue

Developing on Linux, macOS or Windows: see [AGENTS.md](AGENTS.md).

Constant **BeatGrid-2.0** kick-phase quantization and automatic 8-slot **Hotcue** placement for Mixxx (`~/.mixxx/mixxxdb.sqlite`), tailored for EDM and Hip-Hop libraries.

## Why?

Stock beat trackers often leave a subtle phase offset (5–25 ms) or drift slowly over a 3–5 minute song, or place Bar-1 downbeats mid-phrase. `mixxx-auto-cue` solves both:

1. **Exact constant tempo + sub-ms kick-phase lock**: Uses neural `beat_this` (`models/beat_this-final0.ckpt`) with a `librosa+kick` fallback, fits a global constant BPM via RANSAC linear regression, verifies drift consistency across the full track for studio tempo quantization (integer / `.5` BPM), and sweeps a `25–130 Hz` sub-bass kick attack envelope at `44.1 kHz` (`hop=128`, `0.5 ms` → `0.05 ms` search) to lock the beatgrid onto the **front edge of the kick transient**.
2. **Exact Mixxx `BeatGrid-2.0` math**: Encodes `(bpm, first_beat_frame)` cleanly and computes every hotcue strictly on a Bar-1 downbeat:
   - `frame_float = first_beat_frame + (bar_index * 4) * samplerate * 60.0 / bpm`
   - `cues.position = round(2.0 * frame_float)` *(Mixxx stores stereo sample offsets)*
   - `grid_error_ms < 0.02 ms` relative to the written beatgrid.
3. **Bar-level structural segmentation**: Computes bar-synchronous sub-bass (`25–120 Hz`), full-band, high-frequency (`4–12 kHz`), and percussive flux envelopes plus a **Foote checkerboard novelty curve** over Chroma + MFCC features to place up to 8 chronologically ordered, phrase-aware hotcues separated by `>= 4 bars`.

## Architecture

- `mixxx_auto_cue/__init__.py` — Shared contracts (`HotcueSpec`, `TrackAnalysis`, `HOTCUE_SLOTS`).
- `mixxx_auto_cue/beatgrid_proto.py` — Mixxx `BeatGrid-2.0` protobuf encoder/decoder.
- `mixxx_auto_cue/mixxx_db.py` — Safe SQLite reader/writer with backup, restore, integrity check, and Mixxx-running guard.
- `mixxx_auto_cue/classifier.py` — Read-only library classifier producing `edm_hiphop_manifest.json` (`EDM`, `Hip-Hop`, `Excluded`).
- `mixxx_auto_cue/analyzer.py` — Beat tracking (`beat_this` / `librosa+kick`), sub-ms kick-phase locking, Bar-1 downbeat voting, and 8-slot hotcue placement.
- `mixxx_auto_cue/cli.py` — Command-line interface (`--classify`, `--pilot`, `--tracks`, `--from-manifest`, `--dry-run`, `--restore`).

## Hotcue Map (Slots 1–8)

| Hotcue | `cues.hotcue` | Label | Color | Purpose |
|---|---|---|---|---|
| HC 1 | `0` | `Intro` | `#22C55E` | First audible musical/rhythmic bar (`> -42 dBFS`) |
| HC 2 | `1` | `Build 1` | `#EAB308` | Rising high-freq/snare build leading into Drop 1 |
| HC 3 | `2` | `DROP 1` | `#EF4444` | First major sub-bass drop / chorus entry |
| HC 4 | `3` | `Break` | `#3B82F6` | Lowest-energy valley / vocal breakdown / bridge |
| HC 5 | `4` | `Build 2` | `#F97316` | Build/riser phrase between Break and Drop 2 |
| HC 6 | `5` | `DROP 2` | `#EC4899` | Second major drop / final chorus peak |
| HC 7 | `6` | `Switch` | `#06B6D4` | Secondary bridge / beat switch / 3rd climax (optional) |
| HC 8 | `7` | `Outro` | `#A855F7` | Clean mix-out Bar-1 downbeat near `[76%..94%]` |

## macOS: cue newly added songs

```bash
./install-macos.sh      # once
mixxx-cue-new           # after adding songs
```

In Mixxx, run *Library -> Rescan Library* so the new songs are listed, quit
Mixxx, then run `mixxx-cue-new`. It only touches tracks with no hotcues and no
locked BPM, and backs up the library first.

## Usage

Always activate or call the project virtualenv (`.venv/bin/python`).

```bash
# 1. Classify library read-only into EDM / Hip-Hop / Excluded
.venv/bin/python -m mixxx_auto_cue.cli --classify --manifest edm_hiphop_manifest.json

# 2. Dry-run on a single track or the 5-track pilot (never touches DB)
.venv/bin/python -m mixxx_auto_cue.cli --tracks 1 --dry-run
.venv/bin/python -m mixxx_auto_cue.cli --pilot --dry-run

# 3. Fast fallback without neural beat_this model
.venv/bin/python -m mixxx_auto_cue.cli --tracks 1 --dry-run --no-neural

# 4. Write pilot tracks (Close Mixxx first! Automatic backup is created.)
.venv/bin/python -m mixxx_auto_cue.cli --pilot --overwrite

# 5. Batch-process all classified EDM & Hip-Hop tracks in parallel
.venv/bin/python -m mixxx_auto_cue.cli --from-manifest edm_hiphop_manifest.json --overwrite --workers 4
```

### Key CLI Flags

- `--db <path>`: Path to Mixxx database (default: `~/.mixxx/mixxxdb.sqlite`).
- `--classify`: Read-only classification pass.
- `--manifest <path>`: Output JSON path for `--classify` (default: `edm_hiphop_manifest.json`).
- `--pilot`: Select pilot track IDs `1,29,47,16,50`.
- `--tracks <ids>`: Comma-separated Mixxx library track IDs.
- `--from-manifest <path>`: Select all `EDM` and `Hip-Hop` tracks from a manifest JSON.
- `--dry-run`: Analyze and print the summary table without modifying the database.
- `--overwrite`: Replace existing hotcues (`type=1`) for processed tracks.
- `--no-backup`: Skip automatic timestamped SQLite backup.
- `--crate <name>`: Crate name for processed tracks (default: `"EDM + Hip-Hop (Auto-Cued)"`).
- `--workers <n>`: Parallel worker processes (default: `1`).
- `--no-neural`: Force `librosa+kick` fallback instead of `beat_this`.
- `--restore <bak>`: Restore a backup SQLite database and verify integrity.

## Backup & Restore Workflow

Before writing to `~/.mixxx/mixxxdb.sqlite`, `MixxxDB`:

1. Verifies **Mixxx is closed** (`pgrep -x mixxx`).
2. Creates a consistent SQLite backup at `~/.mixxx/mixxxdb.sqlite.bak-YYYYMMDD-HHMMSS` (unless `--no-backup` is passed).
3. Applies `BeatGrid-2.0`, `bpm_lock = 1`, and hotcues transactionally.
4. Runs `PRAGMA integrity_check` after writing.

To roll back to a backup:

```bash
.venv/bin/python -m mixxx_auto_cue.cli --restore ~/.mixxx/mixxxdb.sqlite.bak-YYYYMMDD-HHMMSS
```

## Testing

```bash
.venv/bin/python -m pytest -v
```
