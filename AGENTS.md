# Developing mixxx-auto-cue

Directions for people and coding agents working on Linux, macOS or Windows.

## Status

| System | State |
| --- | --- |
| Linux | Supported. The original platform. |
| macOS | Supported. |
| Windows | Not ported. Do not run it against a real library there yet. |

## Linux

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e '.[neural]' soxr pytest 'numpy<2.4' 'numba>=0.62,!=0.63.0b1' 'beat_this @ git+https://github.com/CPJKU/beat_this'
pytest
```

The neural model goes in `models/beat_this-final0.ckpt`; `install-macos.sh` shows where to download it. The library is `~/.mixxx/mixxxdb.sqlite`. A Flatpak Mixxx keeps it elsewhere: pass `--db`.

## macOS

```bash
./install-macos.sh
.venv/bin/pytest
mixxx-cue-new --dry-run
```

The library is inside the Mixxx sandbox container; the default path handles that.

## Where platform code lives

All in `mixxx_auto_cue/mixxx_db.py`: the default library path and the "is Mixxx running" check.

## Porting to Windows

1. Library path: `%LOCALAPPDATA%\Mixxx\mixxxdb.sqlite`.
2. Running check: it calls `pgrep`, which Windows does not have. Use `tasklist`. This check protects your library, so do it before anything writes there.
3. Commands: `mixxx-cue-new` and the installer are bash. Add PowerShell versions.
4. Add `windows-latest` to the CI matrix.

Tests that need the original author's library are skipped everywhere else.

## Rules for every change

- Keep Linux, macOS and Windows in mind. Put platform code in its own file or behind a platform guard; keep shared logic free of it.
- A change is done when the CI checks pass. Say which systems you actually ran it on.
- Commit and push finished work, so the other machines can pull it. Pull before you start.
- When you add a dependency or a platform file, update this guide and the workflow in `.github/workflows/`.
