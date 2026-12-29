#!/usr/bin/env bash
# Set up mixxx-auto-cue on macOS: Python environment, neural beat tracker,
# model file and the `mixxx-cue-new` command. Needs uv and Homebrew.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

[[ -d .venv ]] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[neural]' soxr pytest 'numpy<2.4' 'numba>=0.62,!=0.63.0b1' \
    'beat_this @ git+https://github.com/CPJKU/beat_this'

if [[ ! -f models/beat_this-final0.ckpt ]]; then
    mkdir -p models
    curl -fL -o models/beat_this-final0.ckpt \
        https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt
fi

ln -sf "$ROOT/mixxx-cue-new" "$(brew --prefix)/bin/mixxx-cue-new"
echo "Done. Add songs in Mixxx (Library -> Rescan Library), quit Mixxx, then run: mixxx-cue-new"
