#!/usr/bin/env bash
# One-time setup on a Colab GPU runtime (or any Linux box with a CUDA GPU).
#   1. openpi + its JAX env       -> runs the π0.5 policy server
#   2. a Python 3.8 LIBERO env    -> runs the sim and our code (the client)
# The two talk over a websocket on localhost:8000, as in openpi's LIBERO example.
set -euo pipefail

WORK=${WORK:-/content}
REPO_DIR=${REPO_DIR:-$WORK/rl-adversary}
OPENPI_DIR=${OPENPI_DIR:-$WORK/openpi}
CLIENT_VENV=${CLIENT_VENV:-$WORK/libero-venv}

echo "== system packages (EGL/OSMesa for headless MuJoCo, ffmpeg for videos)"
apt-get -qq update
apt-get -qq install -y libegl1 libgl1 libosmesa6-dev libglew-dev patchelf ffmpeg >/dev/null

if ! command -v uv >/dev/null; then
  echo "== installing uv"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
# Colab sets UV_SYSTEM_PYTHON=1, which makes `uv pip` install into Colab's own
# Python (/usr, 3.13) even with a venv active. Unset it, and name the venv's
# Python explicitly in every `uv pip` call below.
unset UV_SYSTEM_PYTHON

echo "== openpi"
if [ ! -d "$OPENPI_DIR" ]; then
  git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$OPENPI_DIR"
else
  git -C "$OPENPI_DIR" submodule update --init --recursive
fi
cd "$OPENPI_DIR"
# LFS objects are not needed to serve a policy; skipping them is what openpi's README does.
# `uv sync` already installs openpi itself into .venv. Do not add `uv pip install -e .`:
# outside the venv it targets the system Python and tries to build labmaze with bazel.
GIT_LFS_SKIP_SMUDGE=1 uv sync

echo "== LIBERO client env (Python 3.8)"
if [ ! -d "$CLIENT_VENV" ]; then
  uv venv --python 3.8 "$CLIENT_VENV"
fi
PY="$CLIENT_VENV/bin/python"
uv pip sync --python "$PY" examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match
uv pip install --python "$PY" -e packages/openpi-client
uv pip install --python "$PY" -e third_party/libero
"$PY" -c "import torch, robosuite, openpi_client; print('client env ok, torch', torch.__version__)"

echo "== LIBERO config (it calls input() on first import if this file is missing)"
LIBERO_ROOT="$OPENPI_DIR/third_party/libero/libero/libero"
mkdir -p "$HOME/.libero"
cat > "$HOME/.libero/config.yaml" <<EOF
benchmark_root: $LIBERO_ROOT
bddl_files: $LIBERO_ROOT/bddl_files
init_states: $LIBERO_ROOT/init_files
datasets: $LIBERO_ROOT/../datasets
assets: $LIBERO_ROOT/assets
EOF

echo "== done. openpi: $OPENPI_DIR, client venv: $CLIENT_VENV, repo: $REPO_DIR"
