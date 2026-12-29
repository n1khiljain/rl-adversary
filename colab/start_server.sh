#!/usr/bin/env bash
# Start the π0.5 LIBERO policy server in the background and wait until it accepts connections.
# The first run downloads the pi05_libero checkpoint from gs://openpi-assets (several GB).
set -euo pipefail
WORK=${WORK:-/content}
OPENPI_DIR=${OPENPI_DIR:-$WORK/openpi}
LOG=${LOG:-$WORK/server.log}
PORT=${PORT:-8000}
export PATH="$HOME/.local/bin:$PATH"
unset UV_SYSTEM_PYTHON  # Colab sets it; uv run must use openpi's .venv

if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then
  echo "server already listening on :$PORT"; exit 0
fi

cd "$OPENPI_DIR"
if [ -z "${SERVER_ARGS:-}" ]; then
  # Fetch the default checkpoint (12.4 GB) anonymously first; openpi's own download fails on Colab.
  uv run python "$(dirname "$(readlink -f "$0")")/download_checkpoint.py" gs://openpi-assets/checkpoints/pi05_libero
fi
# Default args serve pi05_libero from gs://openpi-assets/checkpoints/pi05_libero.
# For a fine-tuned checkpoint later:  SERVER_ARGS="policy:checkpoint --policy.config pi05_libero --policy.dir <dir>"
# shellcheck disable=SC2086
XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9} \
  nohup uv run scripts/serve_policy.py --env LIBERO --port "$PORT" ${SERVER_ARGS:-} >"$LOG" 2>&1 &
echo "server pid $! (log: $LOG)"

for i in $(seq 1 180); do  # up to 30 minutes, for the checkpoint download
  if (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null; then echo "server ready after ~$((i*10))s"; exit 0; fi
  if ! kill -0 $! 2>/dev/null; then echo "server died:"; tail -50 "$LOG"; exit 1; fi
  sleep 10
done
echo "timed out; last log lines:"; tail -50 "$LOG"; exit 1
