# Source this before running client-side scripts:  source colab/client_env.sh
WORK=${WORK:-/content}
OPENPI_DIR=${OPENPI_DIR:-$WORK/openpi}
. "${CLIENT_VENV:-$WORK/libero-venv}/bin/activate"
export PYTHONPATH="${PYTHONPATH:-}:$OPENPI_DIR/third_party/libero"
# Headless rendering. If EGL fails on your runtime, use: MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
