#!/usr/bin/env bash
# Build $ENVS_DIR/isaaclab3: Isaac Lab 3.0.0 + Isaac Sim 6.2 (pip) + Newton 1.6.1, torch cu130, rsl-rl
# (paper Sections 3.3, 5.4: Lift-Cloth and Lift-Soft on Newton 1.6.1; also the multi-seed 2-substep runs).
# Needs uv (https://docs.astral.sh/uv/) and Python 3.12. Isaac Sim asks you to accept its EULA on first start;
# export OMNI_KIT_ACCEPT_EULA=yes yourself if you accept it. If Isaac Sim fails to load libXt / libGLU, install the
# system packages (Ubuntu: libxt6 libglu1-mesa).
#   bash scripts/install_isaaclab3.sh
set -eu -o pipefail
source "$(dirname "$0")/env.sh"
E=$ENVS_DIR/isaaclab3
L=$OUT_DIR/install_isaaclab3; mkdir -p "$L"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600}
OV="https://raw.githubusercontent.com/isaac-sim/IsaacLab/v3.0.0/tools/wheel_builder/uv-overrides.txt"
[ -e "$E" ] && { log "$E already exists, stop"; exit 1; }
log "uv $(uv --version)"
uv venv --python 3.12 "$E"
source "$E/bin/activate"
uv pip install "isaaclab[isaacsim]==3.0.0" --overrides "$OV" \
  --extra-index-url https://pypi.nvidia.com --torch-backend cu130 --index-strategy unsafe-best-match 2>&1 | tee "$L/pip.log"
uv pip install "isaaclab[tetrahedralization]==3.0.0" "moviepy<2" imageio-ffmpeg --overrides "$OV" \
  --extra-index-url https://pypi.nvidia.com --torch-backend cu130 --index-strategy unsafe-best-match 2>&1 | tee "$L/pip_extra.log"
python -c "import isaaclab, torch, warp, newton; from importlib.metadata import version as v; print('isaaclab', v('isaaclab'), 'isaacsim', v('isaacsim'), 'newton', newton.__version__, 'warp', warp.__version__, 'torch', torch.__version__, 'rsl-rl-lib', v('rsl-rl-lib'), 'cuda', torch.cuda.is_available())"
uv pip list 2>/dev/null | grep -i -E "^isaac|^newton|^warp|^torch |^rsl|^mujoco" | tee "$L/versions.txt"
log "done; versions in $L/versions.txt"
