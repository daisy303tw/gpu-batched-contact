#!/usr/bin/env bash
# Build the two environments of the standalone Newton benchmark (paper Sections 3.4 and 5.1-5.3):
#   $ENVS_DIR/pp_newton_161     newton 1.6.1    + warp-lang 1.19.0
#   $ENVS_DIR/pp_newton_180rc2  newton 1.8.0rc2 + warp-lang 1.19.0
# Needs Python 3.12 (we used 3.12.15) and an NVIDIA driver; no Isaac Sim / Isaac Lab.
#   bash scripts/install_newton_bench.sh
set -eu
source "$(dirname "$0")/env.sh"
PYTHON=${PYTHON:-python3.12}
mk() {  # name packages...
  local e=$ENVS_DIR/$1; shift
  if [ -e "$e" ]; then log "$e exists, skipped"; return; fi
  "$PYTHON" -m venv "$e"
  "$e/bin/pip" install --upgrade pip
  "$e/bin/pip" install "$@"
  "$e/bin/python" -c "import newton, warp; print('newton', newton.__version__, 'warp', warp.__version__)"
}
mk pp_newton_161 newton==1.6.1 warp-lang==1.19.0
mk pp_newton_180rc2 newton==1.8.0rc2 warp-lang==1.19.0
log "done; next: bash scripts/run_newton_bench.sh setup"
