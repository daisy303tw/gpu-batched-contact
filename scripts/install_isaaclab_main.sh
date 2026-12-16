#!/usr/bin/env bash
# Build $ENVS_DIR/isaaclab_main: a source checkout of Isaac Lab main at commit 3e7e613 (2026-11-17), whose uv.lock pins
# Newton commit 3f428bf1a7183d3d9a10cc17241e8a9eac3841eb (reports 1.9.0.dev0) and Warp 1.17.0. "uv sync" with the
# rsl-rl, tetrahedralization and video extras; Newton only, no Isaac Sim (the default of that version's install page).
# Used by: the Newton 1.9 standalone runs (scripts/run_newton19.sh), the Section 7 runs and the multi-seed 2-substep
# runs with the shape rule (scripts/run_multiseed_2substep.sh).
#   bash scripts/install_isaaclab_main.sh          (SRC_DIR: where the checkout goes, default <repo>/third_party)
set -eu -o pipefail
source "$(dirname "$0")/env.sh"
SHA=3e7e6137089d1db8823f3011941ab1ee73cc9954
S=${SRC_DIR:-$REPO_ROOT/third_party}/IsaacLab_main
L=$OUT_DIR/install_isaaclab_main; mkdir -p "$L"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-600} UV_PROJECT_ENVIRONMENT=$ENVS_DIR/isaaclab_main
[ -e "$S" ] && { log "$S exists, stop"; exit 1; }
mkdir -p "$S" && cd "$S"
git init -q && git remote add origin https://github.com/isaac-sim/IsaacLab.git
git fetch -q --depth 1 origin $SHA && git checkout -q FETCH_HEAD
log "checkout $(git rev-parse HEAD) | newton pin: $(grep -m1 'newton\[sim\]' pyproject.toml | tr -s ' ')"
uv sync --extra rsl-rl --extra tetrahedralization --extra video 2>&1 | tee "$L/sync.log"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
python - <<'PY' | tee "$L/versions.txt"
import importlib.metadata as m
for p in ("isaaclab", "isaaclab-tasks", "isaaclab-contrib", "newton", "mujoco-warp", "warp-lang", "torch", "rsl-rl-lib"):
    try: print(p, m.version(p))
    except Exception: print(p, "?")
import torch; print("cuda", torch.cuda.is_available())
PY
log "done; versions in $L/versions.txt"
