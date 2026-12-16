# Common settings, sourced by the other scripts. Every value can be overridden from the environment:
#   GPU       index of the GPU to use (sets CUDA_VISIBLE_DEVICES; default 0)
#   ENVS_DIR  where the install scripts create the Python environments (default <repo>/envs)
#   OUT_DIR   where the run scripts write logs and results (default <repo>/out)
#   PY161, PY180, PY_IL3, PY_MAIN   interpreters of the four environments (defaults under ENVS_DIR)
REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SELF=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")   # the calling script (for its usage text)
ENVS_DIR=${ENVS_DIR:-$REPO_ROOT/envs}
OUT_DIR=${OUT_DIR:-$REPO_ROOT/out}
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU PYTHONUNBUFFERED=1
PY161=${PY161:-$ENVS_DIR/pp_newton_161/bin/python}      # Newton 1.6.1 + Warp 1.19.0 (standalone benchmark)
PY180=${PY180:-$ENVS_DIR/pp_newton_180rc2/bin/python}   # Newton 1.8.0rc2 + Warp 1.19.0 (standalone benchmark)
PY_IL3=${PY_IL3:-$ENVS_DIR/isaaclab3/bin/python}        # Isaac Lab 3.0.0 + Isaac Sim 6.2 + Newton 1.6.1
PY_MAIN=${PY_MAIN:-$ENVS_DIR/isaaclab_main/bin/python}  # Isaac Lab main 3e7e613 + Newton 1.9.0.dev0 (3f428bf)
mkdir -p "$OUT_DIR"
log() { echo "[$(date "+%F %T %Z")] $*"; }
# The timing runs assume that nothing else computes on the GPU (paper, Section 3.1). This only warns.
warn_busy() {
  local n
  n=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sort -u | wc -l)
  [ "$n" -gt "${ALLOW_PROCS:-0}" ] && echo "WARNING: $n compute process(es) on GPU $GPU before $1" >&2
  return 0
}
