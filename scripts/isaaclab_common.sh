# Isaac Lab helpers shared by run_isaaclab_*.sh and run_multiseed_2substep.sh (sourced after env.sh).
#
# STACK selects the software:
#   il3   Isaac Lab 3.0.0 + Newton 1.6.1 ($PY_IL3); wrappers il3_pp_cull.py -> il3_shape_contact.py -> script
#   main  Isaac Lab main 3e7e613 + Newton 1.9.0.dev0 3f428bf ($PY_MAIN); wrapper il3_shape_contact_nv.py -> script
# PADS: ship = finger-pad contact stiffness / damping as the task ships them (10,000 / 200);
#       m    = mass-scaled (150 / 3, paper Section 7)
# MODE (contact changes): none = the task as shipped; gk = list-order O(k) gather; auto = shape rule + list-order
#       gather; all = auto + culling; cap = auto + thread capping (max_blocks = CAP_BLOCKS on Newton's own face/edge
#       kernels; needs "run_isaaclab_train.sh setup"). On STACK=main only none and auto are used (no culling kernels
#       were generated for Newton 1.9; the list-order gather there follows the 1.6.1 kernel signature, see README).
IL=$REPO_ROOT/isaaclab
STACK=${STACK:-il3}
CAP_BLOCKS=${CAP_BLOCKS:-188}           # one block per SM of the RTX PRO 6000 Blackwell; use your GPU's SM count
CAP_DIR=${CAP_DIR:-$REPO_ROOT/build/il3_cap}
case $STACK in
  il3) PY=$PY_IL3; WRAP=("$IL/il3_pp_cull.py" il3_shape_contact.py) ;;
  main) PY=$PY_MAIN; WRAP=("$IL/il3_shape_contact_nv.py") ;;
  *) echo "STACK must be il3 or main" >&2; exit 1 ;;
esac
# the isaaclab CLI starts helpers with the environment's tools, as after "source <env>/bin/activate"
# Isaac Sim caches downloaded assets under $TMPDIR; a shared /tmp may already hold another user's copy that we
# cannot write to, so default to a private directory.
TMPDIR=${TMPDIR:-$OUT_DIR/tmp}; mkdir -p "$TMPDIR"
export VIRTUAL_ENV=$(dirname "$(dirname "$PY")") PATH=$(dirname "$PY"):$PATH TMPDIR

padenv() {
  case $1 in
    ship) echo "" ;;
    m) echo "IL3_KE_VALUE=150.0 IL3_KD_VALUE=3.0 IL3_KD_SHAPES=finger_pad" ;;
    *) echo "unknown PADS $1" >&2; exit 1 ;;
  esac
}
modeenv() {
  case $1 in
    none) echo "IL3_PP_CULL=0" ;;
    gk) echo "IL3_PP_CULL=0 IL3_GATHER_LINEAR=1" ;;
    auto) echo "IL3_PP_CULL=0 IL3_GATHER_LINEAR=1 IL3_FULLSURF_AUTO=1" ;;
    all) echo "IL3_PP_CULL=1 IL3_GATHER_LINEAR=1 IL3_FULLSURF_AUTO=1" ;;
    cap) echo "IL3_PP_CULL=1 IL3_PP_DIR=$CAP_DIR PP_CULL_GEN=$CAP_DIR/pp_cull_gen_il3.py PP_FACE_MODE=copy PP_EDGE_MODE=copy PP_MAX_BLOCKS=$CAP_BLOCKS IL3_GATHER_LINEAR=1 IL3_FULLSURF_AUTO=1" ;;
    *) echo "unknown MODE $1" >&2; exit 1 ;;
  esac
}
err() { grep -v libXt "$1" | grep -m1 -o '[A-Za-z]*Error: .*' | cut -c1-150; }
med() { grep 'Iteration time' "$1" | awk '{print $3}' | sed 's/s//' | sort -n | awk '{a[NR]=$1} END{if (NR) print a[int((NR+1)/2)]}'; }
info() { echo "$(grep -m1 '^IL3_KD ' "$1" | cut -c1-100) | $(grep -m1 'PP_CULL pipeline' "$1" | cut -c1-120) | $(grep -m1 'IL3_FULLSURF_AUTO:' "$1" | cut -c1-120)"; }
smi() { nvidia-smi -i "$GPU" --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null; }
# checkpoint of run $1 at iteration $2 (or the last one if $2 is empty), under the current directory's logs/
ck() { ls -v logs/rsl_rl/*/*_"$1"/model_${2:-*}.pt 2>/dev/null | tail -1; }
