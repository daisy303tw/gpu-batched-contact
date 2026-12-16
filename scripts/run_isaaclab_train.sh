#!/usr/bin/env bash
# Train an Isaac Lab Newton task with or without our contact changes, then evaluate checkpoints in the original
# contact setting and report time to 50 / 90 / 95% training success (isaaclab/ttt.py).
# Paper: Table 4 (Lift-Cloth), Table 5 (Lift-Soft), Section 7 and the multi-seed 2-substep runs.
#
#   bash scripts/run_isaaclab_train.sh setup   generate the culling / thread-cap kernels for the isaaclab3 env (once;
#                                              needed for MODE=all and MODE=cap)
#   bash scripts/run_isaaclab_train.sh run     train and evaluate with the settings below
#
# Settings (environment variables; also GPU, OUT_DIR, PY_IL3, PY_MAIN from scripts/env.sh):
#   STACK=il3|main   MODE=none|gk|auto|all|cap   PADS=ship|m      (see scripts/isaaclab_common.sh)
#   TASK=Isaac-Lift-Cloth-Franka   NUM_ENVS=2048   ITERS=1500   SEEDS="44"   SUBSTEPS=8 (empty: the task's default)
#   EVAL_ITERS="..."   checkpoints evaluated in the original setting (task pads, MODE none, EVAL_SUBSTEPS, 2,048 envs,
#                      450 policy steps); empty: only the last checkpoint
#   EVAL_SUBSTEPS=8    substeps of that evaluation (Lift-Cloth: 8; Lift-Soft: empty, the task's default 2)
#   EVAL_OWN=0|1       also evaluate the last checkpoint in its own training setting
#   PARALLEL=0|1       run the seeds at the same time on the one GPU (we did this for the multi-seed runs)
#   NAME=<prefix>      run-name prefix (default <task short>_<mode>_<pads>_sub<substeps>)
# Output: $OUT_DIR/<name>_s<seed>.{log,json}, Isaac Lab logs under $OUT_DIR/logs/rsl_rl/, evaluations W_<name>_s<seed>_<it>.json,
# summary lines in $OUT_DIR/<name>.summary.log.
set -u
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/isaaclab_common.sh"

TASK=${TASK:-Isaac-Lift-Cloth-Franka}
MODE=${MODE:-none}; PADS=${PADS:-ship}
NUM_ENVS=${NUM_ENVS:-2048}; ITERS=${ITERS:-1500}; SEEDS=${SEEDS:-44}
SUBSTEPS=${SUBSTEPS-8}; EVAL_SUBSTEPS=${EVAL_SUBSTEPS-8}
EVAL_ITERS=${EVAL_ITERS:-}; EVAL_OWN=${EVAL_OWN:-0}; PARALLEL=${PARALLEL:-0}
short=$(echo "$TASK" | sed -E 's/^Isaac-Lift-([A-Za-z]+)-Franka$/\1/' | tr 'A-Z' 'a-z')
NAME=${NAME:-${short}_${MODE}_${PADS}_sub${SUBSTEPS:-def}}
sub_arg() { [ -n "$1" ] && echo "env.sim.physics.num_substeps=$1"; }

setup() {
  local py=$PY_IL3
  cd "$REPO_ROOT/newton" || exit 1
  "$py" gen_cull.py pp_cull_gen_il3.py                          # MODE=all: culled face/edge kernels for Warp 1.17
  mkdir -p "$CAP_DIR"
  cp launch/pp_cull.py launch/pp_shift.py pp_cull_gen_il3.py "$CAP_DIR/"   # MODE=cap: Newton's kernels, own modules
  CUDA_VISIBLE_DEVICES= "$py" launch/gen_sep.py "$CAP_DIR"
  log "setup done: newton/pp_cull_gen_il3.py, $CAP_DIR"
}

evl() {  # name checkpoint pads mode substeps
  local name=$1 c=$2 pads=$3 mode=$4 sub=$5
  [ -z "$c" ] && { log "SKIP $name: no checkpoint"; return; }
  [ -f "$OUT_DIR/$name.json" ] && { log "SKIP $name: done"; return; }
  log "START $name | pads $pads mode $mode substeps ${sub:-default} | $c"
  env $(padenv $pads) $(modeenv $mode) timeout 1800 "$PY" "${WRAP[@]}" il3_eval.py --out "$OUT_DIR/$name.json" \
    --steps 450 -- play --rl_library rsl_rl --task "$TASK" --num_envs 2048 --checkpoint "$c" \
    env.curriculum.gravity=null $(sub_arg "$sub") > "$OUT_DIR/$name.log" 2>&1
  log "END $name rc=$? | $(grep -m1 '^IL3_EVAL {' "$OUT_DIR/$name.log" | cut -c1-200) | $(info "$OUT_DIR/$name.log") | $(err "$OUT_DIR/$name.log")"
}

lane() {  # seed
  local s=$1 run=${NAME}_s$1 i
  local L=$OUT_DIR/$run.log
  if [ -n "$(ck "$run" $((ITERS - 1)))" ]; then
    log "SKIP $run: trained"
  else
    warn_busy "$run"
    log "START $run | $(smi) | $STACK $TASK $NUM_ENVS envs $ITERS it seed $s substeps ${SUBSTEPS:-default} pads $PADS mode $MODE"
    env $(padenv $PADS) $(modeenv $MODE) timeout 43200 "$PY" "${WRAP[@]}" il3_listidx.py --probe "$OUT_DIR/$run.json" \
      train --rl_library rsl_rl --task "$TASK" --num_envs "$NUM_ENVS" --max_iterations "$ITERS" --seed "$s" \
      --run_name "$run" $(sub_arg "$SUBSTEPS") > "$L" 2>&1
    log "rc=$? END $run | iterations $(grep -c 'Learning iteration' "$L") | $(grep 'Metrics/.*success' "$L" | tail -n 1 | tr -s ' ') | median it $(med "$L") s | $(grep 'Time elapsed' "$L" | tail -1 | tr -s ' ') | nan lines $(grep -c -i -w nan "$L") | $(info "$L") | $(err "$L")"
  fi
  for i in ${EVAL_ITERS:-last}; do
    [ "$i" = last ] && i=
    local c; c=$(ck "$run" $i)
    evl "W_${run}_$(basename "${c:-none}" .pt | sed 's/model_//')" "$c" ship none "$EVAL_SUBSTEPS"
  done
  [ "$EVAL_OWN" = 1 ] && evl "E_${run}__train" "$(ck "$run")" "$PADS" "$MODE" "$SUBSTEPS"
  local d; d=$(ls -d logs/rsl_rl/*/*_"$run" 2>/dev/null | tail -1)
  [ -n "$d" ] && log "TTT $("$PY" "$IL/ttt.py" "$d" 2>&1 | tail -1)"
  log "LANE DONE $run"
}

case ${1:-} in
setup) setup ;;
run)
  cd "$OUT_DIR" || exit 1
  [ "$MODE" = cap ] && [ ! -f "$CAP_DIR/pp_cull_gen_il3.py" ] && { echo "run '$0 setup' first" >&2; exit 1; }
  [ "$MODE" = all ] && [ ! -f "$REPO_ROOT/newton/pp_cull_gen_il3.py" ] && { echo "run '$0 setup' first" >&2; exit 1; }
  log "start $NAME | GPU $GPU | $PY | seeds $SEEDS" | tee -a "$OUT_DIR/$NAME.summary.log"
  for s in $SEEDS; do
    if [ "$PARALLEL" = 1 ]; then lane "$s" >> "$OUT_DIR/$NAME.summary.log" 2>&1 & sleep 20
    else lane "$s" 2>&1 | tee -a "$OUT_DIR/$NAME.summary.log"; fi
  done
  wait
  log "ALL DONE $NAME" | tee -a "$OUT_DIR/$NAME.summary.log"
  ;;
*) sed -n '2,25p' "$SELF" ;;
esac
