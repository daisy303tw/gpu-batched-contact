#!/usr/bin/env bash
# Multi-seed Lift-Cloth training at the task's own 2 substeps with mass-scaled finger pads (paper Section 7, and the
# 2-substep experiment added after review: "do the speedups hold at the task's 2 substeps?"). Every run: 2,048 envs,
# PADS=m (finger-pad contact stiffness / damping 150 / 3), 2 substeps; the policies are evaluated in the task's
# original setting (task pads, no contact change, 8 substeps, 2,048 envs, 450 steps) at the listed checkpoints.
#
#   bash scripts/run_multiseed_2substep.sh newton161 [MODES] [SEEDS]
#       Isaac Lab 3.0.0 + Newton 1.6.1 (scripts/install_isaaclab3.sh). 801 iterations; evaluations at
#       300, 350, 400, 450, 500, 750, 800, plus the last checkpoint in its own training setting.
#       Defaults: MODES="none auto cap", SEEDS="42 43 44 45". cap needs "bash scripts/run_isaaclab_train.sh setup".
#   bash scripts/run_multiseed_2substep.sh newton19 [MODES] [SEEDS]
#       Isaac Lab main 3e7e613 + Newton 1.9.0.dev0 3f428bf (scripts/install_isaaclab_main.sh). 801 iterations;
#       evaluations every 50 iterations from 200 to 800. Defaults: MODES="none auto", SEEDS="42 43 44".
#       (Section 7's runs with the task's contact used seeds 42-45, 48, 49 and 601 iterations: ITERS=601.)
#   bash scripts/run_multiseed_2substep.sh smoke     5 iterations of each stack and mode (installation check)
#
# PARALLEL=1 (default here) runs the seeds of one mode at the same time on the one GPU, as we did; set PARALLEL=0 to
# run them one after another (per-iteration times are then not comparable with ours). GPU, OUT_DIR as in env.sh.
# Results: $OUT_DIR/multiseed_<stack>/; per run <name>.summary.log with the median iteration time, the evaluations
# (IL3_EVAL lines) and the time to 95% training success (TTT line).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
export PADS=m SUBSTEPS=2 EVAL_SUBSTEPS=8 NUM_ENVS=2048 TASK=Isaac-Lift-Cloth-Franka PARALLEL=${PARALLEL:-1}
ROOT_OUT=$OUT_DIR

case ${1:-} in
newton161)
  for mode in ${2:-none auto cap}; do
    STACK=il3 MODE=$mode SEEDS="${3:-42 43 44 45}" ITERS=${ITERS:-801} EVAL_OWN=1 \
      EVAL_ITERS="300 350 400 450 500 750 800" OUT_DIR=$ROOT_OUT/multiseed_newton161 NAME=m_sub2_$mode \
      bash "$HERE/run_isaaclab_train.sh" run
  done
  ;;
newton19)
  for mode in ${2:-none auto}; do
    STACK=main MODE=$mode SEEDS="${3:-42 43 44}" ITERS=${ITERS:-801} EVAL_OWN=0 \
      EVAL_ITERS="$(seq -s ' ' 200 50 800)" OUT_DIR=$ROOT_OUT/multiseed_newton19 NAME=m_sub2_$mode \
      bash "$HERE/run_isaaclab_train.sh" run
  done
  ;;
smoke)
  for st in il3 main; do
    for mode in none auto; do
      STACK=$st MODE=$mode SEEDS=42 ITERS=5 EVAL_ITERS=4 PARALLEL=0 OUT_DIR=$ROOT_OUT/multiseed_smoke \
        NAME=smoke_${st}_$mode bash "$HERE/run_isaaclab_train.sh" run
    done
  done
  ;;
*) sed -n '2,24p' "$SELF" ;;
esac
