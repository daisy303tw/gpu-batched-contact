#!/usr/bin/env bash
# Guarded collision-approximation search on a PhysX scene (paper Table 6, Section 5.4): lists the collision shapes,
# times each cheaper PhysX approximation, shrinks each group to a minimal subset and evaluates the surviving changes
# with a trained policy (physx/px_auto_search.py, which starts physx/px_approx.py for each run).
#
# NOT RUNNABLE FROM THIS REPOSITORY ALONE: it drives the Play2Perfect scene through two scene scripts that are not
# released here (bench_p2p.py: step time; eval_p2p.py: success per task), and needs a trained policy checkpoint.
#
#   P2P_SCRIPTS=/path/to/scene/scripts P2P_ROOT=/path/to/scene P2P_PYTHON=/path/to/isaacsim51/bin/python \
#   PX_BAKE_HOOK=module:function CHECKPOINT=/path/to/policy.pth bash scripts/run_physx_search.sh
#
# Environment of our runs: Isaac Sim 5.1.0.0, Isaac Lab 2.3.2.post1, torch 2.7.0+cu128 (PhysX 5.6), Python 3.11.
# Output: $OUT_DIR/physx_search/ (search.log, search.json, one log per run).
set -u
source "$(dirname "$0")/env.sh"
: "${P2P_SCRIPTS:?set P2P_SCRIPTS}" "${CHECKPOINT:?set CHECKPOINT}" "${PX_BAKE_HOOK:?set PX_BAKE_HOOK}"
export PX_BAKE_HOOK
python3 "$REPO_ROOT/physx/px_auto_search.py" --out "$OUT_DIR/physx_search" --checkpoint "$CHECKPOINT" \
  --isaac "$P2P_SCRIPTS" --python "${P2P_PYTHON:-python}" --cwd "${P2P_ROOT:-.}" "$@"
