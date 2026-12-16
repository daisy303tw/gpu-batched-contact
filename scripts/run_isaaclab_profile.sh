#!/usr/bin/env bash
# Step time and per-kernel GPU time of an Isaac Lab Newton task under random actions (isaaclab/il3_profile.py), then
# a per-step kernel summary of the profiled steps (isaaclab/il3_profile_analyze.py).
# Paper: Table 2 and Figure 3 (Lift-Cloth on Newton 1.6.1, 64 to 2,048 envs, the task's 2 substeps, MODE none) and
# the ms/step column of Table 4 (2,048 envs, 8 substeps, MODE none / auto / all).
#
#   bash scripts/run_isaaclab_profile.sh                                  Table 2 / Figure 3
#   ENVS="2048" SUBSTEPS=8 MODES="none auto all" bash scripts/run_isaaclab_profile.sh   Table 4, ms/step
#
# Settings: STACK (default il3), TASK, ENVS, SUBSTEPS (empty: the task's default), MODES, PADS (default ship),
# WARMUP=30, STEPS=50, PROF_STEPS (default 5); GPU, OUT_DIR as in env.sh. Output: $OUT_DIR/profile/<name>.{json,log,trace.json.gz}.
set -u
source "$(dirname "$0")/env.sh"
source "$(dirname "$0")/isaaclab_common.sh"
TASK=${TASK:-Isaac-Lift-Cloth-Franka}; ENVS=${ENVS:-64 256 1024 2048}; SUBSTEPS=${SUBSTEPS:-}
MODES=${MODES:-none}; PADS=${PADS:-ship}; WARMUP=${WARMUP:-30}; STEPS=${STEPS:-50}; PROF_STEPS=${PROF_STEPS:-5}
O=$OUT_DIR/profile; mkdir -p "$O"; cd "$O" || exit 1
names=()
for mode in $MODES; do
  for n in $ENVS; do
    name=prof_${mode}_n${n}_sub${SUBSTEPS:-def}
    warn_busy "$name"
    log "START $name | $(smi)"
    env $(padenv $PADS) $(modeenv $mode) timeout 1800 "$PY" "${WRAP[@]}" il3_profile.py --task "$TASK" --num_envs "$n" \
      --warmup "$WARMUP" --steps "$STEPS" --prof_steps "$PROF_STEPS" --out "$O/$name" \
      ${SUBSTEPS:+env.sim.physics.num_substeps=$SUBSTEPS} > "$O/$name.log" 2>&1
    log "END $name rc=$? | $("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('step_ms_median %.1f p90 %.1f' % (d['step_ms_median'], d['step_ms_p90']))" "$O/$name.json" 2>&1 | tail -1) | $(info "$O/$name.log") | $(err "$O/$name.log")"
    names+=("$O/$name")
  done
done
"$PY" "$IL/il3_profile_analyze.py" "${names[@]}" | tee "$O/analyze.txt"
