#!/usr/bin/env bash
# Standalone Newton benchmark (Lift-Cloth layout without Isaac Lab): the runs behind Table 3, Figures 4 and 6,
# Section 5.2 and Section 5.3 of the paper.
#
#   bash scripts/run_newton_bench.sh setup     generate the kernels for both environments (once, a few minutes)
#   bash scripts/run_newton_bench.sh table     Table 3 / Figure 6: every configuration at 2,048 and 8,192 envs, twice
#   bash scripts/run_newton_bench.sh scaling   Figure 4: 512 to 8,192 envs, Newton 1.8 also split into 2 / 4 / 8 tiles
#   bash scripts/run_newton_bench.sh tiling    Section 5.2: why the cost per environment grows; tiling with the
#                                             other changes (SM clock, power, kernel groups, bytes per tile)
#   bash scripts/run_newton_bench.sh exact     Section 5.3: exactness checks (culling, sorted gather)
#
# Settings (scripts/env.sh): GPU, OUT_DIR, PY161, PY180. Logs: $OUT_DIR/{table,scaling,tiling,exact}.log; every run
# prints one "BENCH {json}" line and, with profiled frames, one "BREAKDOWN {json}" line. Each configuration runs twice,
# interleaved with the others. The first run of each configuration compiles its kernels.
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT/newton" || exit 1
G161=PP_GATHER_GEN=$PWD/pp_gather_gen_161.py
G180=PP_GATHER_GEN=$PWD/pp_gather_gen_180.py
ORD="PP_CULL=1 PP_CULL_THREADS=1000000000"   # ordered launch: one thread per pair slot (the variant the paper keeps)

r() {  # python tag [VAR=value ...] -- bench_cloth.py arguments
  local py=$1 tag=$2
  shift 2
  local ev=()
  while [ "$1" != "--" ]; do ev+=("$1"); shift; done
  shift
  warn_busy "$tag"
  env "${ev[@]}" "$py" bench_cloth.py --tag "$tag" "$@" 2>&1 | grep -E "^BENCH|^BREAKDOWN|^CHECK_CULL|^PP_GATHER|Error"
}

case ${1:-} in
setup)
  "$PY161" gen_cull.py pp_cull_gen_161.py
  "$PY161" gen_gather.py pp_gather_gen_161.py
  "$PY180" gen_gather.py pp_gather_gen_180.py
  ;;
table)
  for rep in 1 2; do
    for w in 2048 8192; do
      a="--worlds $w --frames 100 --profile_frames 3"
      r "$PY161" 161_base_w${w}_r$rep -- $a
      r "$PY161" 161_cull_w${w}_r$rep PP_CULL=1 -- $a
      r "$PY161" 161_cullordered_w${w}_r$rep $ORD -- $a
      r "$PY161" 161_sorted_w${w}_r$rep "$G161" -- $a
      r "$PY161" 161_listorder_w${w}_r$rep IL3_GATHER_LINEAR=1 -- $a
      r "$PY161" 161_rule_w${w}_r$rep IL3_FULLSURF_AUTO=1 -- $a
      r "$PY161" 161_allthree_w${w}_r$rep $ORD "$G161" IL3_FULLSURF_AUTO=1 -- $a
      r "$PY180" 180_base_w${w}_r$rep -- $a
      r "$PY180" 180_det_w${w}_r$rep -- $a --deterministic RUN_TO_RUN
      r "$PY180" 180_detsorted_w${w}_r$rep "$G180" -- $a --deterministic RUN_TO_RUN
      r "$PY180" 180_rule_w${w}_r$rep IL3_FULLSURF_AUTO=1 -- $a
      r "$PY180" 180_detrule_w${w}_r$rep IL3_FULLSURF_AUTO=1 -- $a --deterministic RUN_TO_RUN
      r "$PY180" 180_detrulesorted_w${w}_r$rep IL3_FULLSURF_AUTO=1 "$G180" -- $a --deterministic RUN_TO_RUN
    done
  done | tee "$OUT_DIR/table.log"
  ;;
scaling)
  for rep in 1 2; do
    for w in 512 1024 2048 3072 4096 6144 8192; do
      r "$PY180" A_180rc2_w${w}_r$rep -- --worlds $w --frames 100 --profile_frames 0
      r "$PY161" A_161_w${w}_r$rep -- --worlds $w --frames 100 --profile_frames 0
    done
    for k in 2 4 8; do
      r "$PY180" T_180rc2_k${k}_r$rep -- --worlds 8192 --tiles $k --frames 100 --profile_frames 0
    done
  done | tee "$OUT_DIR/scaling.log"
  ;;
tiling)
  # Section 5.2 (the knee4 runs): cost per environment and kernel groups at 1,024 to 8,192 envs and in 2 / 4 / 8 tiles,
  # SM clock and power sampled every 100 ms ($OUT_DIR/tiling_smi.csv), bytes per tile (--footprint 1); then
  # newton/knee4_analyze.py summarises it ($OUT_DIR/tiling_analysis.txt).
  nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used \
    --format=csv -lms 100 > "$OUT_DIR/tiling_smi.csv" &
  SMI=$!
  k() {  # python tag [VAR=value ...] -- bench args
    local py=$1 tag=$2; shift 2
    local ev=(); while [ "$1" != "--" ]; do ev+=("$1"); shift; done; shift
    warn_busy "$tag"
    env "${ev[@]}" timeout 1800 "$py" bench_cloth.py --profile_frames 3 --frames 100 --footprint 1 --tag "$tag" "$@" 2>&1 \
      | grep -E "^BENCH|^BREAKDOWN|^CONTACTS|^FOOTPRINT|Error|Traceback"
  }
  for rep in 1 2; do
    for w in 1024 2048 4096 8192; do k "$PY180" k4_180_base_w${w}_k1_r$rep -- --worlds $w; done
    for t in 2 4 8; do k "$PY180" k4_180_base_w8192_k${t}_r$rep -- --worlds 8192 --tiles $t; done
    k "$PY161" k4_161_base_w1024_k1_r$rep -- --worlds 1024
    k "$PY161" k4_161_base_w8192_k1_r$rep -- --worlds 8192
    k "$PY161" k4_161_base_w8192_k8_r$rep -- --worlds 8192 --tiles 8
    k "$PY180" k4_180_rule_w1024_k1_r$rep IL3_FULLSURF_AUTO=1 -- --worlds 1024
    k "$PY180" k4_180_rule_w8192_k1_r$rep IL3_FULLSURF_AUTO=1 -- --worlds 8192
    k "$PY180" k4_180_rule_w8192_k8_r$rep IL3_FULLSURF_AUTO=1 -- --worlds 8192 --tiles 8
    k "$PY180" k4_180_detrulesorted_w8192_k1_r$rep IL3_FULLSURF_AUTO=1 "$G180" -- --worlds 8192 --deterministic RUN_TO_RUN
    k "$PY180" k4_180_detrulesorted_w8192_k8_r$rep IL3_FULLSURF_AUTO=1 "$G180" -- --worlds 8192 --tiles 8 --deterministic RUN_TO_RUN
  done | tee "$OUT_DIR/tiling.log"
  kill $SMI
  "$PY180" knee4_analyze.py "$OUT_DIR/tiling.log" | tee "$OUT_DIR/tiling_analysis.txt"
  ;;
exact)
  {
    # culling: original and culled collide() on the same state, sorted contact records compared field by field
    r "$PY161" check_cull_w64 PP_CULL=1 -- --worlds 64 --frames 5 --profile_frames 0 --check_cull 10
    r "$PY161" check_cull_w2048 PP_CULL=1 -- --worlds 2048 --frames 5 --profile_frames 0 --check_cull 3
    r "$PY161" check_cullordered_w2048 $ORD -- --worlds 2048 --frames 5 --profile_frames 0 --check_cull 10
    r "$PY161" check_cullordered_w8192 $ORD -- --worlds 8192 --frames 5 --profile_frames 0 --check_cull 3
    # sorted gather: every launch of Newton's gather is repeated with ours on cloned outputs and compared bit by bit
    r "$PY180" check_sorted_180det "$G180" PP_GATHER_CHECK=1 -- --worlds 256 --frames 15 --profile_frames 0 --no_graph --deterministic RUN_TO_RUN
    r "$PY161" check_sorted_161_fma_on "$G161" PP_GATHER_CHECK=1 -- --worlds 256 --frames 15 --profile_frames 0 --no_graph
    r "$PY161" check_sorted_161_fma_off "$G161" PP_GATHER_CHECK=1 PP_GATHER_NOFUSE=1 -- --worlds 256 --frames 15 --profile_frames 0 --no_graph
  } | tee "$OUT_DIR/exact.log"
  ;;
*)
  sed -n '2,13p' "$SELF"
  ;;
esac
