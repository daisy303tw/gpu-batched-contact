#!/usr/bin/env bash
# Launch-shape experiments of Section 5.1 ("Thread capping and culling"): how much of the culled pass's gain comes
# from the launch itself (thread capping with wp.launch(max_blocks=N) on Newton's own kernels). Standalone benchmark,
# Newton 1.6.1.
#
#   bash scripts/run_launch_shape.sh setup    copy the benchmark into newton/launch and generate one Warp module per
#                                             kernel variant (once; needs "bash scripts/run_newton_bench.sh setup")
#   bash scripts/run_launch_shape.sh check    compare every variant's contacts with Newton's on the same state (64 envs)
#   bash scripts/run_launch_shape.sh run      time the variants at 2,048 and 8,192 environments, twice, interleaved
#
# Variants (face and edge pass use the same one); tags x_<variant>_w<environments>_r<repetition>:
#   copy             Newton's kernels, one thread per pair, compiled in their own modules
#   copy_mbN         the same kernels launched with at most N blocks of 256 threads (wp.launch(max_blocks=N)), so
#                    every thread strides over several pairs; N = 188 (the SM count of our GPU) gives 48,128 threads
#   flag, flag_mbN   one thread per pair that returns first if its shape block was culled; with at most N blocks
#   cullsep_thN      the culled kernels (strided loop over the compacted candidates) with N threads
#   cullord          the culled kernels with one thread per pair slot (the ordered launch the paper keeps)
# newton/launch/pp_cull.py is newton/pp_cull.py plus the variant switches (PP_EDGE_MODE, PP_FACE_MODE, PP_MAX_BLOCKS,
# PP_BLOCK_DIM); it must be the one next to the bench_cloth.py that is run, hence the copy in setup.
# The block counts (188, 376, 752) are multiples of the SM count of the RTX PRO 6000 Blackwell (188 SMs); on another
# GPU use multiples of its SM count (SMS=<count>). Log: $OUT_DIR/launch.log.
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT/newton/launch" || exit 1
GEN="PP_CULL=1 PP_CULL_GEN=$PWD/../pp_cull_gen_161.py"
SMS=${SMS:-188}

envs_of() {  # variant -> environment variables
  local n=$1 ev="$GEN" mode=copy
  case $n in
    cullord) echo "$ev PP_EDGE_MODE=cullsep PP_FACE_MODE=cullsep PP_CULL_THREADS=1000000000"; return ;;
    cullsep*) mode=cullsep ;;
    flag*) mode=flag ;;
  esac
  case $n in *_mb*) ev="$ev PP_MAX_BLOCKS=${n##*_mb}" ;; esac
  case $n in *_th*) ev="$ev PP_CULL_THREADS=${n##*_th}" ;; esac
  echo "$ev PP_EDGE_MODE=$mode PP_FACE_MODE=$mode"
}
B1=$SMS; B2=$((2 * SMS)); B4=$((4 * SMS)); T=$((256 * SMS))
R2048="copy copy_mb$B1 copy_mb$B2 copy_mb$B4 flag flag_mb$B1 flag_mb$B2 flag_mb$B4 cullsep_th$T cullsep_th$((2 * T)) cullsep_th$((4 * T)) cullsep_th$((8 * T)) cullord"
R8192="copy copy_mb$B1 copy_mb$B2 copy_mb$B4 flag flag_mb$B2 flag_mb$B4 cullsep_th$((2 * T)) cullsep_th$((4 * T)) cullsep_th$((8 * T)) cullord"

case ${1:-} in
setup)
  cp ../bench_cloth.py . || exit 1
  CUDA_VISIBLE_DEVICES= "$PY161" gen_sep.py .
  ;;
check)
  for m in $R2048; do
    echo "== $m"
    env $(envs_of $m) "$PY161" bench_cloth.py --tag check_$m --worlds 64 --frames 5 --profile_frames 0 --check_cull 5 2>&1 \
      | grep -E "^CHECK_CULL|Error|Traceback"
  done
  ;;
run)
  for rep in 1 2; do
    for w in 2048 8192; do
      [ $w = 2048 ] && runs=$R2048 || runs=$R8192
      for m in $runs; do
        tag=x_${m}_w${w}_r$rep
        warn_busy $tag
        env $(envs_of $m) "$PY161" bench_cloth.py --profile_frames 3 --frames 100 --tag $tag --worlds $w 2>&1 \
          | grep -E "^BENCH|^BREAKDOWN|Error"
      done
    done
  done | tee "$OUT_DIR/launch.log"
  ;;
*)
  sed -n '2,10p' "$SELF"
  ;;
esac
