#!/usr/bin/env bash
# Section 5.2 ("Tiling with the other changes", last sentence) and Section 5.1 (shape rule on Newton 1.9): the shape
# rule and world tiling on the Newton 1.9 development version (commit 3f428bf1a7183d3d9a10cc17241e8a9eac3841eb,
# Warp 1.17.0), next to Newton 1.8.0rc2. Standalone benchmark, same protocol as run_newton_bench.sh.
#
#   bash scripts/run_newton19.sh
#
# PY190 is an interpreter with that Newton commit; default: the Isaac Lab main environment of
# scripts/install_isaaclab_main.sh. Tags m_<version>_<configuration>_w<environments>_r<repetition>: base, rule
# (shape rule), det (deterministic mode), _t8 (8 tiles, 8,192 environments only). The sorted gather is not run on 1.9:
# gen_gather.py targets the gather kernel of 1.6.1 and 1.8.0rc2, and the 1.9 kernel takes one more argument.
# Log: $OUT_DIR/newton19.log.
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO_ROOT/newton" || exit 1
PY190=${PY190:-$PY_MAIN}
RULE=IL3_FULLSURF_AUTO=1

r() {  # python tag [VAR=value ...] -- bench_cloth.py arguments
  local py=$1 tag=$2
  shift 2
  local ev=()
  while [ "$1" != "--" ]; do ev+=("$1"); shift; done
  shift
  warn_busy "$tag"
  env "${ev[@]}" "$py" bench_cloth.py --tag "$tag" "$@" 2>&1 | grep -E "^BENCH|^BREAKDOWN|Error"
}

for rep in 1 2; do
  for w in 2048 8192; do
    a="--worlds $w --frames 100 --profile_frames 3"
    r "$PY180" m_180_base_w${w}_r$rep -- $a
    r "$PY180" m_180_rule_w${w}_r$rep $RULE -- $a
    r "$PY190" m_190_base_w${w}_r$rep -- $a
    r "$PY190" m_190_rule_w${w}_r$rep $RULE -- $a
    r "$PY190" m_190_det_w${w}_r$rep -- $a --deterministic RUN_TO_RUN
    if [ $w = 8192 ]; then
      r "$PY180" m_180_rule_t8_w${w}_r$rep $RULE -- $a --tiles 8
      r "$PY190" m_190_base_t8_w${w}_r$rep -- $a --tiles 8
      r "$PY190" m_190_rule_t8_w${w}_r$rep $RULE -- $a --tiles 8
    fi
  done
done | tee "$OUT_DIR/newton19.log"
