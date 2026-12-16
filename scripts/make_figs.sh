#!/usr/bin/env bash
# Draw Figures 2, 3, 4 and 6 of the paper (figs/*.pdf, *.png) with matplotlib (we used 3.10).
# Figure 3 uses numbers written into figs/make_figs.py (from run_isaaclab_profile.sh); Figure 4 reads
# $OUT_DIR/scaling.log and Figure 6 $OUT_DIR/table.log (run_newton_bench.sh scaling / table); Figure 2 needs the
# Play2Perfect benchmark output ($OUT_DIR/physx_excl/A_mix_r{1,2}.json), which this release cannot produce.
# A figure whose input is missing is skipped. Figures 1 and 5 are a screenshot and a TikZ drawing in the paper source.
#   bash scripts/make_figs.sh        (PYTHON: an interpreter with matplotlib; default python3)
set -u
source "$(dirname "$0")/env.sh"
PP_RUNS=${PP_RUNS:-$OUT_DIR} "${PYTHON:-python3}" "$REPO_ROOT/figs/make_figs.py"
