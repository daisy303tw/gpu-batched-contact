"""Kernel-level exactness check for the sorted gather (PP final project, 2026-11-11). Import after the sorted gather
module is loaded (bench_cloth.py does this with PP_GATHER_CHECK=1 and --no_graph).

Whole-run comparisons cannot show exactness here: two runs of the unmodified simulator already differ (11/11: cloth
positions differ by up to 6 cm after 60 frames, in Newton 1.6.1 and in 1.8.0rc2's RUN_TO_RUN mode, also with
CollisionPipeline(deterministic=True)), because soft contacts are appended with atomic counters, so their record
indices, and the gather's increasing-node order, change from run to run. Instead, every launch of Newton's gather is
intercepted: its outputs are cloned, the original kernel runs on the real outputs, the sorted kernel runs on the
clones with identical inputs, and the two results are compared bit by bit.
"""

import atexit
import json

import numpy as np
import warp as wp

from newton._src.solvers.vbd import particle_vbd_kernels as _pk

ORIG = _pk.gather_particle_body_contact_force_and_hessian
SORTED = None
STATS = {"launches": 0, "mismatched_launches": 0, "elements": 0, "mismatched_elements": 0, "max_abs_diff": 0.0,
         "max_rel_diff": 0.0}
_orig_launch = wp.launch


def launch(kernel=None, *a, **kw):
    if kernel is not ORIG or SORTED is None:
        return _orig_launch(kernel, *a, **kw)
    outs = list(kw.get("outputs", []))
    clones = [wp.clone(o) for o in outs]
    ret = _orig_launch(kernel, *a, **kw)
    kw2 = dict(kw)
    kw2["outputs"] = clones
    _orig_launch(SORTED, *a, **kw2)
    wp.synchronize()
    bad = 0
    for o, c in zip(outs, clones):
        x, y = o.numpy(), c.numpy()
        STATS["elements"] += x.size
        diff = x.view(np.uint32) != y.view(np.uint32)
        bad += int(diff.sum())
        if diff.any():
            STATS["max_abs_diff"] = max(STATS["max_abs_diff"], float(np.abs(x - y).max()))
            rel = np.abs(x - y)[diff] / np.maximum(np.abs(x)[diff], 1e-6)
            STATS["max_rel_diff"] = max(STATS["max_rel_diff"], float(rel.max()))
    STATS["launches"] += 1
    STATS["mismatched_elements"] += bad
    STATS["mismatched_launches"] += int(bad > 0)
    return ret


def install(sorted_kernel):
    global SORTED
    import os
    # 11/11 controls: PP_GATHER_CHECK=self re-runs Newton's own kernel (checks the harness)
    SORTED = ORIG if os.environ.get("PP_GATHER_CHECK") == "self" else sorted_kernel
    wp.launch = launch
    atexit.register(lambda: print("PP_GATHER_CHECK " + json.dumps(STATS), flush=True))
    print("PP_GATHER_CHECK installed: every original gather launch is re-run with the sorted kernel", flush=True)
