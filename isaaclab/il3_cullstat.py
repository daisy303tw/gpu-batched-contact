"""Why does culling save 9% of a Lift-Cloth step
under random actions but under 1% of a training iteration once the policy has learned?  This wrapper measures what
the culling step keeps: after every CUDA-graph launch it reads pp_cull's per-block counts (block_val: the block's
length if the environment's cloth box may touch the shape, else 0) and records, per policy step, the share of blocks
and of pairs kept, and the share kept per shape slot of an environment.  Not a timing run (the reads synchronize).

    IL3_PP_CULL=1 ... python il3_cullstat.py OUT.json il3_pp_cull.py il3_shape_contact.py <script> ...
"""
import atexit, json, os, runpy, sys
import numpy as np
import warp as wp

OUT = sys.argv[1]
REC = {"edge": [], "face": []}
SLOT = {}
N = [0]


def _slots(blk):
    w = blk.block_world.numpy()
    slot = np.full(len(w), -1, np.int64)
    order = np.argsort(w, kind="stable")
    ws = w[order]
    first = np.r_[True, ws[1:] != ws[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(ws)), 0))
    slot[order] = np.arange(len(ws)) - start
    slot[w < 0] = -1
    return slot, blk.block_len.numpy().astype(np.int64), blk.block_shape.numpy()


def _sample():
    pc = sys.modules.get("pp_cull")
    if pc is None:
        return
    for pp in list(pc._REG.values()):
        for kind in ("edge", "face"):
            blk = pp[kind]
            if not getattr(blk, "ok", False):
                continue
            if kind not in SLOT:
                SLOT[kind] = _slots(blk)
            slot, ln, _ = SLOT[kind]
            v = blk.block_val.numpy()
            kept = v > 0
            ns = int(slot.max()) + 1
            per = [float(kept[slot == j].mean()) for j in range(ns)]
            glob = float(kept[slot < 0].mean()) if (slot < 0).any() else None
            REC[kind].append([N[0], float(kept.mean()), float(v.sum() / ln.sum()), per, glob])


_orig = wp.capture_launch


def capture_launch(*a, **kw):
    r = _orig(*a, **kw)
    N[0] += 1
    try:
        _sample()
        if N[0] % 200 == 0:  # il3_eval.py leaves through os._exit, which skips atexit
            _dump(quiet=True)
    except Exception as e:  # never break the run
        if N[0] < 5:
            print("CULLSTAT sample error", repr(e), flush=True)
    return r


wp.capture_launch = capture_launch


def _dump(quiet=False):
    out = {"launches": N[0]}
    for kind, rows in REC.items():
        if not rows:
            continue
        slot, ln, shp = SLOT[kind]
        out[kind] = {"n_blocks": int(len(slot)), "n_pairs": int(ln.sum()),
                     "slot_len": [int(ln[slot == j][0]) for j in range(int(slot.max()) + 1)],
                     "slot_shape_world0": [int(x) for x in shp[slot >= 0][: int(slot.max()) + 1]],
                     "rows": rows}
        k = np.array([r[2] for r in rows])
        if not quiet: print(f"CULLSTAT {kind}: {len(rows)} samples, pairs kept mean {k.mean():.3f} min {k.min():.3f} max {k.max():.3f}", flush=True)
    json.dump(out, open(OUT, "w"))
    if not quiet: print("CULLSTAT wrote", OUT, "launches", N[0], flush=True)


atexit.register(_dump)
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
