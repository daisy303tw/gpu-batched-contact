"""Per-kernel GPU time of Lift-Cloth policy steps while
a trained policy acts (il3_profile.py only drives random actions). Counts CUDA-graph launches (4 per policy step); at
launch KPROF_START it starts torch.profiler (CUPTI, sees kernels inside CUDA graphs) and stops it KPROF_N launches
later, then writes the summed duration per kernel name.

    KPROF_START=280 KPROF_N=8 python il3_kprof.py OUT.json il3_pp_cull.py il3_shape_contact.py il3_eval.py ...
"""
import gzip, json, os, runpy, sys
from collections import defaultdict
import torch
from torch.profiler import ProfilerActivity, profile
import warp as wp

OUT = sys.argv[1]
START = int(os.environ.get("KPROF_START", "280"))
NL = int(os.environ.get("KPROF_N", "8"))
N = [0]
P = [None]
_orig = wp.capture_launch


def _finish():
    prof = P[0]
    torch.cuda.synchronize()
    prof.__exit__(None, None, None)
    P[0] = "done"
    raw = OUT + ".trace.json"
    prof.export_chrome_trace(raw)
    ev = json.load(open(raw)).get("traceEvents", [])
    tot, cnt = defaultdict(float), defaultdict(int)
    for e in ev:
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e:
            tot[e["name"]] += e["dur"]
            cnt[e["name"]] += 1
    with open(raw, "rb") as fi, gzip.open(raw + ".gz", "wb") as fo:
        fo.write(fi.read())
    os.remove(raw)
    json.dump({"start_launch": START, "launches": NL, "kernel_us": dict(tot), "kernel_n": dict(cnt),
               "total_us": sum(tot.values())}, open(OUT, "w"))
    print(f"KPROF wrote {OUT}: {len(tot)} names, {sum(tot.values()) / 1000:.1f} ms GPU in {NL} launches", flush=True)


def capture_launch(*a, **kw):
    if N[0] == START and P[0] is None:
        try:
            torch.cuda.synchronize()
            P[0] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            P[0].__enter__()
        except Exception as e:
            P[0] = "failed"
            print("KPROF start error", repr(e), flush=True)
    r = _orig(*a, **kw)
    N[0] += 1
    if N[0] == START + NL and P[0] not in (None, "failed", "done"):
        try:
            _finish()
        except Exception as e:
            P[0] = "failed"
            print("KPROF finish error", repr(e), flush=True)
    return r


wp.capture_launch = capture_launch
script = sys.argv[2]
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name="__main__")
