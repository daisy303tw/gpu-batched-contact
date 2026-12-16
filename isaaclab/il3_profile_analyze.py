"""Summarise the torch.profiler traces of il3_profile.py (2026-10-28): per policy step, how long the GPU was busy,
how many kernels ran and how long each took, whether kernels overlapped (parallel streams), how much CPU time went
into synchronising and copying between CPU and GPU, and which kernels took the time.

    py il3_profile_analyze.py prof/cloth_newton_n64 prof/cloth_physx_n64 ...   (paths without extension)
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import defaultdict

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}


def union_len(iv):
    """Total length covered by intervals [(start, end)], and the gaps between them."""
    iv = sorted(iv)
    total, gaps = 0.0, []
    cur_s, cur_e = None, None
    for s, e in iv:
        if cur_e is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
    if cur_e is not None:
        total += cur_e - cur_s
    return total, gaps


def max_overlap(iv):
    ev = sorted([(s, 1) for s, _ in iv] + [(e, -1) for _, e in iv], key=lambda x: (x[0], x[1]))
    cur = best = 0
    for _, d in ev:
        cur += d
        best = max(best, cur)
    return best


def short(name):
    name = re.sub(r"<.*", "", name)
    name = re.sub(r"\(.*", "", name)
    return name[:90]


def analyse(path):
    meta = json.load(open(path + ".json"))
    with gzip.open(path + ".trace.json.gz", "rt") as f:
        tr = json.load(f)
    evs = [e for e in tr["traceEvents"] if e.get("ph") == "X"]
    steps = sorted([e for e in evs if e.get("cat") == "user_annotation" and e["name"].startswith("step_")],
                   key=lambda e: e["ts"])
    gpu = [e for e in evs if e.get("cat") in GPU_CATS]
    cpu_api = [e for e in evs if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    rows = []
    kern_tot = defaultdict(float)
    kern_n = defaultdict(int)
    for st in steps:
        a, b = st["ts"], st["ts"] + st["dur"]
        g = [e for e in gpu if a <= e["ts"] < b]
        iv = [(e["ts"], e["ts"] + e["dur"]) for e in g]
        busy, gaps = union_len(iv)
        ks = [e for e in g if e["cat"] == "kernel"]
        mc = [e for e in g if e["cat"] == "gpu_memcpy"]
        api = [e for e in cpu_api if a <= e["ts"] < b]
        api_n = defaultdict(int)
        api_t = defaultdict(float)
        for e in api:
            api_n[e["name"]] += 1
            api_t[e["name"]] += e["dur"]
        sync_us = sum(t for n, t in api_t.items() if "ynchronize" in n)
        launches = sum(c for n, c in api_n.items() if re.match(r"(cuda|cu)LaunchKernel", n))
        graph_launches = sum(c for n, c in api_n.items() if "GraphLaunch" in n)
        mc_kind = defaultdict(int)
        for e in mc:
            kind = re.search(r"(HtoD|DtoH|DtoD|HtoH|PtoP)", e["name"])
            mc_kind[kind.group(1) if kind else e["name"][:20]] += 1
        for e in ks:
            kern_tot[short(e["name"])] += e["dur"]
            kern_n[short(e["name"])] += 1
        kd = sorted(e["dur"] for e in ks)
        rows.append(dict(
            wall_ms=st["dur"] / 1e3, gpu_busy_ms=busy / 1e3, gpu_busy_frac=busy / st["dur"],
            n_kernels=len(ks), kernel_us_median=kd[len(kd) // 2] if kd else None,
            kernel_sum_ms=sum(kd) / 1e3, max_concurrent=max_overlap(iv) if iv else 0,
            gaps_lt10us_ms=sum(x for x in gaps if x < 10) / 1e3,
            gaps_10_100us_ms=sum(x for x in gaps if 10 <= x < 100) / 1e3,
            gaps_ge100us_ms=sum(x for x in gaps if x >= 100) / 1e3, n_gaps_ge100us=sum(1 for x in gaps if x >= 100),
            memcpy=dict(mc_kind), memcpy_ms=sum(e["dur"] for e in mc) / 1e3,
            cpu_sync_ms=sync_us / 1e3, launches=launches, graph_launches=graph_launches))
    n = len(rows)
    avg = {k: sum(r[k] for r in rows) / n for k in rows[0] if isinstance(rows[0][k], (int, float)) and rows[0][k] is not None}
    tot = sum(kern_tot.values())
    top = sorted(kern_tot.items(), key=lambda x: -x[1])[:15]
    return dict(name=path.split("/")[-1], num_envs=meta["num_envs"], physics=meta["physics"],
                step_ms_noprof=meta["step_ms_median"], newton=meta.get("newton"), per_step=avg,
                top_kernels=[dict(name=k, share=round(v / tot, 3), ms_per_step=round(v / n / 1e3, 3),
                                  n_per_step=kern_n[k] / n, us_each=round(v / kern_n[k], 1)) for k, v in top])


def main():
    out = [analyse(p) for p in sys.argv[1:]]
    for r in out:
        s = r["per_step"]
        print(f"\n== {r['name']} ({r['physics']}, {r['num_envs']} envs): step {r['step_ms_noprof']:.1f} ms without "
              f"profiler, {s['wall_ms']:.1f} ms with")
        print(f"   GPU busy {s['gpu_busy_ms']:.1f} ms ({100 * s['gpu_busy_frac']:.0f}%), kernels {s['n_kernels']:.0f} "
              f"(median {s['kernel_us_median']:.1f} us), max concurrent {s['max_concurrent']:.0f}, "
              f"gaps <10us {s['gaps_lt10us_ms']:.1f} / 10-100us {s['gaps_10_100us_ms']:.1f} / >=100us "
              f"{s['gaps_ge100us_ms']:.1f} ms ({s['n_gaps_ge100us']:.0f}), memcpy {s['memcpy_ms']:.2f} ms, "
              f"CPU sync {s['cpu_sync_ms']:.1f} ms, launches {s['launches']:.0f}, graph launches {s['graph_launches']:.0f}")
        if r["newton"] and "n_colors" in r["newton"]:
            nw = r["newton"]
            print(f"   newton: {nw.get('solver')} graph={nw.get('cuda_graph')} particles {nw.get('particle_count')} "
                  f"colors {nw.get('n_colors')} sizes {nw.get('color_sizes')}")
        for k in r["top_kernels"]:
            print(f"   {100 * k['share']:5.1f}%  {k['ms_per_step']:7.3f} ms  x{k['n_per_step']:7.1f}  "
                  f"{k['us_each']:8.1f} us  {k['name']}")
    with open("prof_summary.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
