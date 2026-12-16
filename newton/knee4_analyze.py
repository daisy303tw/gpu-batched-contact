"""knee4 analysis: per configuration (mean of the two runs) frame time, cost per environment, SM clock and power over
the exact timed window, per-group kernel time per environment, footprint per tile. Usage: python knee4_analyze.py tiling.log (reads tiling_smi.csv next to it)"""
import json, sys, datetime, collections, statistics as st

# nvidia-smi timestamps are local time; BENCH t_start / t_end are epoch seconds


def smi(path):
    out = []
    for line in open(path).readlines()[1:]:
        f = [x.strip() for x in line.split(",")]
        try:
            t = datetime.datetime.strptime(f[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            out.append((t, float(f[1].split()[0]), float(f[3].split()[0]), float(f[4]), float(f[5].split()[0])))
        except Exception:
            pass
    return out


log = sys.argv[1]
S = smi(log.replace(".log", "_smi.csv"))
B, K, F, C = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
contam = []
for line in open(log):
    if line.startswith("BENCH_CONTAMINATED"):
        contam.append(json.loads(line.split(" ", 1)[1])["tag"])
        continue
    for pre, D in (("BENCH ", B), ("BREAKDOWN ", K), ("FOOTPRINT ", F), ("CONTACTS ", C)):
        if line.startswith(pre):
            d = json.loads(line[len(pre):])
            D[d["tag"].rsplit("_r", 1)[0]].append(d)
print("contaminated:", contam)

rows = {}
for cfg, runs in B.items():
    clk, mn, pw, pmax, temp, n = [], [], [], [], [], 0
    for d in runs:
        w = [s for s in S if d["t_start"] - 0.05 <= s[0] <= d["t_end"] + 0.05]
        n += len(w)
        if w:
            clk.append(st.mean(s[1] for s in w)); mn.append(min(s[1] for s in w))
            pw.append(st.mean(s[2] for s in w)); pmax.append(max(s[2] for s in w)); temp.append(max(s[3] for s in w))
    W = runs[0]["worlds"]
    ms = [d["frame_ms_median"] for d in runs]
    rows[cfg] = dict(W=W, ms=st.mean(ms), spread=(max(ms) - min(ms)) / st.mean(ms) * 100, us=st.mean(ms) * 1000 / W,
                     n=n, clk=st.mean(clk) if clk else float("nan"), minclk=min(mn) if mn else float("nan"),
                     W_mean=st.mean(pw) if pw else float("nan"), W_max=max(pmax) if pmax else float("nan"),
                     temp=max(temp) if temp else float("nan"))

print(f"\n{'config':34s} {'ms':>7s} {'sprd%':>5s} {'us/env':>6s} {'n':>4s} {'clk':>5s} {'min':>5s} {'Wavg':>5s} {'Wmax':>5s} {'T':>3s}")
for cfg in sorted(rows, key=lambda c: (c.split("_w")[0], rows[c]["W"], c)):
    r = rows[cfg]
    print(f"{cfg:34s} {r['ms']:7.2f} {r['spread']:5.1f} {r['us']:6.2f} {r['n']:4d} {r['clk']:5.0f} {r['minclk']:5.0f} {r['W_mean']:5.0f} {r['W_max']:5.0f} {r['temp']:3.0f}")

print("\nkernel groups, us per environment per frame (eager, mean of runs); gpu = sum of all kernels")
groups = ["find_face_edge", "find_particle", "gather_contact_force", "elasticity", "integrate"]
print(f"{'config':34s} {'gpu':>6s} " + " ".join(f"{g[:10]:>10s}" for g in groups) + f" {'other':>6s} {'launch':>6s}")
for cfg in sorted(K, key=lambda c: (c.split("_w")[0], rows.get(c, {"W": 0})["W"], c)):
    ks = K[cfg]
    W = rows[cfg]["W"] if cfg in rows else None
    if not W:
        continue
    g = {x: st.mean(k["groups_ms_per_frame"].get(x, 0.0) for k in ks) * 1000 / W for x in groups}
    print(f"{cfg:34s} {st.mean(k['gpu_ms_per_frame'] for k in ks) * 1000 / W:6.2f} " + " ".join(f"{g[x]:10.3f}" for x in groups)
          + f" {st.mean(k['other_ms_per_frame'] for k in ks) * 1000 / W:6.3f} {st.mean(k['launches_per_frame'] for k in ks):6.0f}")

print("\ntop kernels per environment (ns per env per frame), 1.8 base: w1024 k1 / w8192 k1 / w8192 k8, and 1.6.1")
for fam, cfgs in (("180_base", ["k4_180_base_w1024_k1", "k4_180_base_w2048_k1", "k4_180_base_w4096_k1", "k4_180_base_w8192_k1", "k4_180_base_w8192_k8"]),
                  ("180_rule", ["k4_180_rule_w1024_k1", "k4_180_rule_w8192_k1", "k4_180_rule_w8192_k8"]),
                  ("161_base", ["k4_161_base_w1024_k1", "k4_161_base_w8192_k1", "k4_161_base_w8192_k8"])):
    tab = collections.defaultdict(dict)
    for c in cfgs:
        if c not in K:
            continue
        W = rows[c]["W"]
        acc = collections.defaultdict(list)
        for k in K[c]:
            for name, ms in k["top_kernels_ms_per_frame"]:
                acc[name].append(ms)
        for name, v in acc.items():
            tab[name][c] = st.mean(v) * 1e6 / W
    print("--", fam, " | ".join(c.replace("k4_", "") for c in cfgs))
    for name in sorted(tab, key=lambda n: -max(tab[n].values())):
        nm = name.replace("forward kernel ", "")[:60]
        print(f"  {nm:60s} " + " ".join(f"{tab[name].get(c, float('nan')):8.1f}" for c in cfgs))

print("\nfootprint per tile (MB): allocated / used; used by root")
for cfg in sorted(F, key=lambda c: (c.split("_w")[0], rows.get(c, {"W": 0})["W"], c)):
    f = F[cfg][0]
    print(f"{cfg:34s} tile {f['tile_mb']:7.1f} / {f['tile_used_mb']:6.1f}  total {f['total_mb']:7.1f} / {f['total_used_mb']:7.1f}  "
          f"soft {f['tile_contacts']['soft_count']}/{f['tile_contacts']['soft_cap']}  " + json.dumps(f["tile_used_by_root_mb"]))
for cfg in ("k4_180_base_w1024_k1", "k4_180_base_w8192_k1"):
    if cfg in F:
        print("top used arrays", cfg, json.dumps(F[cfg][0]["tile_top_used_mb"][:16]))

print("\ncontacts per tile 0")
for cfg in sorted(C):
    print(f"{cfg:34s}", " ".join(str(c["soft_contacts"]) for c in C[cfg]), C[cfg][0]["per_particle_mean"], C[cfg][0]["per_particle_max"])
