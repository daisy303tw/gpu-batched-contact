"""Find, without task knowledge, which collision shapes of a PhysX scene cost step time but do not matter to the
policy (2026-11-03). Runs with plain python3 and starts the Isaac runs one at a time (px_approx.py).

  1. base   step time of the scene as it is (bench_p2p.py, four-task mix, trained policy), plus the list of every
            collision prim; the ones with a cheaper PhysX collision are the candidates
  2. assets every asset (USD file) with candidates: all of its candidates made cheaper at once
  3. shrink an asset that saves at least --min_save of the base step time: its prims are dropped one at a time,
            and a drop is kept when the rest still saves at least --keep of what the group saved (11/03: halving
            did not work, the saving needed all three prims of a costly pair type together; and a plain "still
            saves 5%" kept a drop that lost 90% of the saving)
  4. matter each group found, and all of them together: the same trained policy evaluated with the group made
            cheaper (eval_p2p.py), success per task against the base evaluation. A group whose change stays within
            2 standard errors on every task is marked "train cheaper"; otherwise "keep exact"
  5. final  step time with every "train cheaper" group, and base again (run-to-run noise of the step time)

2026-11-04: a prim can have several cheaper collisions (px_approx.py: the default, then convexDecomposition,
sphereFill, sdfRes, sdfTri). Steps 2 to 4 run per asset and per method (--methods); a group item is [asset, path]
for the default (so the 11/03 runs are reused with --resume) or [asset, path, method]. For the final step every prim
gets the method of its "train cheaper" group that saved the most.

Nothing in here names a shape or a task: the asset and prim names only come from the scene's own list.
    python3 px_auto_search.py --out DIR --checkpoint CK --isaac SCENE_SCRIPTS --python ISAAC_PYTHON --cwd SCENE_ROOT

The scene scripts (bench_p2p.py, eval_p2p.py) are not part of this release; see README.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--num_envs", type=int, default=2048)
p.add_argument("--bench_steps", type=int, default=300)
p.add_argument("--mix", default="hetero:1,1,1,1")
p.add_argument("--per_task", type=int, default=256, help="Eval trials per task.")
p.add_argument("--min_save", type=float, default=0.05, help="Smallest step-time saving to follow, fraction of base.")
p.add_argument("--keep", type=float, default=0.9, help="Drop a prim when the rest keeps this share of the saving.")
p.add_argument("--methods", default="default,convexDecomposition,sphereFill,sdfRes,sdfTri",
               help="Cheaper collisions to try per asset (2026-11-04); 'default' is each prim's first option.")
p.add_argument("--resume", action="store_true", help="Reuse the runs of an earlier start (same prims, rc 0).")
p.add_argument("--isaac", default=os.environ.get("P2P_SCRIPTS"), help="Folder with bench_p2p.py and eval_p2p.py.")
p.add_argument("--python", default=os.environ.get("P2P_PYTHON", "python"), help="Python of the Isaac Sim 5.1 env.")
p.add_argument("--cwd", default=os.environ.get("P2P_ROOT", "."), help="Working directory of the scene runs.")
args = p.parse_args()
if not args.isaac:
    p.error("--isaac (or P2P_SCRIPTS) is required")
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
LOG = OUT / "search.log"
state = dict(runs=[], groups=[])


def log(msg):
    line = f"[{time.strftime('%F %T %Z')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def rules_of(group):  # items [asset, path] (the prim's default) or [asset, path, method]
    return ";".join(f"{x[0]}:{x[1]}" + (f"@{x[2]}" if len(x) > 2 else "") for x in group)


def run(tag, script, extra, group, inventory=False):
    env = dict(os.environ, PX_APPROX=rules_of(group))
    if inventory:
        env["PX_INVENTORY"] = str(OUT / "inventory.json")
    cmd = [args.python, str(HERE / "px_approx.py"), str(Path(args.isaac) / script), "--headless",
           "--checkpoint", args.checkpoint] + extra
    t0 = time.time()
    with open(OUT / f"{tag}.log", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=os.path.expanduser(args.cwd),
                             timeout=5400)
    text = (OUT / f"{tag}.log").read_text(errors="replace")
    return rc, text, time.time() - t0


def _key(group):
    return json.dumps(sorted(map(list, group)))


def cached(kind, group):  # a run of an earlier start of this search with the same prims (--resume)
    for r in reversed(state.get("previous", [])):
        if r["kind"] == kind and r["rc"] == 0 and _key(r["group"]) == _key(group):
            return r
    return None


def bench(tag, group, inventory=False):
    c = cached("bench", group)
    if c and c.get("median_ms") is not None and not inventory and tag != "base_again":  # base_again measures the noise
        state["runs"].append(dict(c, cached_from=c["tag"]))
        save()
        log(f"bench {tag}: cached from {c['tag']}, median {c['median_ms']} ms")
        return c["median_ms"]
    rc, text, wall = run(tag, "bench_p2p.py", ["--out", str(OUT / f"{tag}.json"), "--num_envs", str(args.num_envs),
                                                "--steps", str(args.bench_steps), "--configs", args.mix, "--no_contacts"],
                         group, inventory)
    m = re.search(r"\[BENCH\] \S+ counts=.*? median ([\d.]+) ms", text)
    ms = float(m.group(1)) if m else None
    applied = len(re.findall(r"made cheaper", text)) and sum(int(x) for x in re.findall(r"(\d+) made cheaper", text))
    rec = dict(kind="bench", tag=tag, group=group, rc=rc, median_ms=ms, applied=applied, wall_s=round(wall))
    state["runs"].append(rec)
    save()
    log(f"bench {tag}: rc={rc} median {ms} ms, {applied} prims made cheaper, {len(group)} asked, {wall:.0f} s")
    return ms


def evaluate(tag, group):
    c = cached("eval", group)
    if c and c.get("tasks"):
        state["runs"].append(dict(c, cached_from=c["tag"]))
        save()
        log(f"eval {tag}: cached from {c['tag']}")
        return c["tasks"]
    rc, text, wall = run(tag, "eval_p2p.py", ["--out", str(OUT / f"{tag}.json"), "--per_task", str(args.per_task)], group)
    m = re.search(r"RESULT_JSON (\{.*\})", text)
    tasks = {k: dict(success=v["success_rate"], n=v["n_first_episodes"]) for k, v in json.loads(m.group(1))["tasks"].items()} if m else None
    state["runs"].append(dict(kind="eval", tag=tag, group=group, rc=rc, tasks=tasks, wall_s=round(wall)))
    save()
    log(f"eval {tag}: rc={rc} " + (", ".join(f"{k} {v['success']:.3f} (n={v['n']})" for k, v in tasks.items()) if tasks else "no result"))
    return tasks


def save():
    (OUT / "search.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def main():
    log(f"start: {vars(args)}")
    if args.resume and (OUT / "search.json").exists():
        old = json.loads((OUT / "search.json").read_text())
        state["previous"] = old.get("previous", []) + old.get("runs", [])
        log(f"resume: {len(state['previous'])} earlier runs can be reused")
    c = cached("bench", [])
    inv_ok = (OUT / "inventory.json").exists()  # 11/04: a new out dir lists the prims again (with every method)
    base = c["median_ms"] if c and inv_ok else bench("base", [], inventory=True)
    if c and inv_ok:
        log(f"bench base: cached from {c['tag']}, median {base} ms")
    inv = json.loads((OUT / "inventory.json").read_text())
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    cands = []  # (group key, item)
    for r in inv:
        opts = r.get("options") or ([r["cheaper"]] if r.get("cheaper") else [])
        for m in methods:
            if m == "default" and opts:
                cands.append(((r["asset"], "default"), (r["asset"], r["path"])))
            elif m in opts[1:]:
                cands.append(((r["asset"], m), (r["asset"], r["path"], m)))
    state["inventory_summary"] = dict(prims=len(inv), candidates=len(cands))
    log(f"{len(inv)} collision prims, {len(cands)} (prim, method) candidates: "
        + ", ".join(sorted({f"{a}/{m}" for (a, m), _ in cands})))
    thr = args.min_save * base
    by_asset = {}
    for key, item in cands:
        by_asset.setdefault(key, []).append(item)
    found = []

    def test(tag, group):
        ms = bench(tag, group)
        return None if ms is None else base - ms

    def shrink(tag, group, saving):
        g, i = list(group), 0
        while len(g) > 1 and i < len(g):
            rest = g[:i] + g[i + 1:]
            s = test(f"{tag}_wo{len(g)}_{i}", rest)
            if s is not None and s >= max(thr, args.keep * saving):
                g, saving = rest, s
            else:
                i += 1
        found.append(dict(group=g, saving_ms=saving))

    for (a, m), group in sorted(by_asset.items()):
        tag = f"asset_{a}" if m == "default" else f"asset_{a}_{m}"
        s = test(tag, group)
        if s is not None and s >= thr:
            shrink(tag, group, s)
    state["groups"] = found
    save()
    log(f"groups saving at least {thr:.1f} ms: " + "; ".join(f"{g['saving_ms']:.1f} ms {g['group']}" for g in found))
    if not found:
        bench("base_again", [])
        log("ALL DONE (nothing to make cheaper)")
        return
    base_ev = evaluate("eval_base", [])
    for i, g in enumerate(found):
        ev = evaluate(f"eval_group{i}", g["group"])
        g["eval"] = ev
        worst = 0.0
        for t, b in (base_ev or {}).items():
            if not ev or t not in ev:
                worst = math.inf
                continue
            se = math.sqrt(max(b["success"] * (1 - b["success"]), 1e-4) / max(b["n"], 1)
                           + max(ev[t]["success"] * (1 - ev[t]["success"]), 1e-4) / max(ev[t]["n"], 1))
            worst = max(worst, abs(ev[t]["success"] - b["success"]) / se)
        g["max_change_in_se"] = round(worst, 2)
        g["decision"] = "train cheaper" if worst <= 2.0 else "keep exact"
        save()
        log(f"group {i}: saves {g['saving_ms']:.1f} ms, largest success change {worst:.1f} SE -> {g['decision']}")
    best = {}  # prim -> (saving, item): the method of the "train cheaper" group that saved the most
    for g in found:
        if g["decision"] == "train cheaper":
            for x in g["group"]:
                k = (x[0], x[1])
                if k not in best or g["saving_ms"] > best[k][0]:
                    best[k] = (g["saving_ms"], x)
    cheap = [x for _, x in best.values()]
    if cheap:
        state["final_ms"] = bench("final", cheap)
        state["final_eval"] = evaluate("eval_final", cheap)
    state["base_again_ms"] = bench("base_again", [])
    save()
    log("ALL DONE")


main()
