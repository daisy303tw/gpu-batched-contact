"""Figures for the PP final project paper (2026-11-11). Run with any Python that has matplotlib 3.10:
``python make_figs.py`` (the benchmark logs are read from $PP_RUNS, default ../out). Writes PDF (for LaTeX) and PNG (for checking) next to this file.

Data: fig_cloth_breakdown uses numbers from our 10/28 profile (scripts/run_isaaclab_profile.sh, copied below); fig_physx_mix reads $PP_RUNS/physx_excl/A_mix_r1.json and A_mix_r2.json (11/12, exclusive
GPU; written by the Play2Perfect benchmark script, which is not part of this release); fig_scaling parses
$PP_RUNS/scaling.log (``scripts/run_newton_bench.sh scaling``; our original log was knee3.log) and fig_configs
$PP_RUNS/table.log (``scripts/run_newton_bench.sh table``; our original logs were table1.log and table2.log).
A figure whose input is missing is skipped with a message.

Palette: reference categorical slots 1-4 (blue, orange, aqua, yellow), validated 11/11 with a palette checker (light mode, adjacent pairs for stacks; first three all-pairs for lines): all checks pass; aqua and
yellow are below 3:1 contrast on white, so every figure that uses them has a legend and direct labels.

Font size: 11/12 all text raised to FONT_PT = 8 pt, the minimum for text inside figures in the course's PPoPP template
(it was 5.8-7.5 pt). Figures are drawn at the printed column width, so these sizes are the printed sizes.
"""

import collections
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
RUNS = os.path.expanduser(os.environ.get("PP_RUNS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "out")))
OUT = os.path.dirname(os.path.abspath(__file__))
COL_W = 3.33  # ACM two-column width in inches
FONT_PT = 8  # template: text inside figures >= 8 pt

plt.rcParams.update({
    "font.size": FONT_PT, "axes.titlesize": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
    "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    # LaTeX includes every figure at \columnwidth (241 pt = 3.35 in); a wider PDF would be scaled down and its text
    # would drop below 8 pt, so report the saved width.
    fig.canvas.draw()
    width = fig.get_tightbbox(fig.canvas.get_renderer()).width + 0.04
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name, f"width {width:.2f} in", "TOO WIDE" if width > 3.35 else "ok")


def stacked(ax, labels, series, colors, names, horizontal=False, value_min=None):
    """Stacked bars with a 1 pt surface gap between segments and value labels on segments large enough to hold one."""
    bottoms = [0.0] * len(labels)
    xs = range(len(labels))
    for vals, c, n in zip(series, colors, names):
        if horizontal:
            ax.barh(xs, vals, left=bottoms, color=c, edgecolor="white", linewidth=1.0, height=0.62, label=n)
        else:
            ax.bar(xs, vals, bottom=bottoms, color=c, edgecolor="white", linewidth=1.0, width=0.62, label=n)
        for i, v in enumerate(vals):
            if value_min is not None and v >= value_min:
                mid = bottoms[i] + v / 2
                txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
                if horizontal:
                    ax.text(mid, i, txt, ha="center", va="center", fontsize=FONT_PT, color=INK)
                else:
                    ax.text(i, mid, txt, ha="center", va="center", fontsize=FONT_PT, color=INK)
        bottoms = [b + v for b, v in zip(bottoms, vals)]
    return bottoms


# ---------------------------------------------------------------- Fig: Newton Lift-Cloth step breakdown vs envs
# 10/28 profile, scripts/run_isaaclab_profile.sh (Isaac Lab 3.0, Newton 1.6.1, Warp 1.17, random actions)
def fig_cloth_breakdown():
    envs = ["64", "256", "1,024", "2,048"]
    force = [36.5, 37.5, 46.0, 51.8]
    detect = [3.0, 8.3, 29.5, 57.7]
    elastic = [1.9, 3.5, 9.1, 21.0]
    other = [7.2, 8.2, 11.5, 15.1]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    tops = stacked(ax, envs, [force, detect, elastic, other], [BLUE, ORANGE, AQUA, YELLOW],
                   ["Contact-force accumulation", "Contact detection", "Elastic update", "Other"],
                   value_min=14)  # an 8 pt number needs a segment of about 13 ms at this scale
    for i, t in enumerate(tops):
        ax.text(i, t + 2, f"{t:.0f}", ha="center", va="bottom", fontsize=FONT_PT, color=INK)
    ax.set_xticks(range(len(envs)), envs)
    ax.set_xlabel("Environments")
    ax.set_ylabel("GPU time per policy step (ms)")
    ax.set_ylim(0, 162)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.0, columnspacing=0.8)
    save(fig, "fig_cloth_breakdown")


# ---------------------------------------------------------------- Fig: PhysX step time vs number of Screw-Leg envs
# $PP_RUNS/physx_excl/A_mix_r{1,2}.json (physx_excl.sh block A, 11/12, exclusive GPU): 12,288 envs, contact
# reporting off, mean of the last 300 of 1,200 steps per mix, averaged over the two runs. Before 11/12 the numbers of
# an earlier run were written in here: [70, 485, 531, 580, 717] (contact reporting on).
def fig_physx_mix():
    mixes = ["homo_tight", "screw_1_16", "screw_1_4", "screw_1_2", "homo_screw"]
    # A_mix_r2 was postponed to the night of 11/12 (physx_yield.sh, physx_night.sh); until it exists, run 1 alone
    paths = [os.path.join(RUNS, "physx_excl", f"A_mix_r{r}.json") for r in (1, 2)]
    runs = [json.load(open(p))["configs"] for p in paths if os.path.exists(p)]
    n = [runs[0][m]["counts"][3] for m in mixes]  # Screw-Leg is task 3
    assert n == [0, 768, 3072, 6144, 12288], n
    ms = [mean([sum(c[m]["step_ms"][-300:]) / 300 for c in runs]) for m in mixes]
    print(f"fig_physx_mix ({len(runs)} run(s)):", [f"{x:.1f}" for x in ms], f"ratio 768/0 {ms[1] / ms[0]:.2f}")
    fig, ax = plt.subplots(figsize=(COL_W, 1.7))
    ax.plot(n, ms, color=BLUE, linewidth=1.5, marker="o", markersize=3.5, markeredgecolor="white", markeredgewidth=0.6)
    for x, y, dx, ha in zip(n, ms, [5, -4, 0, 0, 0], ["left", "right", "center", "center", "center"]):
        ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(dx, 5), ha=ha, fontsize=FONT_PT, color=INK)
    ax.annotate(f"768 environments (1/16):\n{ms[1] / ms[0]:.1f}$\\times$ slower than none", xy=(768, 300),
                xytext=(2400, 200), fontsize=FONT_PT, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6))
    ax.set_xticks([0, 3072, 6144, 9216, 12288], ["0", "3,072", "6,144", "9,216", "12,288"])
    ax.set_xlabel("Environments running Screw-Leg (of 12,288)")
    ax.set_ylabel("Policy step (ms)")
    ax.set_ylim(0, 820)
    save(fig, "fig_physx_mix")


def read_bench(path):
    rows = collections.defaultdict(list)
    brk = collections.defaultdict(list)
    if not os.path.exists(path):
        return rows, brk
    for line in open(path):
        if line.startswith("BENCH "):
            d = json.loads(line[6:])
            rows[d["tag"].rsplit("_r", 1)[0]].append(d)
        elif line.startswith("BREAKDOWN "):
            d = json.loads(line[10:])
            brk[d["tag"].rsplit("_r", 1)[0]].append(d)
    return rows, brk


def mean(xs):
    return sum(xs) / len(xs)


# ---------------------------------------------------------------- Fig: cost per environment vs batch size (knee3)
def fig_scaling():
    path = os.path.join(RUNS, "scaling.log")
    if not os.path.exists(path):
        path = os.path.join(RUNS, "knee3.log")  # name of our original log
    rows, _ = read_bench(path)
    worlds = [512, 1024, 2048, 3072, 4096, 6144, 8192]
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    for v, c, mk, name in (("161", BLUE, "o", "Newton 1.6.1"), ("180rc2", ORANGE, "s", "Newton 1.8.0rc2")):
        ys = [mean([d["frame_ms_median"] for d in rows[f"A_{v}_w{w}"]]) * 1000 / w for w in worlds]
        ax.plot(worlds, ys, color=c, linewidth=1.5, marker=mk, markersize=3.2, markeredgecolor="white",
                markeredgewidth=0.6, label=name)
        ax.annotate(name, (worlds[0], ys[0]), textcoords="offset points", xytext=(0, 6), ha="left", va="bottom",
                    fontsize=FONT_PT, color=INK)
    tiled = [mean([d["frame_ms_median"] for d in rows[f"T_180rc2_k{k}"]]) * 1000 / 8192 for k in (2, 4, 8)]
    xs_t = [8192 * 1.18, 8192 * 1.36, 8192 * 1.56]  # offset right of the 8,192 column so the marks do not overlap
    ax.plot(xs_t, tiled, linestyle="none", marker="D", markersize=3.2, color=AQUA, markeredgecolor="white",
            markeredgewidth=0.6, label="1.8.0rc2, 8,192 in K tiles")
    # the three tiled points are 0.5-0.7 us apart, too close for one label each: one label, left to right = K 2, 4, 8
    ax.annotate("K = 2, 4, 8", (xs_t[-1], tiled[-1]), textcoords="offset points", xytext=(0, -6), ha="center",
                va="top", fontsize=FONT_PT, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([512, 1024, 2048, 4096, 8192], ["512", "1,024", "2,048", "4,096", "8,192"])
    ax.minorticks_off()
    ax.set_xlim(420, 26000)
    ax.set_ylim(0, 21)
    ax.set_xlabel("Environments")
    ax.set_ylabel("Time per environment\nper frame ($\\mu$s)")
    ax.legend(loc="upper right", handlelength=1.4)
    save(fig, "fig_scaling")


# ---------------------------------------------------------------- Fig: kernel breakdown per configuration (8,192 envs)
CONFIGS = [  # (log, tag, label); same sources as the paper's Table tab:micro (table1 first, table2 for the rest)
    ("table1", "t1_161_base_w8192", "1.6.1 base"),
    ("table1", "t1_161_cull_w8192", "1.6.1 + cull"),
    ("table2", "t2_161_cullseq_w8192", "1.6.1 + cull, ordered"),
    ("table2", "t2_161_sorted_w8192", "1.6.1 + sorted"),
    ("table1", "t1_161_rule_w8192", "1.6.1 + rule"),
    ("table2", "t2_161_allseq_w8192", "1.6.1 + all three"),
    ("table1", "t1_180_base_w8192", "1.8 base"),
    ("table1", "t1_180_det_w8192", "1.8 det"),
    ("table2", "t2_180_detsorted_w8192", "1.8 det + sorted"),
    ("table1", "t1_180_rule_w8192", "1.8 + rule"),
    ("table2", "t2_180_detrulesorted_w8192", "1.8 det + rule + sorted"),
]


# the same configurations under the tags of scripts/run_newton_bench.sh table (one log, table.log)
CONFIGS_TABLE = [
    ("table", "161_base_w8192", "1.6.1 base"),
    ("table", "161_cull_w8192", "1.6.1 + cull"),
    ("table", "161_cullordered_w8192", "1.6.1 + cull, ordered"),
    ("table", "161_sorted_w8192", "1.6.1 + sorted"),
    ("table", "161_rule_w8192", "1.6.1 + rule"),
    ("table", "161_allthree_w8192", "1.6.1 + all three"),
    ("table", "180_base_w8192", "1.8 base"),
    ("table", "180_det_w8192", "1.8 det"),
    ("table", "180_detsorted_w8192", "1.8 det + sorted"),
    ("table", "180_rule_w8192", "1.8 + rule"),
    ("table", "180_detrulesorted_w8192", "1.8 det + rule + sorted"),
]


def fig_configs():
    if os.path.exists(os.path.join(RUNS, "table.log")):
        configs, names = CONFIGS_TABLE, ("table",)
    else:  # our original logs
        configs, names = CONFIGS, ("table1", "table2")
    logs = {k: read_bench(os.path.join(RUNS, f"{k}.log")) for k in names}
    labels, det, acc, ela, oth, frame = [], [], [], [], [], []
    for log, tag, lab in configs:
        rows, brk = logs[log]
        if tag not in brk:
            continue
        g = collections.defaultdict(list)
        for d in brk[tag]:
            for k, v in d["groups_ms_per_frame"].items():
                g[k].append(v)
            g["other"].append(d["other_ms_per_frame"])
        gm = {k: mean(v) for k, v in g.items()}
        labels.append(lab)
        det.append(gm.get("find_face_edge", 0) + gm.get("find_particle", 0))
        acc.append(gm.get("gather_contact_force", 0))
        ela.append(gm.get("elasticity", 0))
        oth.append(gm.get("other", 0) + gm.get("integrate", 0))
        frame.append(mean([d["frame_ms_median"] for d in rows[tag]]))
    # constrained layout keeps the long configuration names and the legend inside the column width
    fig, ax = plt.subplots(figsize=(COL_W - 0.04, 0.22 * len(labels) + 0.85), layout="constrained")
    order = list(range(len(labels)))[::-1]  # first configuration on top
    lab_r = [labels[i] for i in order]
    ser = [[s[i] for i in order] for s in (det, acc, ela, oth)]
    tops = stacked(ax, lab_r, ser, [ORANGE, BLUE, AQUA, YELLOW],
                   ["Contact detection", "Ordered gather", "Elastic update", "Other (incl. 1.8 atomic scatter)"],
                   horizontal=True, value_min=15)
    for i, (t, f) in enumerate(zip(tops, [frame[j] for j in order])):
        ax.text(t + 1.2, i, f"{f:.1f} ms", va="center", fontsize=FONT_PT, color=INK)
    ax.set_yticks(range(len(lab_r)), lab_r)
    ax.set_xlabel("GPU time per frame (ms),\n8,192 environments")
    ax.set_xlim(0, max(tops) * 1.18)
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside upper center", ncol=2, handlelength=1.0, columnspacing=0.8)
    save(fig, "fig_configs")


if __name__ == "__main__":
    for f in (fig_cloth_breakdown, fig_physx_mix, fig_scaling, fig_configs):
        try:
            f()
        except Exception as e:  # noqa: BLE001  (missing or incomplete logs in $PP_RUNS)
            print(f"{f.__name__}: skipped ({type(e).__name__}: {e})")
