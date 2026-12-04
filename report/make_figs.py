"""Figures for the mini-project report. One command: python make_figs.py OUTDIR

fig_l19.pdf   : Lecture 19 reproduction (FID sample-size bias; same FID, opposite precision/recall)
fig_audio.pdf : AudioSR sample-size curve + averaging and energy-only effects vs. CFG scale (CLAP, EnCodec; jackknife 95% intervals)
"""

import json
import os
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6, "lines.linewidth": 1.1,
                     "lines.markersize": 3.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
C = {"exact": "#222222", "dps": "#d1495b", "pigdm": "#2e86ab", "mean": "#d1495b", "mag": "#edae49", "s": "#2e86ab"}


def fig_l19(out):
    sys.path.insert(0, str(ROOT / "l19"))
    import numpy as np
    import l19_repro as L
    res = json.load(open(ROOT / "l19/results.json"))
    rows = res["fig1"]
    ms = sorted({r["m"] for r in rows})
    fig, ax = plt.subplots(1, 4, figsize=(5.5, 1.42), gridspec_kw={"width_ratios": [1.2, 1, 1, 1]})
    a = ax[0]
    mean = [st.mean(r["fid"] for r in rows if r["m"] == m) for m in ms]
    sd = [st.stdev(r["fid"] for r in rows if r["m"] == m) for m in ms]
    a.errorbar(ms, mean, yerr=sd, fmt="o-", c="#2e86ab", capsize=2, label="FID (ours, 5 seeds)")
    a.plot(ms, [64 * 65 / (2 * m) + 128 / m for m in ms], "--", c="0.5", lw=0.8, label=r"$d(d{+}1)/(2m) + 2d/m$")
    a.plot([100, 200, 500, 1000, 2000, 5000], [22, 11, 4.5, 2.3, 1.1, 0.4], "x", c="#d1495b", ms=5, label="L19 slide")
    a.axhline(0, c="k", lw=0.5)
    a.set_xscale("log")
    a.set_xlabel("samples per set $m$")
    a.set_title("(a) same 64-d Gaussian: FID bias")
    a.legend(frameon=False, loc="upper right")
    f3 = res["fig3"]
    rng = np.random.default_rng(0)
    unit = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], float)
    real = L.mixture(rng, 2000, f3["c"] * unit, f3["s"])
    A = L.mixture(rng, 2000, f3["c"] * unit[:3], f3["s"])
    B = f3["sigma_B"] * rng.standard_normal((2000, 2))
    r3 = f3["rows"]

    def m3(k):
        return st.mean(r[k] for r in r3)

    def s3(k):
        return st.stdev(r[k] for r in r3)

    panels = [("(b) real data", real, None),
              (f"(c) A drops a mode", A, f"FID {m3('fid_A'):.2f}  P {m3('P_A'):.2f}  R {m3('R_A'):.2f}\nslide 0.93 / 0.98 / 0.71"),
              (f"(d) B over-dispersed", B, f"FID {m3('fid_B'):.2f}  P {m3('P_B'):.2f}  R {m3('R_B'):.2f}\nslide 0.92 / 0.39 / 0.99")]
    for i, (t, pts, txt) in enumerate(panels):
        a = ax[i + 1]
        if i:
            a.scatter(real[:800, 0], real[:800, 1], s=0.5, c="0.8", rasterized=True)
        a.scatter(pts[:800, 0], pts[:800, 1], s=0.5, c="0.3" if i == 0 else "#2e86ab", rasterized=True)
        a.set_xlim(-8, 8)
        a.set_ylim(-8, 8)
        a.set_aspect("equal", adjustable="box")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(t)
        if txt:
            a.set_xlabel(txt, fontsize=6.4, labelpad=2)
    fig.tight_layout(pad=0.3, w_pad=0.5)
    fig.savefig(out / "fig_l19.pdf", dpi=300)


def fig_audio(out):
    D = ROOT / os.environ.get("RI039_LOCAL", "stage7_local_5090b")
    mc = json.load(open(D / "main/m_curve_clap.json" if (D / "main/m_curve_clap.json").exists() else HERE / "m_curve_clap.json"))
    sw = json.load(open(D / "slm_gsweep/fad_analysis.json"))["models"]
    fig, ax = plt.subplots(1, 3, figsize=(5.5, 1.72))
    a = ax[0]
    ms = [r["m"] for r in mc["rows"]]
    for key, col, lab in (("gen_gen", C["s"], "sample 0 vs. sample 1"), ("gen_ref", C["mean"], "sample 0 vs. reference")):
        y = [r[key][0] for r in mc["rows"]]
        e = [r[key][1] for r in mc["rows"]]
        a.errorbar([1 / m for m in ms], y, yerr=e, fmt="o", c=col, capsize=1.5, label=lab)
        f = mc["fit"][key]
        xs = [0, 1 / 50]
        a.plot(xs, [f["intercept"] + f["slope"] * x for x in xs], "--", c=col, lw=0.7)
    a.set_xlabel("$1/m$ ($m$ = clips per set)")
    a.set_ylabel("CLAP FAD")
    a.set_xlim(0, 0.021)
    a.set_ylim(0, 0.032)
    a.set_title("(a) AudioSR: FAD vs. $1/m$")
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.02, 1.04), fontsize=6, handletextpad=0.3)
    gs = [("g10", 1.0), ("g20", 2.0), ("g35", 3.5), ("g50", 5.0)]
    big = {g: json.load(open(D / f"{root}/fad_analysis.json"))["models"] for g, root in (("g35", "slm_main"), ("g50", "slm_main50"))}
    for k, (model, name, sc) in enumerate((("clap-laion-audio", "CLAP", 1.0), ("encodec-emb-48k", "EnCodec", 1.0))):
        a = ax[k + 1]
        a.axhline(0, c="#888888", lw=0.6)
        for key, col, lab, dx in (("delta_rt", C["mean"], "averaging: avg. $-$ single", -0.09),
                                  ("att_effect", "#6a4c93", "energy only: single at avg. energy $-$ single", 0.09)):
            R = sw[model]["runs"]
            y = [R[g][key]["value"] for g, _ in gs]
            lo = [R[g][key]["value"] - R[g][key]["ci95"][0] for g, _ in gs]
            hi = [R[g][key]["ci95"][1] - R[g][key]["value"] for g, _ in gs]
            a.errorbar([v + dx - 0.12 for _, v in gs], y, yerr=[lo, hi], fmt="o", mfc="white", c=col, capsize=1.2, lw=0.8,
                       label=None)
            yb = [big[g][model]["runs"][g][key] for g, _ in gs[2:]]
            a.errorbar([v + dx + 0.12 for _, v in gs[2:]], [q["value"] for q in yb],
                       yerr=[[q["value"] - q["ci95"][0] for q in yb], [q["ci95"][1] - q["value"] for q in yb]],
                       fmt="D", c=col, capsize=1.2, lw=0.8, ms=3.2, label=None)
        a.set_xlabel("CFG scale")
        a.set_ylabel(f"$\\Delta$ {name} FAD$_\\infty$")
        a.set_xticks([v for _, v in gs])
        a.set_title(f"({'bc'[k]}) {name}" + (" (main analysis)" if k == 0 else " (sensitivity)"))
    from matplotlib.lines import Line2D
    h = [Line2D([], [], c=C["mean"], marker="s", ls="", ms=3.5), Line2D([], [], c="#6a4c93", marker="s", ls="", ms=3.5),
         Line2D([], [], c="#555555", marker="o", mfc="white", ls="", ms=3.5), Line2D([], [], c="#555555", marker="D", ls="", ms=3.2)]
    l = ["averaging (avg. $-$ single)", "energy only (single at avg. energy $-$ single)", "150 clips", "500 clips"]
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.03), handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0.1, 1, 1))
    fig.savefig(out / "fig_audio.pdf", dpi=300)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    fig_l19(out)
    fig_audio(out)
