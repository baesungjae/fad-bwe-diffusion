"""Sample-size curve on AudioSR outputs (extra check of the Lecture 19 Fig. 1 reproduction).

For m clips drawn without replacement (20 draws per m; the reference uses the same m clips), FAD between two
independent single-sample sets of the same clips (samples 0 and 1) and FAD between sample 0 and the reference,
with a least-squares fit FAD = a + b/m. Spread across draws is subsampling variation within one data set.
Usage: python m_curve.py <stage7_dp fadin root with embeddings> <out json> [--model clap-laion-audio]
"""
import argparse
import json
from pathlib import Path

import numpy as np

import fadinf as F

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--model", default="clap-laion-audio")
a = ap.parse_args()
d = lambda s: Path(a.root) / s / "embeddings" / a.model  # noqa: E731
names = sorted(p.name for p in d("asr_g35_s0").glob("*.npy"))
S0, S1, REF = (F.load_set(d(s), names) for s in ("asr_g35_s0", "asr_g35_s1", "ref"))
cat = lambda xs, idx: np.concatenate([xs[i] for i in idx]).astype(np.float64)  # noqa: E731
rng = np.random.default_rng(20261202)
rows = []
for m in (50, 100, 150, 200, 300, 400, 500):
    reps = 20 if m < len(names) else 1
    gg, gr = [], []
    for _ in range(reps):
        idx = np.sort(rng.choice(len(names), m, replace=False)) if m < len(names) else np.arange(len(names))
        gg.append(F.fad(cat(S0, idx), cat(S1, idx)))
        gr.append(F.fad(cat(REF, idx), cat(S0, idx)))
    rows.append({"m": m, "gen_gen": [float(np.mean(gg)), float(np.std(gg))], "gen_ref": [float(np.mean(gr)), float(np.std(gr))]})
    print(rows[-1], flush=True)
fit = {}
for key in ("gen_gen", "gen_ref"):
    x = np.array([1 / r["m"] for r in rows]); y = np.array([r[key][0] for r in rows])
    b, c = np.polyfit(x, y, 1)
    fit[key] = {"intercept": float(c), "slope": float(b), "resid_max": float(np.max(np.abs(y - (b * x + c))))}
print(fit)
Path(a.out).write_text(json.dumps({"model": a.model, "rows": rows, "fit": fit}, indent=1))
