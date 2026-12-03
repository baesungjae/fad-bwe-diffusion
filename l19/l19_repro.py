"""Track E reproduction of Lecture 19.

Fig. 1: FID between two sets drawn from the SAME 64-d standard Gaussian, as a function of the set size m
        (slide: 22 at m=100, 2.3 at 1000, 0.4 at 5000). Also KID (unbiased MMD^2, cubic polynomial kernel),
        the closed-form bias d(d+1)/(2m) + 2d/m, and FID_inf from a linear fit in 1/m.
Fig. 3: real = 4-mode 2-D Gaussian mixture; model A drops one mode, model B is one broad Gaussian
        ("blurred"). Slide: A FID 0.93, P 0.98, R 0.71; B FID 0.92, P 0.39, R 0.99 (2000 samples, k=3).
        The slide gives no parameters: the mode spacing c is set so that FID_A = 0.93 and the width of B so
        that FID_B = 0.92 in closed form; precision/recall (Kynkaanniemi et al. 2019) are then measured.

Usage: python l19_repro.py --out results.json --fig fig_l19.pdf
"""

import argparse
import json

import numpy as np
from scipy import linalg
from scipy.spatial import cKDTree


def fid_from_stats(m1, s1, m2, s2):
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = covmean.real
    return float(((m1 - m2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def fid(x, y):
    return fid_from_stats(x.mean(0), np.cov(x, rowvar=False), y.mean(0), np.cov(y, rowvar=False))


def kid(x, y):
    """Unbiased MMD^2 with k(a,b) = (a.b/d + 1)^3 (KID, Binkowski et al. 2018)."""
    d = x.shape[1]
    kxx = (x @ x.T / d + 1) ** 3
    kyy = (y @ y.T / d + 1) ** 3
    kxy = (x @ y.T / d + 1) ** 3
    m, n = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
                 - 2 * kxy.mean())


def precision_recall(real, gen, k=3):
    def radii(z):
        dist, _ = cKDTree(z).query(z, k=k + 1)
        return dist[:, k]  # k-th neighbour, excluding the point itself

    def inside(manifold, r, q):
        tree = cKDTree(manifold)
        rmax = r.max()
        hits = tree.query_ball_point(q, rmax)
        return np.array([any(np.linalg.norm(q[i] - manifold[j]) <= r[j] for j in h) for i, h in enumerate(hits)])

    p = inside(real, radii(real), gen).mean()
    rc = inside(gen, radii(gen), real).mean()
    return float(p), float(rc)


def fig1(seeds, d=64, ms=(100, 200, 500, 1000, 2000, 5000)):
    rows = []
    for s in seeds:
        rng = np.random.default_rng(s)
        for m in ms:
            x, y = rng.standard_normal((m, d)), rng.standard_normal((m, d))
            rows.append({"seed": s, "m": m, "fid": fid(x, y), "kid": kid(x, y) if m <= 2000 else None,
                         "fid_formula": d * (d + 1) / (2 * m) + 2 * d / m})
    # FID_inf: per seed, linear fit of FID against 1/m, intercept
    inf = []
    for s in seeds:
        r = [q for q in rows if q["seed"] == s]
        a, b = np.polyfit([1 / q["m"] for q in r], [q["fid"] for q in r], 1)
        inf.append(float(b))
    return rows, inf


def mixture(rng, n, centers, s):
    k = rng.integers(len(centers), size=n)
    return np.asarray(centers)[k] + s * rng.standard_normal((n, 2))


def mix_stats(centers, s):
    c = np.asarray(centers, float)
    mu = c.mean(0)
    cov = (c - mu).T @ (c - mu) / len(c) + s**2 * np.eye(2)
    return mu, cov


def fig3(seeds, n=2000, k=3, ratio=0.22, fid_a=0.93, fid_b=0.92):
    unit = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]], float)
    # closed-form FIDs scale with c^2 at fixed s/c: pick c so that FID(real, A) = fid_a
    mr, sr = mix_stats(unit, ratio)
    ma, sa = mix_stats(unit[:3], ratio)
    c = float(np.sqrt(fid_a / fid_from_stats(mr, sr, ma, sa)))
    s = ratio * c
    sig_r = float(np.sqrt(c**2 + s**2))
    sig_b = sig_r + float(np.sqrt(fid_b / 2))  # isotropic B: FID = 2 (sig_b - sig_r)^2
    out = {"c": c, "s": s, "sigma_B": sig_b, "rows": []}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        real = mixture(rng, n, c * unit, s)
        a = mixture(rng, n, c * unit[:3], s)
        b = sig_b * rng.standard_normal((n, 2))
        pa, ra = precision_recall(real, a, k)
        pb, rb = precision_recall(real, b, k)
        out["rows"].append({"seed": seed, "fid_A": fid(real, a), "P_A": pa, "R_A": ra,
                            "fid_B": fid(real, b), "P_B": pb, "R_B": rb})
    return out, (real, a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--ratio", type=float, default=0.22, help="mode std / half spacing (read off L19 Fig. 3)")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--fig", default=None)
    a = ap.parse_args()
    rows, inf = fig1(a.seeds)
    f3, pts = fig3(a.seeds, ratio=a.ratio)
    res = {"fig1": rows, "fig1_fid_inf": inf, "fig3": f3}
    json.dump(res, open(a.out, "w"), indent=1)
    for m in sorted({r["m"] for r in rows}):
        v = [r["fid"] for r in rows if r["m"] == m]
        kv = [r["kid"] for r in rows if r["m"] == m and r["kid"] is not None]
        print(f"m={m:5d} FID {np.mean(v):6.2f}±{np.std(v, ddof=1):.2f}  formula {rows[[r['m'] for r in rows].index(m)]['fid_formula']:6.2f}"
              + (f"  KID {np.mean(kv):+.4f}±{np.std(kv, ddof=1):.4f}" if kv else ""))
    print(f"FID_inf {np.mean(inf):+.3f}±{np.std(inf, ddof=1):.3f}")
    r3 = f3["rows"]
    for key in ["fid_A", "P_A", "R_A", "fid_B", "P_B", "R_B"]:
        v = [r[key] for r in r3]
        print(f"{key} {np.mean(v):.3f}±{np.std(v, ddof=1):.3f}")
    print({k: round(v, 3) for k, v in f3.items() if k != "rows"})


if __name__ == "__main__":
    main()
