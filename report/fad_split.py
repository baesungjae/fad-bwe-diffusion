"""Split FAD-inf into its mean term and covariance term, and the averaging effect into the two (plan and predictions:
report/PLAN_settings_split.md).

FAD = M + C with M = |mu_s - mu_r|^2 and C = tr(S_s) + tr(S_r) - 2 tr((S_s S_r)^1/2). For each random subset size n of
the FAD-inf extrapolation (fadinf.fad_inf: 10 sizes, frames drawn with replacement, linear fit in 1/n) we compute M and
C on the same subset and extrapolate each with the same fit, so M_inf + C_inf = FAD_inf exactly. The 1/n fit also
removes the finite-sample bias of M (tr(S_s)/n). Spread tr(S_s) is reported as a descriptive extra.
Draws use the same random states as fad_analysis.py (common random numbers across systems); intervals are paired
leave-one-speaker-out jackknife intervals with the t quantile (20 speakers: t_19).

Usage: python fad_split.py <fadin root> <out json> --models clap-laion-audio encodec-emb-48k --runs g35 g50
         [--R 50] [--Rj 5] [--workers 12]
"""
import argparse
import json
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
from scipy import linalg  # noqa: E402
from scipy.stats import t as t_dist  # noqa: E402

import fadinf as F  # noqa: E402

TERMS = ("fad", "mean", "cov", "spread")


def split(ref_stats, ev):
    mu_r, cov_r = ref_stats
    mu_s, cov_s = F.stats(ev)
    d, v = linalg.eig(cov_s.dot(cov_r))
    covmean = ((v * np.emath.sqrt(d)) @ linalg.inv(v)).real
    m = float((mu_s - mu_r).dot(mu_s - mu_r))
    c = float(np.trace(cov_s) + np.trace(cov_r) - 2 * np.trace(covmean))
    return {"fad": m + c, "mean": m, "cov": c, "spread": float(np.trace(cov_s))}


def split_inf(ref_stats, ev, steps, min_n, rng):
    ns = [int(n) for n in np.linspace(min_n, len(ev), steps)]  # same draws as fadinf.fad_inf
    rows = []
    for n in ns:
        idx = rng.choice(ev.shape[0], size=n, replace=True)
        rows.append(split(ref_stats, ev[idx]))
    xs = 1 / np.array(ns)
    return {k: float(np.polyfit(xs, np.array([r[k] for r in rows]), 1)[1]) for k in TERMS}


def task(args):
    root, model, system, names, folds, R, Rj, steps, min_n, ref_full, ref_folds = args
    clips = [np.load(Path(root) / system / "embeddings" / model / n).astype(np.float32) for n in names]
    full = np.concatenate(clips)
    draws = [split_inf(ref_full, full, steps, min_n, np.random.RandomState(1000 + r)) for r in range(R)]
    res = {"full": {k: float(np.mean([d[k] for d in draws])) for k in TERMS}, "loso": []}
    for k, keep in enumerate(folds):
        ev = np.concatenate([clips[i] for i in keep])
        dr = [split_inf(ref_folds[k], ev, steps, min_n, np.random.RandomState(5000 + 100 * k + r)) for r in range(Rj)]
        res["loso"].append({t: float(np.mean([d[t] for d in dr])) for t in TERMS})
    return model, system, res


def jk(full, loso):
    n = len(loso)
    se = float(np.sqrt((n - 1) / n * np.sum((np.array(loso) - np.mean(loso)) ** 2)))
    tq = float(t_dist.ppf(0.975, n - 1))
    return {"value": full, "jk_se": se, "ci95_t": [full - tq * se, full + tq * se]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--Rj", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    root = Path(a.root)
    out = {"root": str(root), "R": a.R, "Rj": a.Rj, "models": {}}
    for model in a.models:
        names = sorted(p.name for p in (root / "ref" / "embeddings" / model).glob("*.npy"))
        spk = defaultdict(list)
        for i, n in enumerate(names):
            spk[n.split("_")[0]].append(i)
        speakers = sorted(spk)
        folds = [[i for s2 in speakers if s2 != s for i in spk[s2]] for s in speakers]
        ref_clips = [np.load(root / "ref" / "embeddings" / model / n).astype(np.float32) for n in names]
        ref_full = F.stats(np.concatenate(ref_clips))
        ref_folds = [F.stats(np.concatenate([ref_clips[i] for i in keep])) for keep in folds]
        del ref_clips
        systems = [f"asr_{r}_{arm}" for r in a.runs for arm in ("s0", "mean8")]
        jobs = [(root, model, s, names, folds, a.R, a.Rj, a.steps, a.min_n, ref_full, ref_folds) for s in systems]
        res = {}
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for _, s, r in ex.map(task, jobs):
                res[s] = r
                print(model, s, {k: round(v, 5) for k, v in r["full"].items()}, flush=True)
        runs = {}
        for run in a.runs:
            s0, m8 = res[f"asr_{run}_s0"], res[f"asr_{run}_mean8"]
            runs[run] = {"single": s0["full"], "average": m8["full"]}
            for t in TERMS:  # averaging effect on each term: average minus single (negative favours the average)
                runs[run][f"delta_{t}"] = jk(m8["full"][t] - s0["full"][t],
                                             [m8["loso"][k][t] - s0["loso"][k][t] for k in range(len(speakers))])
            print(run, {t: round(runs[run][f"delta_{t}"]["value"], 5) for t in TERMS}, flush=True)
        out["models"][model] = {"speakers": speakers, "systems": res, "runs": runs}
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
