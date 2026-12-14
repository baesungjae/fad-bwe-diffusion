"""FAD-inf of the add-back arms (plan and predictions: report/PLAN_addback.md), with the mean/covariance split.

Same estimator, random states and paired leave-one-speaker-out t intervals as fad_split.py, so the single-sample and
average values reproduce report/fad_split.json. Contrasts are arm minus average and arm minus single (negative = lower
FAD-inf than the comparison).

Usage: python addback.py <add-back root> <out json> --models clap-laion-audio encodec-emb-48k --runs g35 g50
         [--R 50] [--Rj 5] [--workers 12]
"""
import argparse
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import fad_split as S  # sets single-threaded BLAS before numpy is used
import fadinf as F

ARMS = ("s0", "a75", "a50", "a25", "mean8", "pn", "pnh")
ALPHA = {"mean8": 0.0, "a25": 0.25, "a50": 0.5, "a75": 0.75, "s0": 1.0}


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
    out = {"root": str(a.root), "R": a.R, "Rj": a.Rj, "models": {}}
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
        systems = [f"asr_{r}_{arm}" for r in a.runs for arm in ARMS if (root / f"asr_{r}_{arm}").is_dir()]
        jobs = [(root, model, s, names, folds, a.R, a.Rj, a.steps, a.min_n, ref_full, ref_folds) for s in systems]
        res = {}
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for _, s, r in ex.map(S.task, jobs):
                res[s] = r
                print(model, s, {k: round(v, 5) for k, v in r["full"].items()}, flush=True)
        runs = {}
        nk = len(speakers)
        for run in a.runs:
            g = lambda arm: res[f"asr_{run}_{arm}"]  # noqa: E731
            q = {"fad": {arm: g(arm)["full"]["fad"] for arm in ARMS if f"asr_{run}_{arm}" in res}}
            curve = {ALPHA[arm]: g(arm)["full"]["fad"] for arm in ALPHA}
            q["argmin_alpha"] = min(curve, key=curve.get)
            for arm in [x for x in ARMS if f"asr_{run}_{x}" in res]:
                for base in ("mean8", "s0"):
                    if arm == base:
                        continue
                    for t in ("fad", "mean", "cov"):
                        q[f"{arm}-{base}_{t}"] = S.jk(g(arm)["full"][t] - g(base)["full"][t],
                                                     [g(arm)["loso"][k][t] - g(base)["loso"][k][t] for k in range(nk)])
            runs[run] = q
            print(run, "argmin alpha", q["argmin_alpha"], {k: round(v["value"], 5) for k, v in q.items()
                                                           if k.endswith("_fad") and isinstance(v, dict)}, flush=True)
        out["models"][model] = {"speakers": speakers, "systems": res, "runs": runs}
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
