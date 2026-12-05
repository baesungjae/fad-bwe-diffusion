"""FAD-inf averaged over R Monte-Carlo draws with common random numbers, seed SD (tolerance T), the level-matched
control quantities and leave-one-speaker-out (LOSO) jackknife, from cached fadtk embeddings.

Common random numbers: every system of a root has the same clips and frame counts, so draw r uses
np.random.RandomState(seed0 + r) for every system; differences between systems then cancel most of the
resampling noise of the 1/n extrapolation. Systems are loaded one at a time (EnCodec: ~330k x 128 frames).

Usage: python fad_analysis.py <fadin root> <out json> --models clap-laion-audio encodec-emb-48k
         [--runs g10 g20 g35 g50] [--R 50] [--Rj 5] [--workers 12] [--all-systems]
"""
import argparse
import json
import os
from collections import defaultdict
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One BLAS thread per worker, forced (the job runner exports OMP_NUM_THREADS=<threads>; a multithreaded BLAS in the
# parent followed by fork deadlocked the first Table 1 run on 2026-12-02). Workers are spawned, not forked.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
from scipy.stats import t as t_dist  # noqa: E402

import fadinf as F  # noqa: E402

FOLD_ARMS = ("s0", "s0rt", "mean8", "mean8rt", "s0att", "mean8lm", "s0att_glob", "mean8lm_glob", "s0env", "mean8env")


def emb_dir(root, system, model):
    return Path(root) / system / "embeddings" / model


def task(args):
    root, model, system, names, folds, R, Rj, steps, min_n, ref_full, ref_folds = args
    clips = [np.load(emb_dir(root, system, model) / n).astype(np.float32) for n in names]
    full = np.concatenate(clips)
    vals = [F.fad_inf(ref_full, full, steps, min_n, np.random.RandomState(1000 + r))[0] for r in range(R)]
    res = {"fad": F.frechet(*ref_full, *F.stats(full)), "fad_inf_mean": float(np.mean(vals)),
           "fad_inf_mc_sd": float(np.std(vals)), "fad_inf_draws": vals}
    if folds is not None:
        res["loso"] = []
        for k, keep in enumerate(folds):
            ev = np.concatenate([clips[i] for i in keep])
            v = [F.fad_inf(ref_folds[k], ev, steps, min_n, np.random.RandomState(5000 + 100 * k + r))[0] for r in range(Rj)]
            res["loso"].append(float(np.mean(v)))
    return model, system, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--R", type=int, default=50)
    ap.add_argument("--Rj", type=int, default=5)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--all-systems", action="store_true", help="LOSO for every system (Table 1 root)")
    a = ap.parse_args()
    root = Path(a.root)
    systems = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name != "ref" and (p / "embeddings").is_dir())
    out = {"root": str(root), "R": a.R, "Rj": a.Rj, "steps": a.steps, "min_n": a.min_n, "models": {}}
    for model in a.models:
        names = sorted(p.name for p in emb_dir(root, "ref", model).glob("*.npy"))
        spk = defaultdict(list)
        for i, n in enumerate(names):
            spk[n.split("_")[0]].append(i)
        speakers = sorted(spk)
        folds = [[i for s2 in speakers if s2 != s for i in spk[s2]] for s in speakers]
        ref_clips = [np.load(emb_dir(root, "ref", model) / n).astype(np.float32) for n in names]
        ref_full = F.stats(np.concatenate(ref_clips))
        ref_folds = [F.stats(np.concatenate([ref_clips[i] for i in keep])) for keep in folds]
        del ref_clips
        jobs = []
        for s in systems:
            if not emb_dir(root, s, model).is_dir():
                continue
            arm = s.split("_", 2)[-1] if s.startswith("asr_") else s
            use_folds = folds if (a.all_systems or arm in FOLD_ARMS) else None
            jobs.append((root, model, s, names, use_folds, a.R, a.Rj, a.steps, a.min_n, ref_full, ref_folds))
        res = {}
        with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:
            for model_, s, r in ex.map(task, jobs):
                res[s] = r
                print(model_, s, round(r["fad_inf_mean"], 5), "mc_sd", round(r["fad_inf_mc_sd"], 5), flush=True)
        mout = {"speakers": speakers, "systems": res, "runs": {}}
        for run in a.runs:
            p = f"asr_{run}_"
            g = lambda arm: res.get(p + arm)  # noqa: E731
            if g("s0") is None:
                continue
            seeds = [g(f"s{j}")["fad_inf_mean"] for j in range(8) if g(f"s{j}") is not None]
            T = float(np.std(seeds, ddof=1)) if len(seeds) > 1 else None
            q = {"seed_fad_inf": seeds, "T": T}
            def stat(fn):
                full = fn(lambda arm: g(arm)["fad_inf_mean"])
                loso = [fn(lambda arm, k=k: g(arm)["loso"][k]) for k in range(len(speakers))]
                n = len(loso)
                se = float(np.sqrt((n - 1) / n * np.sum((np.array(loso) - np.mean(loso)) ** 2)))
                tq = float(t_dist.ppf(0.975, n - 1))
                return {"value": full, "loso": loso, "jk_se": se, "ci95": [full - 1.96 * se, full + 1.96 * se],
                        "ci95_t": [full - tq * se, full + tq * se],
                        "loso_range": [min(loso), max(loso)], "loso_sign_same": int(sum(np.sign(loso) == np.sign(full)))}
            if True:  # each contrast is computed when both of its arms have speaker-removal estimates
                for key, a1, a0 in (("delta_orig", "mean8", "s0"), ("delta_rt", "mean8rt", "s0rt"),
                                    ("roundtrip_s0", "s0rt", "s0"), ("roundtrip_mean8", "mean8rt", "mean8"),
                                    ("att_effect", "s0att", "s0rt"), ("r_att", "s0att", "mean8rt"), ("r_lm", "mean8lm", "s0rt"),
                                    ("r_att_glob", "s0att_glob", "mean8rt"), ("r_lm_glob", "mean8lm_glob", "s0rt"),
                                    # band-wise control (stage7_envelope.py, post-hoc)
                                    ("env_att_effect", "s0env", "s0rt"), ("r_env_att", "s0env", "mean8rt"),
                                    ("r_env_lm", "mean8env", "s0rt")):
                    if g(a1) is not None and g(a0) is not None and g(a1).get("loso") and g(a0).get("loso"):
                        q[key] = stat(lambda v, a1=a1, a0=a0: v(a1) - v(a0))
            mout["runs"][run] = q
            print(run, json.dumps({k: (v["value"] if isinstance(v, dict) else v) for k, v in q.items() if k != "seed_fad_inf"}), flush=True)
        out["models"][model] = mout
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
