"""Spread-skill ratio (summed across-sample variance / summed K-corrected squared error of the model mean, as in
stage7_posterior.py) per run and band, with a leave-one-speaker-out jackknife interval (t quantile, speakers - 1 df).
Usage: python report/spread_skill_jk.py <posterior_clips.jsonl> <out json> [--band high_8k_up]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clips")
    ap.add_argument("out")
    ap.add_argument("--band", default="high_8k_up")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.clips, encoding="utf-8")]
    res = {"band": a.band, "runs": {}}
    by_run = defaultdict(list)
    for r in rows:
        by_run[r["run"]].append(r)
    for g, rr in by_run.items():
        v = np.array([r["bands"][a.band]["v"] for r in rr])
        m = np.array([r["bands"][a.band]["mse_mu"] for r in rr])
        spk = np.array([r["speaker"] for r in rr])
        full = float(v.sum() / m.sum())
        sp = sorted(set(spk))
        loso = np.array([v[spk != k].sum() / m[spk != k].sum() for k in sp])
        n = len(sp)
        se = float(np.sqrt((n - 1) / n * np.sum((loso - loso.mean()) ** 2)))
        q = float(stats.t.ppf(0.975, n - 1))
        res["runs"][g] = {"n_clips": len(rr), "ratio": full, "jk_se": se, "ci95": [full - q * se, full + q * se], "n_speakers": n}
        print(g, res["runs"][g], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
