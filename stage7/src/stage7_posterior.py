#!/usr/bin/env python3
"""RI-039 stage 7 (e): posterior-calibration check of the K AudioSR samples per clip (CPU, numpy only).

For samples s_1..s_K of p(x|y) with mean mu(y):  E||s - x||^2 = E||mu - x||^2 + tr Cov(x|y), and for a true posterior
E_x||mu - x||^2 = E tr Cov, so the sample error is twice the posterior-mean error.  Per clip (after the same
observed-band gain as scoring, then a linear band projection P) we compute
  mse_s   = mean_j ||P(s_j - x)||^2            (single-sample error)
  v       = 1/(K-1) sum_j ||P(s_j - m_K)||^2   (unbiased sample spread, trace of covariance)
  mse_mN  = ||P(m_N - x)||^2 for N in cfg.means (mean of the first N samples)
  mse_mu  = mse_mK - v/K                        (unbiased estimate of the posterior-mean error)
calibration = v / mse_mu (1 = calibrated, <1 = over-confident / too similar samples, >1 = over-dispersed).
Writes runs/stage7_dp/posterior.json and posterior_clips.jsonl.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_common import (band_gain, cfg_dict, clip_items, finish, fit_len, load_config, load_ref, make_input,  # noqa: E402
                           write_inputs, write_json_atomic, write_progress)

BANDS = {"full": (0.0, None), "low_0_8k": (0.0, 8000.0), "high_8k_up": (8000.0, None), "high_8_12k": (8000.0, 12000.0),
         "high_12k_up": (12000.0, None)}


def project(y: np.ndarray, sr: int, lo: float, hi: float | None) -> np.ndarray:
    """Exact linear band projection by an rfft mask (keeps the identity above exact)."""
    Y = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1.0 / sr)
    mask = (f >= lo) & (f < (hi if hi is not None else np.inf))
    return np.fft.irfft(Y * mask, n=len(y))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--completion", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    write_json_atomic(out / "RESOLVED-CONFIG-posterior.json", cfg_dict(cfg))
    write_inputs(out, "posterior", [Path(args.config), Path(__file__)], {"overrides": args.set})
    items = clip_items(cfg, "eval")
    rows = []
    t0 = time.perf_counter()
    for r in cfg.runs:
        K = r.samples
        Ns = sorted({1, *[m for m in cfg.means if 1 < m <= K]})
        for ci, it in enumerate(items[: r.n_clips]):
            x = load_ref(cfg, "eval", it["id"]).astype(np.float64)
            x16 = make_input(cfg, x.astype(np.float32))
            n = len(x)
            cdir = out / "audiosr" / r.name / it["id"]
            ys = [fit_len(sf.read(str(cdir / f"s{j}.flac"), dtype="float32")[0], n) for j in range(K)]
            ys = [(y * band_gain(cfg, y, x16)).astype(np.float64) for y in ys]
            row = {"clip": it["id"], "speaker": it["speaker"], "run": r.name, "bands": {}}
            for b, (lo, hi) in BANDS.items():
                px = project(x, cfg.out_sr, lo, hi)
                ps = np.stack([project(y, cfg.out_sr, lo, hi) for y in ys])
                e = ps - px
                mse_s = float(np.mean(np.sum(e**2, axis=1)))
                mK = ps.mean(axis=0)
                v = float(np.sum((ps - mK) ** 2) / (K - 1))
                mse_mN = {str(N): float(np.sum((ps[:N].mean(axis=0) - px) ** 2)) for N in Ns}
                row["bands"][b] = {"ref_energy": float(np.sum(px**2)), "mse_s": mse_s, "v": v, "mse_mN": mse_mN,
                                   "mse_mu": mse_mN[str(K)] - v / K,
                                   "out_energy": float(np.mean(np.sum(ps**2, axis=1))),  # mean_j ||P s_j||^2
                                   "cross": float(np.mean(ps @ px))}  # mean_j <P s_j, P x>
            rows.append(row)
            write_progress(ci + 1, min(r.n_clips, len(items)), f"calibration check {r.name} {ci + 1} ({(time.perf_counter() - t0) / (ci + 1):.2f}s/clip)", "clips")
    with open(out / "posterior_clips.jsonl", "w", encoding="utf-8") as fo:
        for row in rows:
            fo.write(json.dumps(row) + "\n")
    summ: dict = {"note": "RI-039 stage 7 posterior calibration (v / mse_mu = 1 when calibrated)", "runs": {}}
    for r in cfg.runs:
        rr = [x for x in rows if x["run"] == r.name]
        K = r.samples
        bs = {}
        for b in BANDS:
            agg = {k: float(np.sum([x["bands"][b][k] for x in rr])) for k in ("ref_energy", "mse_s", "v", "mse_mu", "out_energy", "cross")}
            mN = {N: float(np.sum([x["bands"][b]["mse_mN"][N] for x in rr])) for N in rr[0]["bands"][b]["mse_mN"]}
            cal = [x["bands"][b]["v"] / x["bands"][b]["mse_mu"] for x in rr if x["bands"][b]["mse_mu"] > 0]
            db = lambda e: float(10 * np.log10(agg["ref_energy"] / e)) if e > 0 else None  # noqa: E731
            bs[b] = {**agg, "calibration_v_over_mse_mu": agg["v"] / agg["mse_mu"] if agg["mse_mu"] > 0 else None,
                     # level of the generated band relative to the reference, and how much of it follows the truth
                     "energy_ratio_db": float(10 * np.log10(agg["out_energy"] / agg["ref_energy"])) if agg["out_energy"] > 0 else None,
                     "corr_sample_ref": agg["cross"] / float(np.sqrt(agg["out_energy"] * agg["ref_energy"])) if agg["out_energy"] > 0 else None,
                     # between-sample correlation: 1 - spread / energy (1 = identical samples, 0 = independent)
                     "corr_between_samples": 1.0 - agg["v"] / agg["out_energy"] if agg["out_energy"] > 0 else None,
                     "ratio_mse_s_over_mse_mu": agg["mse_s"] / agg["mse_mu"] if agg["mse_mu"] > 0 else None,
                     "calibration_per_clip_median": float(np.median(cal)) if cal else None,
                     "calibration_per_clip_iqr": [float(np.percentile(cal, 25)), float(np.percentile(cal, 75))] if cal else None,
                     "snr_db": {"sample": db(agg["mse_s"]), "posterior_mean_est": db(agg["mse_mu"]),
                                **{f"mean{N}": db(e) for N, e in mN.items()}},
                     "mse_mN_observed": mN,
                     "mse_mN_predicted": {N: agg["mse_mu"] + agg["v"] / int(N) for N in mN}}
        summ["runs"][r.name] = {"K": K, "n_clips": len(rr), "bands": bs}
    write_json_atomic(out / "posterior.json", summ)
    print(json.dumps({f"{r.name}/{b}": {k: summ["runs"][r.name]["bands"][b][k] for k in ("calibration_v_over_mse_mu", "energy_ratio_db",
                                                                                        "corr_sample_ref", "corr_between_samples", "snr_db")}
                      for r in cfg.runs for b in BANDS}, indent=1), flush=True)
    if args.completion:
        write_json_atomic(Path(args.completion), {"status": "complete", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    finish(0)


if __name__ == "__main__":
    main()
