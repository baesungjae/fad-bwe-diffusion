#!/usr/bin/env python3
"""Band-wise level-matched control (post-hoc robustness check of Result 3), from existing AudioSR samples.

The original control rescales the whole >=8 kHz band with one gain per clip, so it matches the high-band energy but
not the shape of the high-band spectrum. Here each clip gets one gain per 1 kHz band (16 bands, 8-24 kHz), so the
time-averaged high-band envelope of the single sample matches that of the 8-sample average (and conversely):
  asr_<r>_s0env      s0 with each 1 kHz band above 8 kHz rescaled to mean8's energy in that band
  asr_<r>_mean8env   mean8 with each band rescaled to s0's energy in that band
It also writes asr_<r>_s0, mean8, s0rt, mean8rt (and ref) into the same root, so that every comparison in the
analysis uses the same clips, reference, resampling draws and speaker folds. Band gains are clamped to [0.1, 10]
(amplitude). Every written file is read back; the per-band energy error, the change below 8 kHz, clamps and
peaks above 0.999 are recorded in quality_env.json.

Usage: python stage7_envelope.py --config <stage7 config> --dst <root> --runs g35 g50
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_common import band_gain, clip_items, fit_len, load_config, load_ref, make_input  # noqa: E402
from stage7_seeds_lm import CUT, NFFT, SR, istft, scale_high, stft, write  # noqa: E402

GMIN, GMAX = 0.1, 10.0
FREQ = np.fft.rfftfreq(NFFT, 1.0 / SR)
HB = FREQ >= CUT
BAND = np.minimum(((FREQ - CUT) // 1000).astype(int), 15)  # 0..15 for bins >= 8 kHz (Nyquist bin joins band 15)
NB = 16


def band_energy(x):
    p = np.abs(stft(x)) ** 2
    e = np.array([p[HB & (BAND == b)].sum() for b in range(NB)])
    return e, float(p[~HB].sum())


def scale_bands(x, g):
    z = stft(x)
    for b in range(NB):
        z[HB & (BAND == b)] *= g[b]
    return istft(z, len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--max-clips", type=int, default=None, help="smoke test")
    a = ap.parse_args()
    cfg = load_config(a.config, [])
    out, dst = Path(cfg.out_dir), Path(a.dst)
    runs = [r for r in cfg.runs if r.name in a.runs]
    items = clip_items(cfg, "eval")
    clipped: dict = {}
    quality: dict = {r.name: {"env_att": [], "env_lm": [], "clamped_bands": 0} for r in runs}
    for ci, it in enumerate(items):
        if all(ci >= r.n_clips for r in runs) or (a.max_clips is not None and ci >= a.max_clips):
            break
        cid = it["id"]
        ref = load_ref(cfg, "eval", cid)
        n = len(ref)
        x16 = make_input(cfg, ref)
        if not (dst / "ref" / f"{cid}.flac").exists():
            write(dst / "ref", cid, ref, clipped, "ref")
        for r in runs:
            if ci >= r.n_clips:
                continue
            cdir = out / "audiosr" / r.name / cid
            ys = [fit_len(sf.read(str(cdir / f"s{j}.flac"), dtype="float32")[0], n) for j in range(8)]
            ys = [(y * band_gain(cfg, y, x16)).astype(np.float64) for y in ys]
            s0, m8 = ys[0], np.mean(ys, axis=0)
            p = f"asr_{r.name}_"
            for name, y in (("s0", s0), ("mean8", m8), ("s0rt", scale_high(s0, 1.0)), ("mean8rt", scale_high(m8, 1.0))):
                if not (dst / f"{p}{name}" / f"{cid}.flac").exists():  # identical to the files of stage7_seeds_lm.py
                    write(dst / f"{p}{name}", cid, y, clipped, f"{p}{name}")
            (e0, l0), (e8, l8) = band_energy(s0), band_energy(m8)
            with np.errstate(divide="ignore", invalid="ignore"):
                g_att = np.where(e0 > 0, np.sqrt(e8 / e0), 1.0)
                g_lm = np.where(e8 > 0, np.sqrt(e0 / e8), 1.0)
            q = quality[r.name]
            q["clamped_bands"] += int(np.sum((g_att < GMIN) | (g_att > GMAX)) + np.sum((g_lm < GMIN) | (g_lm > GMAX)))
            g_att, g_lm = np.clip(g_att, GMIN, GMAX), np.clip(g_lm, GMIN, GMAX)
            write(dst / f"{p}s0env", cid, scale_bands(s0, g_att), clipped, f"{p}s0env")
            write(dst / f"{p}mean8env", cid, scale_bands(m8, g_lm), clipped, f"{p}mean8env")
            for arm, name, target, low_src in (("env_att", "s0env", e8, l0), ("env_lm", "mean8env", e0, l8)):
                eb, el = band_energy(sf.read(dst / f"{p}{name}" / f"{cid}.flac", dtype="float64")[0])
                ok = (target > 0) & (eb > 0)
                q[arm].append({"band_err_db_abs_max": float(np.max(np.abs(10 * np.log10(eb[ok] / target[ok])))) if ok.any() else None,
                               "hb_err_db": float(10 * np.log10(eb.sum() / target.sum())) if target.sum() > 0 else None,
                               "low_change_db": float(10 * np.log10(el / low_src)) if low_src > 0 and el > 0 else None})
        if (ci + 1) % 50 == 0:
            print(f"clip {ci + 1}", flush=True)
    summary = {}
    for r, q in quality.items():
        summary[r] = {"clamped_bands": q["clamped_bands"]}
        for arm in ("env_att", "env_lm"):
            be = [x["band_err_db_abs_max"] for x in q[arm] if x["band_err_db_abs_max"] is not None]
            he = [x["hb_err_db"] for x in q[arm] if x["hb_err_db"] is not None]
            lc = [x["low_change_db"] for x in q[arm] if x["low_change_db"] is not None]
            summary[r][arm] = {"n": len(q[arm]), "band_err_db_abs_p50": float(np.median(be)), "band_err_db_abs_p95": float(np.percentile(be, 95)),
                               "hb_err_db_abs_max": float(np.max(np.abs(he))), "low_change_db_abs_max": float(np.max(np.abs(lc)))}
        print(r, json.dumps(summary[r]), flush=True)
    (dst / "quality_env.json").write_text(json.dumps({"clipped": clipped, "summary": summary, "runs": quality}, indent=1))


if __name__ == "__main__":
    main()
