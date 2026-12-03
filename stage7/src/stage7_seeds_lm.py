#!/usr/bin/env python3
"""Seed variability and the level-matched control for the mini-project (E1/E3), from existing AudioSR samples.

For every clip of every run, writes a FAD input root with (all gain-matched exactly as stage7_score.py does):
  asr_<r>_s0 .. s7        single samples (seed-to-seed SD of FAD-inf = tolerance T)
  asr_<r>_mean8           8-sample waveform average
  asr_<r>_s0rt, mean8rt   STFT -> iSTFT round trip with gain 1 (no-intervention controls)
  asr_<r>_s0att           s0 with its >=8 kHz band rescaled to mean8's high-band energy (clip by clip)
  asr_<r>_mean8lm         mean8 with its >=8 kHz band rescaled to s0's high-band energy (clip by clip)
  asr_<r>_s0att_glob, mean8lm_glob   same with one set-level gain (sensitivity)
plus ref. Clip-wise gains are clamped to [0.25, 4.0] (amplitude). After writing, every file is read back and the
achieved high-band energy error, the change below 8 kHz, clipping and clamping are recorded in quality.json.

Usage: python stage7_seeds_lm.py --config <stage7 config> --dst <root> --runs g35 [...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft as _istft
from scipy.signal import stft as _stft

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_common import band_gain, clip_items, fit_len, load_config, load_ref, make_input  # noqa: E402

SR, NFFT, HOP, CUT = 48000, 2048, 512, 8000.0
GMIN, GMAX = 0.25, 4.0
HB = np.fft.rfftfreq(NFFT, 1.0 / SR) >= CUT


def stft(x):
    return _stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary="even", padded=True)[2]


def istft(z, n):
    y = _istft(z, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)[1]
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def bands(x):
    z = stft(x)
    p = np.abs(z) ** 2
    return float(p[HB].sum()), float(p[~HB].sum())


def scale_high(x, g):
    z = stft(x)
    z[HB] *= g
    return istft(z, len(x))


def write(d: Path, cid: str, y: np.ndarray, clipped: dict, name: str):
    d.mkdir(parents=True, exist_ok=True)
    if float(np.max(np.abs(y))) > 0.999:
        clipped[name] = clipped.get(name, 0) + 1
    sf.write(d / f"{cid}.flac", np.clip(y, -1, 1), SR, subtype="PCM_24")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    cfg = load_config(a.config, [])
    out = Path(cfg.out_dir)
    dst = Path(a.dst)
    runs = [r for r in cfg.runs if r.name in a.runs]
    items = clip_items(cfg, "eval")
    clipped: dict = {}
    quality: dict = {}
    pending: dict = {r.name: {} for r in runs}  # for the set-level variant
    for ci, it in enumerate(items):
        if all(ci >= r.n_clips for r in runs):
            break
        cid = it["id"]
        ref = load_ref(cfg, "eval", cid)
        n = len(ref)
        x16 = make_input(cfg, ref)
        write(dst / "ref", cid, ref, clipped, "ref")
        for r in runs:
            if ci >= r.n_clips:
                continue
            cdir = out / "audiosr" / r.name / cid
            ys = [fit_len(sf.read(str(cdir / f"s{j}.flac"), dtype="float32")[0], n) for j in range(8)]
            ys = [(y * band_gain(cfg, y, x16)).astype(np.float64) for y in ys]
            m8 = np.mean(ys, axis=0)
            p = f"asr_{r.name}_"
            for j, y in enumerate(ys):
                write(dst / f"{p}s{j}", cid, y, clipped, f"{p}s{j}")
            write(dst / f"{p}mean8", cid, m8, clipped, f"{p}mean8")
            s0rt, m8rt = scale_high(ys[0], 1.0), scale_high(m8, 1.0)
            write(dst / f"{p}s0rt", cid, s0rt, clipped, f"{p}s0rt")
            write(dst / f"{p}mean8rt", cid, m8rt, clipped, f"{p}mean8rt")
            (e0, l0), (e8, l8) = bands(ys[0]), bands(m8)
            q = quality.setdefault(r.name, {"att": [], "lm": [], "clamp_att": 0, "clamp_lm": 0, "lowE": 0})
            if e0 < 1e-6 * (e0 + l0) or e8 < 1e-6 * (e8 + l8):
                q["lowE"] += 1
            g_att = np.sqrt(e8 / e0) if e0 > 0 else 1.0
            g_lm = np.sqrt(e0 / e8) if e8 > 0 else 1.0
            q["clamp_att"] += int(not GMIN <= g_att <= GMAX)
            q["clamp_lm"] += int(not GMIN <= g_lm <= GMAX)
            g_att, g_lm = float(np.clip(g_att, GMIN, GMAX)), float(np.clip(g_lm, GMIN, GMAX))
            att, lm = scale_high(ys[0], g_att), scale_high(m8, g_lm)
            write(dst / f"{p}s0att", cid, att, clipped, f"{p}s0att")
            write(dst / f"{p}mean8lm", cid, lm, clipped, f"{p}mean8lm")
            # read back the written files and measure what the embedding actually sees
            for arm, path, target, low_src in (("att", dst / f"{p}s0att" / f"{cid}.flac", e8, l0),
                                               ("lm", dst / f"{p}mean8lm" / f"{cid}.flac", e0, l8)):
                y_back = sf.read(path, dtype="float64")[0]
                eh, el = bands(y_back)
                q[arm].append({"gain_db": 20 * np.log10(g_att if arm == "att" else g_lm),
                               "hb_err_db": 10 * np.log10(eh / target) if target > 0 and eh > 0 else None,
                               "low_change_db": 10 * np.log10(el / low_src) if low_src > 0 and el > 0 else None})
            pending[r.name][cid] = (e0, e8)
        if (ci + 1) % 50 == 0:
            print(f"clip {ci + 1}", flush=True)
    # set-level variant: one gain per arm and run
    for r in runs:
        p = f"asr_{r.name}_"
        e = np.array(list(pending[r.name].values()))
        g_att_glob, g_lm_glob = float(np.sqrt(e[:, 1].sum() / e[:, 0].sum())), float(np.sqrt(e[:, 0].sum() / e[:, 1].sum()))
        for cid in pending[r.name]:
            y0 = sf.read(dst / f"{p}s0" / f"{cid}.flac", dtype="float64")[0]
            ym = sf.read(dst / f"{p}mean8" / f"{cid}.flac", dtype="float64")[0]
            write(dst / f"{p}s0att_glob", cid, scale_high(y0, g_att_glob), clipped, f"{p}s0att_glob")
            write(dst / f"{p}mean8lm_glob", cid, scale_high(ym, g_lm_glob), clipped, f"{p}mean8lm_glob")
        q = quality[r.name]
        q["glob_gain_db"] = {"att": 20 * np.log10(g_att_glob), "lm": 20 * np.log10(g_lm_glob)}
        for arm in ("att", "lm"):
            v = [x["hb_err_db"] for x in q[arm] if x["hb_err_db"] is not None]
            lc = [x["low_change_db"] for x in q[arm] if x["low_change_db"] is not None]
            g = [x["gain_db"] for x in q[arm]]
            q[f"{arm}_summary"] = {"n": len(q[arm]), "hb_err_db_abs_p50": float(np.median(np.abs(v))),
                                   "hb_err_db_abs_max": float(np.max(np.abs(v))), "n_hb_err_gt_0p1db": int(np.sum(np.abs(v) > 0.1)),
                                   "low_change_db_abs_max": float(np.max(np.abs(lc))), "gain_db_p05_p50_p95": [float(x) for x in np.percentile(g, [5, 50, 95])]}
        print(r.name, json.dumps({k: q[k] for k in q if k.endswith("summary") or k.startswith("clamp") or k in ("lowE", "glob_gain_db")}), flush=True)
    for r in quality:
        for arm in ("att", "lm"):
            quality[r][arm] = [dict(zip(("gain_db", "hb_err_db", "low_change_db"), (x["gain_db"], x["hb_err_db"], x["low_change_db"]))) for x in quality[r][arm]]
    (dst / "quality.json").write_text(json.dumps({"clipped": clipped, "runs": quality}, indent=1))


if __name__ == "__main__":
    main()
