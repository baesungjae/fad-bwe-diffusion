#!/usr/bin/env python3
"""Add-back control for the averaging effect (plan and predictions: report/PLAN_addback.md).

From an existing FAD input root that holds gain-matched sample 0 (asr_<r>_s0) and the 8-sample waveform average
(asr_<r>_mean8) per clip, writes into a new root, per run r:
  asr_<r>_a25, a50, a75   y = mean8 + alpha * (s0 - mean8), alpha = 0.25, 0.5, 0.75 (alpha 0 = average, 1 = single)
  asr_<r>_pn              y = mean8 + n, where n has the STFT magnitude of d = s0 - mean8 and uniformly random phase,
                          rescaled clip by clip to the energy of d (same amount of sample-specific energy, new content)
  asr_<r>_pnh             (--hb-only, post hoc) y = mean8 + d below 8 kHz + n above 8 kHz: only the bins >= 8 kHz of d
                          get random phase, rescaled to the energy of d above 8 kHz
and links ref, asr_<r>_s0 and asr_<r>_mean8 (with their cached embeddings) from the source root.
Phases use np.random.default_rng(seed + clip index). Every written file is read back; the energy of what was added
(relative to d, total and above 8 kHz) and clipping are recorded in quality.json.

Usage: python stage7_addback.py --src <fadin root> --dst <new root> --runs g35 g50 [--alphas 0.25 0.5 0.75] [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import istft as _istft
from scipy.signal import stft as _stft

SR, NFFT, HOP, CUT = 48000, 2048, 512, 8000.0
HB = np.fft.rfftfreq(NFFT, 1.0 / SR) >= CUT


def stft(x):
    return _stft(x, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary="even", padded=True)[2]


def istft(z, n):
    y = _istft(z, fs=SR, nperseg=NFFT, noverlap=NFFT - HOP, boundary=True)[1]
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def hb_energy(x):
    return float((np.abs(stft(x)[HB]) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.25, 0.5, 0.75])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hb-only", action="store_true", help="write only the pnh arm (post-hoc follow-up)")
    a = ap.parse_args()
    src, dst = Path(a.src).resolve(), Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    links = ["ref"] + [f"asr_{r}_{arm}" for r in a.runs for arm in ("s0", "mean8")]
    for s in links:
        if not (dst / s).exists():
            os.symlink(src / s, dst / s)
    names = sorted(p.name for p in (src / "ref").glob("*.flac"))
    quality = {"clipped": {}, "runs": {}}
    for r in a.runs:
        q = quality["runs"].setdefault(r, {"pn_energy_ratio": [], "pn_hb_energy_ratio": [], "d_hb_share": [],
                                           "pnh_hb_energy_ratio": []})
        for i, n in enumerate(names):
            s0 = sf.read(src / f"asr_{r}_s0" / n, dtype="float64")[0]
            m8 = sf.read(src / f"asr_{r}_mean8" / n, dtype="float64")[0]
            d = s0 - m8
            z = stft(d)
            rng = np.random.default_rng(a.seed + i)
            if a.hb_only:
                hb = istft(np.where(HB[:, None], np.abs(z) * np.exp(1j * rng.uniform(0, 2 * np.pi, z.shape)), 0), len(d))
                d_hb = istft(np.where(HB[:, None], z, 0), len(d))
                d_lb = istft(np.where(HB[:, None], 0, z), len(d))
                e_t, e_n = float(d_hb @ d_hb), float(hb @ hb)
                y = m8 + d_lb + hb * (np.sqrt(e_t / e_n) if e_n > 0 else 1.0)
                out = dst / f"asr_{r}_pnh"
                out.mkdir(exist_ok=True)
                if float(np.max(np.abs(y))) > 0.999:
                    quality["clipped"][f"asr_{r}_pnh"] = quality["clipped"].get(f"asr_{r}_pnh", 0) + 1
                sf.write(out / n, np.clip(y, -1, 1), SR, subtype="PCM_24")
                added = sf.read(out / n, dtype="float64")[0] - m8 - d_lb
                q["pnh_hb_energy_ratio"].append(hb_energy(added) / hb_energy(d_hb) if e_t > 0 else None)
                continue
            arms = {f"a{int(round(al * 100))}": m8 + al * d for al in a.alphas}
            noise = istft(np.abs(z) * np.exp(1j * rng.uniform(0, 2 * np.pi, z.shape)), len(d))
            ed, en = float(d @ d), float(noise @ noise)
            noise *= np.sqrt(ed / en) if en > 0 else 1.0
            arms["pn"] = m8 + noise
            for arm, y in arms.items():
                out = dst / f"asr_{r}_{arm}"
                out.mkdir(exist_ok=True)
                key = f"asr_{r}_{arm}"
                if float(np.max(np.abs(y))) > 0.999:
                    quality["clipped"][key] = quality["clipped"].get(key, 0) + 1
                sf.write(out / n, np.clip(y, -1, 1), SR, subtype="PCM_24")
            added = sf.read(dst / f"asr_{r}_pn" / n, dtype="float64")[0] - m8  # what the embedding sees, after quantisation
            ehd = hb_energy(d)
            q["pn_energy_ratio"].append(float(added @ added) / ed if ed > 0 else None)
            q["pn_hb_energy_ratio"].append(hb_energy(added) / ehd if ehd > 0 else None)
            q["d_hb_share"].append(ehd / float((np.abs(z) ** 2).sum()) if ed > 0 else None)
            if (i + 1) % 100 == 0:
                print(r, i + 1, flush=True)
        for k in ("pn_energy_ratio", "pn_hb_energy_ratio", "d_hb_share", "pnh_hb_energy_ratio"):
            v = np.array([x for x in q[k] if x is not None])
            if not len(v):
                continue
            q[f"{k}_p05_p50_p95"] = [float(x) for x in np.percentile(v, [5, 50, 95])]
        print(r, json.dumps({k: v for k, v in q.items() if k.endswith("p95")}), flush=True)
    (dst / ("quality_pnh.json" if a.hb_only else "quality.json")).write_text(json.dumps(quality, indent=1))


if __name__ == "__main__":
    main()
