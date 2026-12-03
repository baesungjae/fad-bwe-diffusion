"""LSD under two definitions on the gain-matched FAD input files, to compare with published numbers.

- ours: as in stage7/src/metrics_baseline.py (scipy.signal.stft, which scales by the window sum, power floor 1e-10).
- nvsr: the definition used by NVSR / AudioSR (unnormalized STFT magnitude S, n_fft 2048, hop 512, Hann,
  LSD = mean_t sqrt(mean_f log10((S_ref^2 + eps) / (S_est^2 + eps))^2), eps = 1e-8).
One clip in memory at a time.

Usage: python lsd_nvsr.py <fadin root> <out json> --systems sinc16k asr_g35_s0 ...
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

N_FFT, HOP, EPS = 2048, 512, 1e-8


def lsd_ours(r, d, sr):
    _, _, zr = signal.stft(r, fs=sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    _, _, zd = signal.stft(d, fs=sr, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    pr, pd = np.maximum(np.abs(zr) ** 2, 1e-10), np.maximum(np.abs(zd) ** 2, 1e-10)
    return float(np.mean(np.sqrt(np.mean((np.log10(pr) - np.log10(pd)) ** 2, axis=0))))


def mag(x):
    w = signal.get_window("hann", N_FFT)
    x = np.pad(x, N_FFT // 2, mode="reflect")
    n = 1 + (len(x) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(x, (n, N_FFT), (x.strides[0] * HOP, x.strides[0]))
    return np.abs(np.fft.rfft(frames * w, axis=1)).T  # (freq, time), unnormalized


def lsd_nvsr(r, d):
    sr_, sd = mag(r), mag(d)
    return float(np.mean(np.sqrt(np.mean(np.log10((sr_ ** 2 + EPS) / (sd ** 2 + EPS)) ** 2, axis=0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out")
    ap.add_argument("--systems", nargs="+", required=True)
    a = ap.parse_args()
    root = Path(a.root)
    names = sorted(p.name for p in (root / "ref").glob("*.flac"))
    out = {"root": str(root), "n_clips": len(names), "systems": {}}
    per = {s: {"ours": [], "nvsr": []} for s in a.systems}
    for n in names:
        r, sr = sf.read(root / "ref" / n, dtype="float64")
        for s in a.systems:
            d, _ = sf.read(root / s / n, dtype="float64")
            m = min(len(r), len(d))
            per[s]["ours"].append(lsd_ours(r[:m], d[:m], sr))
            per[s]["nvsr"].append(lsd_nvsr(r[:m], d[:m]))
    for s in a.systems:
        out["systems"][s] = {k: float(np.mean(v)) for k, v in per[s].items()}
        out["systems"][s]["per_clip_nvsr"] = per[s]["nvsr"]
        print(s, {k: round(v, 3) for k, v in out["systems"][s].items() if k != "per_clip_nvsr"}, flush=True)
    out["clips"] = names
    Path(a.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
