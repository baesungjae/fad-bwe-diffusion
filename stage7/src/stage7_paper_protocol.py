#!/usr/bin/env python3
"""Baseline check under the published AudioSR/NVSR protocol (VCTK test speakers, 8 kHz cutoff, 48 kHz).

Test files: VCTK 0.92 wav48_silence_trimmed, mic1, speakers p360 p361 p362 p363 p364 p374 p376 s5 (the NVSR test
speakers, haoheliu/ssr_eval README), the first 10 files per speaker in sorted order (as ssr_eval's limit_test_nums=10).
Inputs at 48 kHz, two low-pass variants:
  stft  : STFT bins above 8 kHz set to zero (ssr_eval's recommended "fourier" setting; n_fft 2048, hop 441)
  cheby : Chebyshev type I, order 8, 0.1 dB ripple, 8 kHz, zero-phase (AudioSR paper, evaluation input)
AudioSR (speech model, DDIM 50, eta 1, CFG 3.5, as stage 7) gets the 48 kHz low-passed file. Its output already
replaces the low band with the input and is peak-normalized to 0.5; we score it raw and after a least-squares gain on
0.1-7.5 kHz against the input (as stage 7). LSD follows ssr_eval/metrics.py at 48 kHz: magnitude of librosa.stft
(n_fft 2229, hop 480), log10(T^2 / (E + 1e-12)^2 + 1e-12)^2, mean over frequency, sqrt, mean over frames, averaged
per speaker then over speakers. The unprocessed input is scored the same way (protocol check against the paper's
"Unprocessed" row).

Usage: python stage7_paper_protocol.py --test-dir <dir of 80 flac> --out <dir> [--samples 2] [--model speech|basic]
         [--guidance 3.5] [--steps 50] [--eta 1.0] [--filter cheby1]
--filter fixes the type of AudioSR's own condition low-pass (the library draws it from butter/cheby1/ellip/bessel with
np.random right after seed_everything); we take, per file, the smallest seed >= the default seed whose draw is that
type, so the library code is unchanged. The AudioSR paper evaluates with an order-8 Chebyshev pre-filter.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_generate import AudioSRSampler  # noqa: E402

SR, CUT, EPS = 48000, 8000.0, 1e-12
AUDIOSR_FILTERS = ("butter", "cheby1", "ellip", "bessel")  # audiosr.utils.lowpass_filtering_prepare_inference


def lp_stft(x):
    z = librosa.stft(x, n_fft=2048, hop_length=441, window="hann", center=True, pad_mode="reflect")
    z[int(z.shape[0] * CUT / (SR / 2)):] = 0
    return librosa.istft(z, hop_length=441, window="hann", center=True, length=len(x))


def lp_cheby(x):
    sos = signal.cheby1(8, 0.1, CUT, btype="low", fs=SR, output="sos")
    return signal.sosfiltfilt(sos, x)


def lsd_ssr(est, ref):
    n = min(len(est), len(ref))
    t = np.abs(librosa.stft(ref[:n], n_fft=2229, hop_length=480))
    e = np.abs(librosa.stft(est[:n], n_fft=2229, hop_length=480))
    v = np.log10(t ** 2 / ((e + EPS) ** 2) + EPS) ** 2
    return float(np.mean(np.sqrt(np.mean(v, axis=0))))


def ls_gain(y, x):
    sos = signal.butter(8, [100.0, 7500.0], btype="bandpass", fs=SR, output="sos")
    n = min(len(x), len(y))
    a, b = signal.sosfiltfilt(sos, y[:n]), signal.sosfiltfilt(sos, x[:n])
    den = float(np.dot(a, a))
    return float(np.dot(a, b) / den) if den > 0 else 1.0


def seed_for_filter(ftype, start):
    """Smallest seed >= start for which AudioSR's draw after seed_everything(seed) picks ftype."""
    s = start
    while True:
        np.random.seed(s)
        if str(np.random.choice(list(AUDIOSR_FILTERS))) == ftype:
            return s
        s += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--model", default="speech", help="AudioSR checkpoint: speech (AudioSR-Speech) or basic (AudioSR)")
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--filter", choices=AUDIOSR_FILTERS, default=None, help="fix AudioSR's condition low-pass type")
    a = ap.parse_args()
    from stage7_common import cuda_setup  # noqa: PLC0415
    cuda_setup()
    out = Path(a.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    files = sorted(Path(a.test_dir).glob("*.flac"))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampler = AudioSRSampler(a.model, dev)
    rows = []
    for fi, f in enumerate(files):
        ref, sr = sf.read(f, dtype="float64")
        assert sr == SR, (f, sr)
        spk = f.name.split("_")[0]
        for lp_name, lp in (("stft", lp_stft), ("cheby", lp_cheby)):
            x = lp(ref)
            row = {"file": f.name, "speaker": spk, "lowpass": lp_name, "unprocessed": lsd_ssr(x, ref), "samples": []}
            seed = a.seed + 1000 * fi
            if a.filter is not None:
                seed = seed_for_filter(a.filter, seed)
            row["seed"] = seed
            ys = sampler.sample(x.astype(np.float32), SR, a.samples, seed, a.guidance, a.steps, a.eta)
            for j in range(a.samples):
                y = ys[j, :len(ref)].astype(np.float64)
                if len(y) < len(ref):
                    y = np.pad(y, (0, len(ref) - len(y)))
                g = ls_gain(y, x)
                sf.write(out / "wav" / f"{f.stem}_{lp_name}_s{j}.flac", np.clip(y, -1, 1), SR, subtype="PCM_24")
                row["samples"].append({"raw": lsd_ssr(y, ref), "gain_matched": lsd_ssr(g * y, ref), "gain": g})
            rows.append(row)
        print(f"{fi + 1}/{len(files)} {f.name} " + " ".join(
            f"{r['lowpass']}: unproc {r['unprocessed']:.2f} raw {r['samples'][0]['raw']:.2f} gm {r['samples'][0]['gain_matched']:.2f}"
            for r in rows[-2:]), flush=True)
    summary = {}
    for lp_name in ("stft", "cheby"):
        per = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["lowpass"] != lp_name:
                continue
            per[r["speaker"]]["unprocessed"].append(r["unprocessed"])
            for s in r["samples"]:
                per[r["speaker"]]["raw"].append(s["raw"])
                per[r["speaker"]]["gain_matched"].append(s["gain_matched"])
        summary[lp_name] = {k: float(np.mean([np.mean(per[s][k]) for s in per])) for k in ("unprocessed", "raw", "gain_matched")}
    res = {"files": [f.name for f in files], "samples": a.samples, "model": a.model,
           "settings": {"guidance": a.guidance, "steps": a.steps, "eta": a.eta, "filter": a.filter, "seed": a.seed},
           "summary": summary, "rows": rows,
           "paper_table1_vctk_8khz": {"AudioSR-Speech": 0.82, "AudioSR": 1.11, "Unprocessed": 4.85, "GT-Mel": 0.64}}
    (out / "paper_protocol.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(summary), flush=True)
    (out / "COMPLETE.json").write_text('{"status": "complete"}')


if __name__ == "__main__":
    main()
