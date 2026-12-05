"""Where does the AudioSR baseline LSD gap (ours 1.35-1.37 vs published 0.82) come from? CPU analysis of the saved
published-protocol outputs (stage7/src/stage7_paper_protocol.py, 80 files x 2 low-pass filters x 2 seeds).

All variants use the ssr_eval LSD of stage7_paper_protocol.py (librosa STFT n_fft 2229, hop 480, 48 kHz) and the same
speaker-then-overall averaging; each changes one thing:
  raw            as published-protocol check (should repeat paper_protocol.json)
  level_low10    output magnitude scaled so its lowest 10% of STFT bins carry the reference's energy (the level
                 convention the AudioSR author describes in example/lsd_calculation_pitfall)
  band_low/high  the LSD mean over bins below / above 8 kHz only (where the error is)
  oracle_low     output bins below 8 kHz replaced by the reference's (the low band contributes nothing)
  active         frames whose reference energy is within 40 dB of the file's loudest frame (silent frames dropped)
  anchor_style   scored as report/gt_mel_anchor.py scores the GT-Mel anchor: reference loaded and normalized by
                 AudioSR (peak 0.5, mean removed), output peak-matched to it, band below 8 kHz replaced by the
                 reference through a librosa STFT round trip (the same treatment as the 0.642 anchor)
  lag            sample lag of the output against the reference (cross-correlation over +-2000 samples)
Usage: python report/baseline_gap.py <test dir of 80 reference flac> <wav dir of outputs> <out json>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

SR, CUT, EPS, NFFT, HOP = 48000, 8000.0, 1e-12, 2229, 480


def frame_lsd(t, e):
    return np.log10(t ** 2 / ((e + EPS) ** 2) + EPS) ** 2  # (freq, frames)


def lsd(v, rows=None, cols=None):
    v = v if rows is None else v[rows]
    per = np.sqrt(np.mean(v, axis=0))
    return float(np.mean(per if cols is None else per[cols]))


def lag(y, r, m=2000):
    n = min(len(y), len(r))
    c = signal.correlate(y[:n], r[:n], mode="full", method="fft")
    mid = n - 1
    return int(np.argmax(np.abs(c[mid - m:mid + m + 1])) - m)


def main():
    ref_dir, wav_dir, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    freqs = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    low, high = freqs < CUT, freqs >= CUT
    k10 = max(1, int(round(0.1 * len(freqs))))
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # lowpass -> variant -> speaker -> values
    lags = []
    from audiosr.utils import read_audio_file  # noqa: PLC0415  (AudioSR env)
    for f in sorted(ref_dir.glob("*.flac")):
        r, _ = sf.read(f, dtype="float64")
        t = np.abs(librosa.stft(r, n_fft=NFFT, hop_length=HOP))
        fe = 10 * np.log10(np.sum(t ** 2, axis=0) + 1e-20)
        act = fe > fe.max() - 40
        spk = f.name.split("_")[0]
        w = np.asarray(read_audio_file(str(f))[2]).reshape(-1).astype(np.float64)[:len(r)]
        for lp in ("stft", "cheby"):
            for s in (0, 1):
                y, _ = sf.read(wav_dir / f"{f.stem}_{lp}_s{s}.flac", dtype="float64")
                n = min(len(y), len(r))
                e = np.abs(librosa.stft(y[:n], n_fft=NFFT, hop_length=HOP))
                tt = t[:, :e.shape[1]]
                v = frame_lsd(tt, e)
                d = per[lp]
                d["raw"][spk].append(lsd(v))
                g = np.sqrt(np.sum(tt[:k10] ** 2) / max(np.sum(e[:k10] ** 2), 1e-20))
                d["level_low10"][spk].append(lsd(frame_lsd(tt, g * e)))
                d["band_low"][spk].append(lsd(v, rows=low))
                d["band_high"][spk].append(lsd(v, rows=high))
                eo = e.copy()
                eo[low] = tt[low]
                d["oracle_low"][spk].append(lsd(frame_lsd(tt, eo)))
                d["active"][spk].append(lsd(v, cols=act[:e.shape[1]]))
                d["active_level_low10"][spk].append(lsd(frame_lsd(tt, g * e), cols=act[:e.shape[1]]))
                lags.append(lag(y, r))
                m = min(len(y), len(w))
                ya, wa = y[:m] * (np.max(np.abs(w[:m])) / max(np.max(np.abs(y[:m])), 1e-12)), w[:m]
                zy, zw = librosa.stft(ya), librosa.stft(wa)
                kk = int(zy.shape[0] * CUT / (SR / 2))
                zy[:kk] = zw[:kk]
                ya = librosa.istft(zy, length=m)
                d["anchor_style"][spk].append(lsd(frame_lsd(np.abs(librosa.stft(wa, n_fft=NFFT, hop_length=HOP)),
                                                            np.abs(librosa.stft(ya, n_fft=NFFT, hop_length=HOP)))))
    res = {"note": __doc__.splitlines()[0], "paper_table1_vctk_8khz": {"AudioSR-Speech": 0.82, "GT-Mel": 0.64},
           "lsd": {lp: {k: float(np.mean([np.mean(v) for v in sp.values()])) for k, sp in d.items()} for lp, d in per.items()},
           "lag_samples": {"median": float(np.median(lags)), "min": int(min(lags)), "max": int(max(lags))}}
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
