#!/usr/bin/env python3
"""Bit-depth sensitivity of the published-protocol LSD (CPU; AudioSR env, reads the outputs of stage7_paper_protocol.py).

For each of the 80 NVSR test files and both low-pass variants, the unprocessed input and AudioSR sample 0 are scored
with the ssr_eval LSD after quantizing both the signal and the reference to 16, 20 or 24 bits (or leaving them float),
then averaged per speaker and over speakers. Writes noise_floor.json with keys unprocessed_<lp>_<bits> and
audiosr_s0_<lp>_<bits> (bits in 16, 20, 24, float), as read by report/make_tables.py.

Usage: python stage7_paper_bitdepth.py --test-dir <dir of 80 flac> --pp-dir <stage7_paper_protocol out dir>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_paper_protocol import lp_cheby, lp_stft, lsd_ssr  # noqa: E402


def quantize(x: np.ndarray, bits: int | None) -> np.ndarray:
    if bits is None:
        return x
    q = 2 ** (bits - 1) - 1
    return np.round(x * q) / q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", required=True)
    ap.add_argument("--pp-dir", required=True)
    a = ap.parse_args()
    res: dict = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(a.test_dir).glob("*.flac")):
        ref, _ = sf.read(f, dtype="float64")
        spk = f.stem.split("_")[0]
        for lp, fn in (("stft", lp_stft), ("cheby", lp_cheby)):
            x = fn(ref)
            y = sf.read(Path(a.pp_dir) / "wav" / f"{f.stem}_{lp}_s0.flac", dtype="float64")[0][: len(ref)]
            for bits in (16, 20, 24, None):
                k = f"{lp}_{bits or 'float'}"
                res["unprocessed_" + k][spk].append(lsd_ssr(quantize(x, bits), quantize(ref, bits)))
                res["audiosr_s0_" + k][spk].append(lsd_ssr(quantize(y, bits), quantize(ref, bits)))
    out = {k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in res.items()}
    (Path(a.pp_dir) / "noise_floor.json").write_text(json.dumps(
        {"note": "LSD (ssr_eval definition) after quantizing both signals to the given bit depth; speaker-averaged; "
                 "80 files", "values": out}, indent=1))
    print({k: round(v, 2) for k, v in out.items()})


if __name__ == "__main__":
    main()
