"""Protocol anchor for the AudioSR baseline check: the "GT-Mel" row of AudioSR Table 1 (VCTK, LSD 0.64), i.e. the
reference's own 256-bin mel spectrogram passed through the AudioSR speech model's vocoder, scored with the same LSD
and averaging as stage7/src/stage7_paper_protocol.py. If our protocol gives about 0.64 here, the LSD gap of the
diffusion output (ours 1.35-1.37 vs 0.82) lies in the generated mel, not in the scoring.
Variants: raw vocoder output; and with the band below 8 kHz replaced by the reference (as AudioSR post-processing
does with the input).
Usage (AudioSR env): python report/gt_mel_anchor.py <test dir of 80 reference flac> <out json> [--device cpu]
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage7" / "src"))
from stage7_paper_protocol import lsd_ssr  # noqa: E402

SR, CUT = 48000, 8000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir")
    ap.add_argument("out")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    from audiosr.latent_diffusion.models.ddpm import LatentDiffusion  # noqa: PLC0415
    from audiosr.utils import default_audioldm_config, download_checkpoint, read_audio_file  # noqa: PLC0415
    dev = torch.device(a.device)
    cfg = default_audioldm_config("speech")
    cfg["model"]["params"]["device"] = dev
    model = LatentDiffusion(**cfg["model"]["params"])
    state = torch.load(download_checkpoint("speech"), map_location="cpu")
    model.load_state_dict(state["state_dict"], strict=False)
    del state
    model = model.eval().to(dev)
    per = defaultdict(lambda: defaultdict(list))
    for f in sorted(Path(a.test_dir).glob("*.flac")):
        ref, sr = sf.read(f, dtype="float64")
        assert sr == SR
        log_mel, _, wav, _, _ = read_audio_file(str(f))  # AudioSR's own loading: peak 0.5, mean removed, padded
        with torch.no_grad():
            y = model.mel_spectrogram_to_waveform(log_mel[None, None].to(dev), save=False)[0, 0].astype(np.float64)
        w = np.asarray(wav).reshape(-1).astype(np.float64)[:len(ref)]  # the same signal at AudioSR's level
        n = min(len(y), len(w))
        y, w = y[:n], w[:n]
        spk = f.name.split("_")[0]
        per["raw"][spk].append(lsd_ssr(y, w))
        zy, zw = librosa.stft(y), librosa.stft(w)
        k = int(zy.shape[0] * CUT / (SR / 2))
        zy[:k] = zw[:k]
        per["low_band_replaced"][spk].append(lsd_ssr(librosa.istft(zy, length=n), w))
    res = {"paper_GT_Mel": 0.64, "n_files": sum(len(v) for v in per["raw"].values()),
           "lsd": {k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in per.items()}}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
