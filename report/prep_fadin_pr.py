"""Write the gain-matched FAD inputs needed for precision and recall (Result 4) without the full scoring pass:
reference, sample 0, sample 1 and the 8-sample waveform average of every run, with the same observed-band gain as
stage7_score.py (each sample gained before averaging). Output: <out_dir>/fadin/<system>/<clip>.flac, then
`stage7_fad.py --set 'fad.models=["clap-laion-audio"]'` embeds them and report/clap_pr_jk.py scores them.
Usage (repository root): python report/prep_fadin_pr.py --config stage7/configs/stage7_g50main.json [--set k=v ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage7" / "src"))
from stage7_common import band_gain, clip_items, fit_len, load_config, load_ref, make_input, write_audio_atomic  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    for ci, it in enumerate(clip_items(cfg, "eval")):
        ref = load_ref(cfg, "eval", it["id"])
        x16 = make_input(cfg, ref)
        n = len(ref)
        todo = {"ref": ref}
        for r in cfg.runs:
            if ci >= r.n_clips:
                continue
            cdir = out / "audiosr" / r.name / it["id"]
            ys = [fit_len(sf.read(str(cdir / f"s{j}.flac"), dtype="float32")[0], n) for j in range(r.samples)]
            ys = [y * band_gain(cfg, y, x16) for y in ys]
            todo[f"asr_{r.name}_s0"], todo[f"asr_{r.name}_s1"] = ys[0], ys[1]
            todo[f"asr_{r.name}_mean8"] = np.mean(ys[:8], axis=0).astype(np.float32)
        for name, y in todo.items():
            write_audio_atomic(out / "fadin" / name / f"{it['id']}.flac", np.clip(y, -1, 1), cfg.out_sr)
        if (ci + 1) % 50 == 0:
            print(f"{ci + 1} clips", flush=True)


if __name__ == "__main__":
    main()
