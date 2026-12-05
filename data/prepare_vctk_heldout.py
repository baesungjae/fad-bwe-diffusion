"""Held-out evaluation set: the 8 NVSR/AudioSR test speakers of VCTK 0.92 (p360 p361 p362 p363 p364 p374 p376 s5),
selected with the same rule as vctk_s7_manifest.json (mic1, silence-trimmed 48 kHz FLAC, 2.5-8 s, sorted by file
name, first 25 per speaker). These speakers are the published test split, so they are not in AudioSR's training
data if it followed the NVSR/VoiceFixer split. Writes <data_dir>/eval/<id>.flac and <data_dir>/manifest.json.
Usage: python prepare_vctk_heldout.py /path/to/VCTK-Corpus-0.92.zip <data_dir>
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import soundfile as sf

SPEAKERS = ["p360", "p361", "p362", "p363", "p364", "p374", "p376", "s5"]
N_EVAL, MIN_S, MAX_S = 25, 2.5, 8.0

zpath, out = Path(sys.argv[1]), Path(sys.argv[2])
items = []
with zipfile.ZipFile(zpath) as z:
    names = sorted(n for n in z.namelist() if ("/" + n).find("/wav48_silence_trimmed/") >= 0 and n.endswith("_mic1.flac"))
    for spk in SPEAKERS:
        got = 0
        for n in (n for n in names if f"wav48_silence_trimmed/{spk}/" in n):
            data = z.read(n)
            info = sf.info(io.BytesIO(data))
            dur = info.frames / info.samplerate
            if not MIN_S <= dur <= MAX_S:
                continue
            cid = Path(n).stem
            dst = out / "eval" / f"{cid}.flac"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            items.append({"id": cid, "speaker": spk, "role": "eval", "dur_s": round(dur, 3), "sr": info.samplerate,
                          "src": "wav48_silence_trimmed/" + n.split("wav48_silence_trimmed/")[1]})
            got += 1
            if got == N_EVAL:
                break
        print(spk, got, flush=True)
man = {"config": {"speakers": SPEAKERS, "n_eval": N_EVAL, "min_s": MIN_S, "max_s": MAX_S, "rule": "first by name"},
       "items": items}
(out / "manifest.json").write_text(json.dumps(man, indent=1))
print(f"wrote {len(items)} files to {out}")
