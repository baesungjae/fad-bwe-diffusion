"""Extract the 1000 VCTK 0.92 utterances listed in vctk_s7_manifest.json (mic1, silence-trimmed 48 kHz FLAC) into
<data_dir>/{eval,alt}/<id>.flac and copy the manifest; data_dir is the `data_dir` of stage7/configs/*.json.

Selection recorded in the manifest's `config`: 20 speakers in ID order from p260 (excluding p226, p333), per
speaker 25 evaluation and 25 further ("alt") utterances of 2.5-8 s. The negative control of clip i of a speaker is
that speaker's alt utterance i (stage7_common.alt_for + stage7_score.systems_for_clip).
Usage: python prepare_vctk.py /path/to/VCTK-Corpus-0.92.zip <data_dir>
"""
import json
import shutil
import sys
import zipfile
from pathlib import Path

zpath, out = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((Path(__file__).with_name("vctk_s7_manifest.json")).read_text())
with zipfile.ZipFile(zpath) as z:
    members = {Path(n).as_posix().split("VCTK-Corpus-0.92/")[-1]: n for n in z.namelist()}
    for it in man["items"]:
        dst = out / it["role"] / f"{it['id']}.flac"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with z.open(members[it["src"]]) as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
shutil.copy(Path(__file__).with_name("vctk_s7_manifest.json"), out / "manifest.json")
print(f"wrote {len(man['items'])} files to {out}")
