"""Speaker-cluster bootstrap (95%) for Table 1 metrics and paired differences vs. one sample.
Usage: python speaker_bootstrap.py ../stage7_local/main/scores.jsonl out.json"""
import json
import sys
from collections import defaultdict

import numpy as np

METRICS = ["lsd_full", "sisdr_db", "pesq_wb", "cdpam_dist"]
rows = [json.loads(l) for l in open(sys.argv[1])]
systems = ["sinc16k", "flashsr", "mfsr", "sample", "asr_g35_mean2", "asr_g35_mean4", "asr_g35_mean8",
           "asr_g35_magmean2", "asr_g35_magmean8", "alt"]
systems = [s for s in systems if s == "sample" or s in rows[0]["scores"]]  # reruns without the external baselines


def val(r, s, m):
    if s == "sample":
        return np.mean([r["scores"][f"asr_g35_s{j}"][m] for j in range(8)])
    return r["scores"][s][m]


by_spk = defaultdict(list)
for r in rows:
    by_spk[r["speaker"]].append(r)
spk = sorted(by_spk)
rng = np.random.default_rng(0)
B = 4000
# per speaker sums so a bootstrap draw is a weighted mean over clips
out = {"n_speakers": len(spk), "B": B, "systems": {}}
for s in systems:
    out["systems"][s] = {}
    for m in METRICS:
        tot = np.array([sum(val(r, s, m) for r in by_spk[k]) for k in spk])
        dif = np.array([sum(val(r, s, m) - val(r, "sample", m) for r in by_spk[k]) for k in spk])
        cnt = np.array([len(by_spk[k]) for k in spk])
        idx = rng.integers(len(spk), size=(B, len(spk)))
        bm = tot[idx].sum(1) / cnt[idx].sum(1)
        bd = dif[idx].sum(1) / cnt[idx].sum(1)
        out["systems"][s][m] = {"mean": float(tot.sum() / cnt.sum()), "ci": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
                                "diff_vs_sample": float(dif.sum() / cnt.sum()),
                                "diff_ci": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for s in systems:
    print(s.ljust(18), "  ".join(f"{m}={out['systems'][s][m]['mean']:.3f}[{out['systems'][s][m]['ci'][0]:.3f},{out['systems'][s][m]['ci'][1]:.3f}] d={out['systems'][s][m]['diff_vs_sample']:+.3f}[{out['systems'][s][m]['diff_ci'][0]:+.3f},{out['systems'][s][m]['diff_ci'][1]:+.3f}]" for m in METRICS))
