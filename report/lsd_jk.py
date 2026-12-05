"""LSD (stage7 definition, metrics_baseline.compute_lsd) of sample 0, sample 1 and the 8-sample waveform average on the
gain-matched FAD inputs, with the averaging change (average - sample 0) and a paired leave-one-speaker-out jackknife
interval using the t quantile with (speakers - 1) degrees of freedom.
Usage: python report/lsd_jk.py <fadin root> <out json> --runs g35 g50
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage7" / "src"))
from metrics_baseline import compute_lsd  # noqa: E402


def jk(per_clip, spk):
    v = float(np.mean(per_clip))
    sp = sorted(set(spk))
    loso = np.array([np.mean([x for x, s in zip(per_clip, spk) if s != k]) for k in sp])
    n = len(sp)
    se = float(np.sqrt((n - 1) / n * np.sum((loso - loso.mean()) ** 2)))
    q = float(stats.t.ppf(0.975, n - 1))
    return {"value": v, "jk_se": se, "t_quantile": q, "ci95": [v - q * se, v + q * se], "n_speakers": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fadin")
    ap.add_argument("out")
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    root = Path(a.fadin)
    res = {"runs": {}}
    for g in a.runs:
        names = sorted(p.name for p in (root / f"asr_{g}_s0").glob("*.flac"))
        spk = [n.split("_")[0] for n in names]
        lsd = {t: [] for t in ("s0", "s1", "mean8")}
        for n in names:
            ref, sr = sf.read(root / "ref" / n, dtype="float32")
            for t in lsd:
                y, _ = sf.read(root / f"asr_{g}_{t}" / n, dtype="float32")
                lsd[t].append(compute_lsd(ref, y, sr)["lsd_full"])
        d = np.array(lsd["mean8"]) - np.array(lsd["s0"])
        res["runs"][g] = {"n_clips": len(names), **{t: jk(v, spk) for t, v in lsd.items()}, "avg_minus_s0": jk(d, spk)}
        print(g, {k: round(v["value"], 4) for k, v in res["runs"][g].items() if isinstance(v, dict)},
              res["runs"][g]["avg_minus_s0"]["ci95"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
