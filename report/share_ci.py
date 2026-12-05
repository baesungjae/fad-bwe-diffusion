"""Speaker-jackknife 95% intervals for the Result 3 shares (ratio jackknife, the same leave-one-speaker-out folds
as every other interval in the report). Share = att effect / Delta_rt; in each fold both are recomputed on the
remaining speakers and divided, so numerator and denominator keep their covariance. Reported for every share the
report prints; a share whose Delta_rt interval contains zero is marked, since its ratio interval is not meaningful.
Usage (repository root): python report/share_ci.py [folder, default stage7_local_5090b]
"""
import json
import sys
from pathlib import Path

import numpy as np

LOC = Path(sys.argv[1] if len(sys.argv) > 1 else "stage7_local_5090b")
CFG = {"g10": "1.0", "g20": "2.0", "g35": "3.5", "g50": "5.0"}


def ratio_ci(num, den):
    v = num["value"] / den["value"]
    loso = np.asarray(num["loso"], float) / np.asarray(den["loso"], float)
    n = len(loso)
    se = float(np.sqrt((n - 1) / n * np.sum((loso - loso.mean()) ** 2)))
    tq = {5: 2.5706, 19: 2.0930}[n - 1]  # 95% t quantile on (speakers - 1) d.f.
    return v, v - tq * se, v + tq * se


def show(label, num, den):
    v, lo, hi = ratio_ci(num, den)
    dl = np.asarray(den["loso"], float)
    k = len(dl)
    se_d = float(np.sqrt((k - 1) / k * np.sum((dl - dl.mean()) ** 2)))
    tq = {5: 2.5706, 19: 2.0930}[k - 1]
    lo_d, hi_d = den["value"] - tq * se_d, den["value"] + tq * se_d
    flag = "" if lo_d > 0 or hi_d < 0 else "  (Delta_rt interval contains 0: not interpretable)"
    print(f"{label}: share {100 * v:.0f}% [{100 * lo:.0f}%, {100 * hi:.0f}%]{flag}")


def main():
    for root in ("slm_main", "slm_main50", "slm_gsweep"):
        a = json.loads((LOC / root / "fad_analysis.json").read_text())["models"]
        for name, m in (("CLAP", "clap-laion-audio"), ("EnCodec", "encodec-emb-48k")):
            for r, q in a[m]["runs"].items():
                if "att_effect" in q:
                    show(f"{root} {name} CFG {CFG[r]}", q["att_effect"], q["delta_rt"])
                if "env_att_effect" in q:  # band-wise check (one gain per 1 kHz band above 8 kHz)
                    show(f"band-wise {name} CFG {CFG[r]}", q["env_att_effect"], q["delta_rt"])


if __name__ == "__main__":
    main()
