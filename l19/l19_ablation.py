"""Ablation for the Fig. 3 reproduction: precision/recall vs. k and the read-off mode width s/c.
FIDs are re-matched in closed form for every s/c. Usage: python l19_ablation.py ablation.json"""
import json
import sys

import numpy as np

import l19_repro as L

rows = []
for ratio in (0.18, 0.22, 0.26):
    for k in (1, 3, 5):
        out, _ = L.fig3([0, 1, 2], k=k, ratio=ratio)
        r = out["rows"]
        row = {"ratio": ratio, "k": k, **{key: float(np.mean([q[key] for q in r])) for key in ["fid_A", "P_A", "R_A", "fid_B", "P_B", "R_B"]}}
        rows.append(row)
        print(f"s/c={ratio} k={k}  A: FID {row['fid_A']:.2f} P {row['P_A']:.3f} R {row['R_A']:.3f}   B: FID {row['fid_B']:.2f} P {row['P_B']:.3f} R {row['R_B']:.3f}", flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
