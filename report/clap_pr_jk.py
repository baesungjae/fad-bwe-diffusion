"""Precision and recall of sample averaging with speaker jackknife intervals (Result 4; plan: report/PLAN_result4.md).

Real set = reference embeddings, generated set = one system's embeddings (k = 3 nearest-neighbour balls, CLAP frame
embeddings as FAD uses them; per-clip means also reported). For each run: P and R of sample 0, sample 1 and the
8-sample waveform average, the averaging changes (average - sample 0) and seed-to-seed changes (sample 1 - sample 0),
each with a paired 95% leave-one-speaker-out jackknife interval (value +- 1.96 s.e., as for FAD in the report).
Usage: python report/clap_pr_jk.py <fadin root> <out json> --runs g35 g50 [--embedding clap-laion-audio] [--k 3] [--stride 1]
--stride s keeps every s-th frame (offset s // 2) before pooling; EnCodec (150 frames/s) uses 150, about the
frame density of CLAP (one per second). Per-clip means use all frames.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from clap_pr import load, pr


def pr_sets(refd, sysds, names, k, stride=1):
    """P, R per system for clips `names`, frames (every `stride`-th) and per-clip means."""
    ref = load(refd, names)
    real = {"frames": np.concatenate([r[stride // 2::stride] for r in ref]), "clipmean": np.stack([r.mean(0) for r in ref])}
    out = {}
    for s, d in sysds.items():
        g = load(d, names)
        gen = {"frames": np.concatenate([x[stride // 2::stride] for x in g]), "clipmean": np.stack([x.mean(0) for x in g])}
        out[s] = {pool: dict(zip(("precision", "recall"), map(float, pr(real[pool], gen[pool], k)))) for pool in real}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fadin")
    ap.add_argument("out")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--embedding", default="clap-laion-audio")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    root = Path(a.fadin)
    refd = root / "ref" / "embeddings" / a.embedding
    res = {"embedding": a.embedding, "k": a.k, "frame_stride": a.stride, "runs": {}}
    store = {}
    for g in a.runs:
        sysds = {t: root / f"asr_{g}_{t}" / "embeddings" / a.embedding for t in ("s0", "s1", "mean8")}
        names = sorted(p.name for p in sysds["s0"].glob("*.npy"))
        spk = sorted({n.split("_")[0] for n in names})
        full = pr_sets(refd, sysds, names, a.k, a.stride)
        loso = {s: pr_sets(refd, sysds, [n for n in names if not n.startswith(s + "_")], a.k, a.stride) for s in spk}
        n = len(spk)
        store[g] = (full, loso, spk)

        def jk(f):
            v = f(full)
            vals = np.array([f(loso[s]) for s in spk])
            se = float(np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum()))
            return {"value": v, "jk_se": se, "ci95": [v - 1.96 * se, v + 1.96 * se],
                    "loso_sign_same": int((np.sign(vals) == np.sign(v)).sum()), "n_speakers": n}

        run = {"n_clips": len(names), "systems": full, "changes": {}}
        for pool in ("frames", "clipmean"):
            for m in ("precision", "recall"):
                run["changes"][f"{pool}_{m}_avg_minus_s0"] = jk(lambda x: x["mean8"][pool][m] - x["s0"][pool][m])
                run["changes"][f"{pool}_{m}_s1_minus_s0"] = jk(lambda x: x["s1"][pool][m] - x["s0"][pool][m])
                run["changes"][f"{pool}_{m}_s0"] = jk(lambda x: x["s0"][pool][m])
        res["runs"][g] = run
        c = run["changes"]
        print(g, " ".join(f"{k}={v['value']:+.3f}[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for k, v in c.items() if k.startswith("frames")), flush=True)
    if {"g35", "g50"} <= set(store) and store["g35"][2] == store["g50"][2]:
        # P2: single-sample precision at CFG 5.0 minus at CFG 3.5, paired over the same speakers
        f35, l35, spk = store["g35"]
        f50, l50, _ = store["g50"]
        v = f50["s0"]["frames"]["precision"] - f35["s0"]["frames"]["precision"]
        vals = np.array([l50[s]["s0"]["frames"]["precision"] - l35[s]["s0"]["frames"]["precision"] for s in spk])
        n = len(spk)
        se = float(np.sqrt((n - 1) / n * ((vals - vals.mean()) ** 2).sum()))
        res["p2_s0_precision_g50_minus_g35"] = {"value": v, "jk_se": se, "ci95": [v - 1.96 * se, v + 1.96 * se]}
        print("P2", res["p2_s0_precision_g50_minus_g35"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
