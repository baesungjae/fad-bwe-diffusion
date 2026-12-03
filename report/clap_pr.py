"""Precision/recall (Kynkäänniemi et al. 2019) in fadtk embedding spaces for RI-039 stage 7.

Usage: python clap_pr.py <emb root> <out json> [embedding=clap-laion-audio]
Real set = reference embeddings; each system's embeddings = generated set.
Two pooling choices: all frames (as FAD uses them) and per-clip mean.
"""
import json, sys
from pathlib import Path
import numpy as np


def load(d: Path, names):
    return [np.load(d / n).astype(np.float32) for n in names]


def sqdist(a, b):
    """pairwise Euclidean distances via |a|^2+|b|^2-2ab (no (n,m,d) broadcast)."""
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.sqrt(np.maximum(d, 0))


def kth_radius(x, k):
    return np.sort(sqdist(x, x), axis=1)[:, k]  # column 0 is self


def coverage(a, b, rb):
    """fraction of rows of a inside some ball of b (radius rb)."""
    return float((sqdist(a, b) <= rb[None]).any(1).mean())


def pr(real, gen, k):
    return coverage(gen, real, kth_radius(real, k)), coverage(real, gen, kth_radius(gen, k))


def main():
    root, outp = Path(sys.argv[1]), Path(sys.argv[2])
    emb = sys.argv[3] if len(sys.argv) > 3 else "clap-laion-audio"
    res = {"embedding": emb, "k": [3, 5], "runs": {}}
    for run in ["stage7_dp", "stage7_gsweep"]:
        base = root / run / "fadin"
        refd = base / "ref" / "embeddings" / emb
        out, cache = {}, {}
        for sysd in sorted(base.iterdir()):
            sd = sysd / "embeddings" / emb
            if sysd.name == "ref" or not sd.is_dir():
                continue
            names = tuple(sorted(p.name for p in sd.glob("*.npy")))
            if any(not (refd / n).exists() for n in names):
                print(run, sysd.name, "reference missing, skipped", flush=True)
                continue
            if names not in cache:
                ref = load(refd, names)
                cache[names] = {"frames": np.concatenate(ref), "clipmean": np.stack([r.mean(0) for r in ref])}
            real = cache[names]
            g = load(sd, names)
            gen = {"frames": np.concatenate(g), "clipmean": np.stack([x.mean(0) for x in g])}
            out[sysd.name] = {"n_clips": len(names), **{pool: {f"k{k}": dict(zip(("precision", "recall"),
                                                      map(float, pr(real[pool], gen[pool], k))))
                                     for k in res["k"]} for pool in real}}
        res["runs"][run] = {"systems": out}
    outp.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
