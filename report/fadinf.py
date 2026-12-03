"""FAD and FAD-inf from cached fadtk embeddings, following fadtk 1.1.0 (fad.py: calc_frechet_distance with the
eigenvalue square root; score_inf with frames drawn with replacement at np.linspace(min_n, max_n, steps) and a
linear fit in 1/n). Memory: one (frames x dim) array per set, e.g. 2000 x 512.
"""
from pathlib import Path

import numpy as np
from scipy import linalg


def stats(x):
    return np.mean(x, axis=0), np.cov(x, rowvar=False)


def frechet(mu1, cov1, mu2, cov2):
    diff = mu1 - mu2
    d, v = linalg.eig(cov1.dot(cov2))
    covmean = (v * np.emath.sqrt(d)) @ linalg.inv(v)
    covmean = covmean.real
    return float(diff.dot(diff) + np.trace(cov1) + np.trace(cov2) - 2 * np.trace(covmean))


def fad(ref, ev):
    return frechet(*stats(ref), *stats(ev))


def fad_inf(ref_stats, ev, steps=10, min_n=50, rng=None):
    """ref_stats = (mu, cov) of the reference; ev = frames of the evaluated set. rng: np.random.RandomState or None
    (None reproduces fadtk's np.random.seed(0) before the call)."""
    rng = np.random.RandomState(0) if rng is None else rng
    ns = [int(n) for n in np.linspace(min_n, len(ev), steps)]
    ys = []
    for n in ns:
        idx = rng.choice(ev.shape[0], size=n, replace=True)
        ys.append(frechet(*ref_stats, *stats(ev[idx])))
    xs = 1 / np.array(ns)
    ys = np.array(ys)
    slope, intercept = np.polyfit(xs, ys, 1)
    r2 = 1 - np.sum((ys - (slope * xs + intercept)) ** 2) / np.sum((ys - ys.mean()) ** 2)
    return float(intercept), float(slope), float(r2)


def load_set(d: Path, names):
    """Per-clip embedding arrays in the given clip order (fadtk concatenates files in sorted order)."""
    return [np.load(Path(d) / n) for n in names]
