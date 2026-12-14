"""Baseline check, inference settings: summarize published-protocol runs (stage7_paper_protocol.py) that differ from
the default (CFG 3.5, DDIM 50, eta 1, library-random condition filter) in one setting, and pick the combined run.
Plan and decision rule: report/PLAN_settings_split.md.

LSD is the ssr_eval LSD of the raw output (no gain fit), averaged per speaker, then over the 8 speakers, then over the
two input low-pass filters (STFT, Chebyshev). Differences to the default run are paired by speaker (same files) with a
leave-one-speaker-out jackknife and the t quantile on 7 degrees of freedom.

Usage:
  python baseline_settings.py summarize <out json> <name>=<run dir> ...   (the run named "default" is the reference)
  python baseline_settings.py combo <name>=<run dir> ...                  (prints the stage7_paper_protocol flags of
                                                                           the combined run, or nothing if it is one of
                                                                           the runs given)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as t_dist

PUBLISHED = 0.82  # AudioSR-Speech, VCTK 8 kHz cutoff, AudioSR Table 1
DEFAULT = {"guidance": 3.5, "steps": 50, "eta": 1.0, "filter": None}


def load(d):
    r = json.loads((Path(d) / "paper_protocol.json").read_text())
    per = defaultdict(list)  # speaker -> raw LSD of every (file, filter, sample)
    for row in r["rows"]:
        for s in row["samples"]:
            per[row["speaker"]].append((row["lowpass"], s["raw"]))
    spk = sorted(per)
    # per speaker: mean over files and samples within each filter, then mean of the two filters
    v = np.array([np.mean([np.mean([x for f, x in per[s] if f == lp]) for lp in ("stft", "cheby")]) for s in spk])
    st = r.get("settings") or {**DEFAULT, "seed": 20261203}
    return spk, v, st, r["summary"]


def parse(args):
    return [(a.split("=", 1)[0], a.split("=", 1)[1]) for a in args]


def summarize(out, runs):
    data = {n: load(d) for n, d in runs}
    spk0, v0, _, _ = data["default"]
    base = float(v0.mean())
    tq = float(t_dist.ppf(0.975, len(spk0) - 1))
    res = {"published": PUBLISHED, "default_lsd": base, "runs": {}}
    for n, (spk, v, st, summ) in data.items():
        assert spk == spk0, n
        d = v - v0
        loso = np.array([np.delete(d, k).mean() for k in range(len(d))])
        se = float(np.sqrt((len(d) - 1) / len(d) * np.sum((loso - loso.mean()) ** 2)))
        res["runs"][n] = {"settings": {k: st.get(k) for k in DEFAULT}, "lsd": float(v.mean()),
                          "lsd_stft": summ["stft"]["raw"], "lsd_cheby": summ["cheby"]["raw"],
                          "diff_vs_default": float(d.mean()), "ci95_t7": [float(d.mean() - tq * se), float(d.mean() + tq * se)],
                          "gap_closed": float((base - v.mean()) / (base - PUBLISHED))}
        print(f"{n:12s} LSD {v.mean():.3f}  diff {d.mean():+.3f} [{d.mean() - tq * se:+.3f},{d.mean() + tq * se:+.3f}]"
              f"  gap closed {res['runs'][n]['gap_closed']:+.0%}", flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


def combo(runs):
    data = {n: load(d) for n, d in runs}
    best = {}
    for k in DEFAULT:  # best value of each setting among the default run and the runs that change only that setting
        cand = [(float(v.mean()), st.get(k)) for _, v, st, _ in data.values()
                if all(st.get(j) == DEFAULT[j] for j in DEFAULT if j != k)]
        best[k] = min(cand, key=lambda c: c[0])[1]
    for _, _, st, _ in data.values():
        if all(st.get(k) == best[k] for k in DEFAULT):
            return  # the combination was already run
    flags = f"--guidance {best['guidance']} --steps {best['steps']} --eta {best['eta']}"
    print(flags + (f" --filter {best['filter']}" if best["filter"] else ""))


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        summarize(sys.argv[2], parse(sys.argv[3:]))
    else:
        combo(parse(sys.argv[2:]))
