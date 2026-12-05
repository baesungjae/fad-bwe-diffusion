"""Listener check: A/B preference test by the author (order hidden per trial, hypotheses known). Reproduces the counts, two-sided sign tests (ties excluded) and per-trial
agreement of reference-based metrics with the listener. Inputs: answers (<set>.json, A = single sample,
B = average after unblinding) and per-trial metadata with metrics (items_<set>.json).
Usage: python analyze.py   (from this directory)"""
import json
from math import comb


def sign_p(k, n):
    """Two-sided exact sign test, ties excluded."""
    if n == 0:
        return 1.0
    t = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(t + 1)) / 2 ** n)


BETTER = {"lsd": -1, "pesq": +1, "sisdr": +1, "cdpam": -1}  # +1: higher is better
for s, label in (("dp", "CFG scale 3.5"), ("dp5", "CFG scale 5.0")):
    ans = json.load(open(f"{s}.json"))["state"]["ans"]
    items = {it["item_id"]: it for it in json.load(open(f"items_{s}.json"))}
    groups = {}
    for a in ans.values():
        it = items[a["item_id"]]
        kind = "waveform average" if "_m__" in a["item_id"] else "magnitude average"
        w = a["mapped_winner"].split("_")[0]  # A, B or tie
        groups.setdefault(kind, []).append((w, it))
    pooled = {"A": 0, "B": 0, "tie": 0}
    agree = {m: 0 for m in BETTER}
    decided = 0
    for kind, rows in sorted(groups.items()):
        c = {"A": 0, "B": 0, "tie": 0}
        for w, it in rows:
            c[w] += 1
            pooled[w] += 1
            if w in ("A", "B"):
                decided += 1
                for m, sgn in BETTER.items():
                    da, db = it["metrics_a"][m], it["metrics_b"][m]
                    pick = "A" if sgn * (da - db) > 0 else ("B" if sgn * (db - da) > 0 else "tie")
                    agree[m] += int(pick == w)
        n = c["A"] + c["B"]
        print(f"{label}, single sample vs {kind}: {c['A']}:{c['B']} with {c['tie']} ties, p = {sign_p(c['A'], n):.3f}")
    n = pooled["A"] + pooled["B"]
    print(f"{label}, pooled: {pooled['A']}:{pooled['B']} with {pooled['tie']} ties, p = {sign_p(pooled['A'], n):.3f}")
    print(f"{label}, metric agrees with the listener on decided trials (n={decided}): "
          + ", ".join(f"{m.upper() if m != 'pesq' else 'PESQ-WB'} {v}" for m, v in agree.items()))
