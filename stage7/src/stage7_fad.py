#!/usr/bin/env python3
"""RI-039 Stage 7 (d): FAD and FAD-inf per system (envs/fad, fadtk 1.1.0). Reads out/fadin/<system>/*.flac written
by stage7_score.py. Reference set = cfg.fad.reference ('eval' -> out/fadin/ref). System-level only.
cfg.fad.scores = false caches the embeddings only and skips fadtk's own FAD / FAD-inf scores (fad.json).
Also: real-vs-real floor (alt vs ref) and generated-vs-generated (s0 vs s1) for each AudioSR run."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_common import cfg_dict, finish, load_config, write_inputs, write_json_atomic, write_progress  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--fadin", default=None, help="override input root (smoke tests)")
    ap.add_argument("--completion", default=None)
    args = ap.parse_args()
    from stage7_common import cuda_setup  # noqa: PLC0415
    cuda_setup()
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    root = Path(args.fadin) if args.fadin else out / "fadin"
    import torch  # noqa: PLC0415
    from fadtk.fad import FrechetAudioDistance  # noqa: PLC0415
    from fadtk.model_loader import get_all_models  # noqa: PLC0415
    torch.set_num_threads(int(os.environ.get("RI039_THREADS", "8")))
    write_json_atomic(out / "RESOLVED-CONFIG-fad.json", cfg_dict(cfg))
    write_inputs(out, "fad", [Path(args.config), Path(__file__)], {"overrides": args.set, "fadin": str(root)})
    systems = sorted(p.name for p in root.iterdir() if p.is_dir() and any(p.glob("*.flac")))
    ref = root / "ref"
    if "ref" not in systems:
        raise FileNotFoundError(f"no reference set at {ref}")
    models = {m.name: m for m in get_all_models() if m.name in cfg.fad["models"]}
    res: dict = {"systems": systems, "n_files": {s: len(list((root / s).glob("*.flac"))) for s in systems}, "models": {}}
    total = len(models) * len(systems)
    k = 0
    for mname in cfg.fad["models"]:
        ml = models[mname]
        fad = FrechetAudioDistance(ml, audio_load_worker=4, load_model=True)
        t0 = time.perf_counter()
        for s in systems:
            d = root / s
            shutil.rmtree(d / "stats" / ml.name, ignore_errors=True)  # stats are recomputed from the current files
            for f in sorted(d.glob("*.flac")):
                fad.cache_embedding_file(f)
            k += 1
            write_progress(k, total, f"FAD embeddings {mname} {s}", "systems")
        emb_sec = time.perf_counter() - t0
        mres: dict = {"embed_sec": emb_sec, "fad": {}, "fad_inf": {}}
        if not cfg.fad.get("scores", True):  # embeddings only (report/fad_analysis.py computes FAD-inf from them)
            res["models"][mname] = mres
            del fad
            torch.cuda.empty_cache()
            continue
        for s in systems:
            files = sorted((root / s).glob("*.flac"))
            mres["fad"][s] = float(fad.score(ref, root / s))
            if s != "ref":
                np.random.seed(0)
                r = fad.score_inf(ref, files, steps=int(cfg.fad["inf_steps"]), min_n=int(cfg.fad["inf_min_n"]))
                mres["fad_inf"][s] = {"score": float(r.score), "slope": float(r.slope), "r2": float(r.r2)}
        pairs = {}
        for s in systems:
            if s.endswith("_s0") and (root / (s[:-1] + "1")).is_dir():
                pairs[f"{s}|{s[:-1]}1"] = float(fad.score(root / s, root / (s[:-1] + "1")))
        mres["gen_vs_gen"] = pairs
        res["models"][mname] = mres
        print(f"[fad] {mname}: " + json.dumps({s: round(v, 4) for s, v in mres["fad"].items()}), flush=True)
        del fad
        torch.cuda.empty_cache()
    write_json_atomic(out / ("fad.json" if not args.fadin else "fad-smoke.json"), res)
    if args.completion:
        write_json_atomic(Path(args.completion), {"status": "complete", "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    finish(0)


if __name__ == "__main__":
    main()
