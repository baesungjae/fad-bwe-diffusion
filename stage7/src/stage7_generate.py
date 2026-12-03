#!/usr/bin/env python3
"""RI-039 Stage 7 (a): AudioSR posterior samples on VCTK 16 kHz -> 48 kHz (envs/audiosr, inference only).

  measure : seconds/sample and peak GPU memory for each gen_batch in cfg.measure (writes measure.json)
  run     : cfg.audiosr.runs; K samples per clip, written as raw AudioSR output (peak 0.5) FLAC + per-clip json.
            Resumes per clip (a clip counts as done when all its sample files exist).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage7_common import (StopFlag, cfg_dict, clip_items, finish, load_config, load_ref, make_input,  # noqa: E402
                           write_audio_atomic, write_inputs, write_json_atomic, write_progress)


class AudioSRSampler:
    def __init__(self, model_name: str, device: torch.device) -> None:
        # Same steps as audiosr.pipeline.build_model, except the 6.2 GB checkpoint is read on the CPU:
        # build_model uses map_location=<gpu>, which puts checkpoint + model on an 11 GB card at once (OOM).
        from audiosr.latent_diffusion.models.ddpm import LatentDiffusion  # noqa: PLC0415
        from audiosr.utils import default_audioldm_config, download_checkpoint  # noqa: PLC0415
        self.ckpt = Path(download_checkpoint(model_name))
        config = default_audioldm_config(model_name)
        config["model"]["params"]["device"] = device
        model = LatentDiffusion(**config["model"]["params"])
        state = torch.load(self.ckpt, map_location="cpu")
        missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)  # strict=False as upstream
        self.load_report = {"missing": len(missing), "unexpected": len(unexpected)}
        del state
        self.model = model.eval().to(device)
        self.device = device
        self.tmpdir = Path(tempfile.mkdtemp(prefix="ri039s7_"))

    def sample(self, x16: np.ndarray, sr_in: int, k: int, seed: int, guidance: float, steps: int, eta: float) -> np.ndarray:
        """k independent samples for one observation in a single batch -> [k, T48] float32 (AudioSR peak-0.5 scale)."""
        from audiosr.pipeline import make_batch_for_super_resolution, seed_everything  # noqa: PLC0415
        f = self.tmpdir / "in.wav"
        sf.write(str(f), x16, sr_in, subtype="FLOAT")
        seed_everything(int(seed))  # also fixes AudioSR's random low-pass filter type for the condition
        batch, duration = make_batch_for_super_resolution(str(f))
        for key, v in list(batch.items()):
            if isinstance(v, torch.Tensor):
                batch[key] = torch.cat([v] * k, dim=0)
        with torch.no_grad():
            wav = self.model.generate_batch(batch, unconditional_guidance_scale=guidance, ddim_steps=steps,
                                            ddim_eta=eta, duration=duration)
        return np.asarray(wav, dtype=np.float32).reshape(k, -1)


def measure(cfg, out: Path, sampler: AudioSRSampler, dev: torch.device) -> dict:
    items = clip_items(cfg, "eval")[: int(cfg.measure["n_clips"])]
    xs = [make_input(cfg, load_ref(cfg, "eval", it["id"])) for it in items]
    a = cfg.audiosr
    sampler.sample(xs[0], cfg.in_sr, 1, 1, float(cfg.measure["guidance"]), int(a["ddim_steps"]), float(a["ddim_eta"]))  # warm-up
    rows = []
    for gb in cfg.measure["gen_batches"]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i, x in enumerate(xs):
                sampler.sample(x, cfg.in_sr, int(gb), 7 + i, float(cfg.measure["guidance"]), int(a["ddim_steps"]), float(a["ddim_eta"]))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            row = {"gen_batch": gb, "ok": True, "sec_per_sample": dt / (len(xs) * gb), "sec_per_clip_batch": dt / len(xs),
                   "peak_alloc_gib": torch.cuda.max_memory_allocated(dev) / 2**30,
                   "peak_reserved_gib": torch.cuda.max_memory_reserved(dev) / 2**30}
        except torch.OutOfMemoryError as e:  # noqa: PERF203
            row = {"gen_batch": gb, "ok": False, "error": str(e).splitlines()[0][:300]}
        free, total = torch.cuda.mem_get_info(dev)
        row["device_free_gib_after"], row["device_total_gib"] = free / 2**30, total / 2**30
        print("[measure]", json.dumps(row), flush=True)
        rows.append(row)
    res = {"clips": [it["id"] for it in items], "clip_sec": [len(x) / cfg.in_sr for x in xs], "ddim_steps": a["ddim_steps"], "rows": rows}
    write_json_atomic(out / "measure.json", res)
    return res


def resolve_gen_batch(cfg, out: Path) -> int:
    gb = cfg.audiosr["gen_batch"]
    if gb != "auto":
        return int(gb)
    rows = [r for r in json.loads((out / "measure.json").read_text(encoding="utf-8"))["rows"] if r.get("ok")]
    if not rows:
        raise RuntimeError("measure.json has no successful gen_batch")
    best = min(rows, key=lambda r: r["sec_per_sample"])
    write_json_atomic(out / "gen_batch-choice.json", {"chosen": best["gen_batch"], "rows": rows})
    return int(best["gen_batch"])


def run(cfg, out: Path, sampler: AudioSRSampler, shard: tuple[int, int] = (0, 1)) -> bool:
    a = cfg.audiosr
    gb = resolve_gen_batch(cfg, out)
    items = clip_items(cfg, "eval")
    total = sum(r.samples * min(r.n_clips, len(items)) for r in cfg.runs)
    done = 0
    stop = StopFlag()
    t_start = time.perf_counter()
    n_new = 0
    for ri, r in enumerate(cfg.runs):
        rdir = out / "audiosr" / r.name
        for ci, it in enumerate(items[: r.n_clips]):
            if ci % shard[1] != shard[0]:  # clip-level sharding across GPUs; seeds depend only on (run, clip)
                continue
            cdir = rdir / it["id"]
            files = [cdir / f"s{j}.flac" for j in range(r.samples)]
            if all(f.is_file() for f in files):
                done += r.samples
                continue
            if stop.stop:
                return False
            x16 = make_input(cfg, load_ref(cfg, "eval", it["id"]))
            n48 = int(round(len(x16) * cfg.out_sr / cfg.in_sr))
            meta = {"clip": it["id"], "run": r.name, "guidance": r.guidance, "ddim_steps": a["ddim_steps"],
                    "ddim_eta": a["ddim_eta"], "chunks": []}
            j = 0
            chunk = 0
            while j < r.samples:
                k = min(gb, r.samples - j)
                seed = int(a["seed"]) + 1_000_000 * ri + 1000 * ci + chunk
                if all(f.is_file() for f in files[j : j + k]):
                    j += k
                    chunk += 1
                    continue
                ys = sampler.sample(x16, cfg.in_sr, k, seed, r.guidance, int(a["ddim_steps"]), float(a["ddim_eta"]))
                for q in range(k):
                    write_audio_atomic(files[j + q], ys[q, :n48], cfg.out_sr)
                meta["chunks"].append({"seed": seed, "samples": list(range(j, j + k))})
                j += k
                chunk += 1
                n_new += k
            write_json_atomic(cdir / "meta.json", meta)
            done += r.samples
            el = time.perf_counter() - t_start
            write_progress(done, total, f"AudioSR {r.name} {ci + 1}/{min(r.n_clips, len(items))} ({el / max(n_new, 1):.2f}s/sample)", "samples")
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["measure", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], help="dotted.key=json override")
    ap.add_argument("--completion", default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: generate only clips with index %% n == i")
    args = ap.parse_args()
    from stage7_common import cuda_setup  # noqa: PLC0415
    cuda_setup()
    shard = tuple(int(v) for v in args.shard.split("/"))
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("RI039_THREADS", "8")))
    dev = torch.device("cuda:0")
    write_json_atomic(out / f"RESOLVED-CONFIG-generate-{args.mode}.json", cfg_dict(cfg))
    sampler = AudioSRSampler(cfg.audiosr["model"], dev)
    write_inputs(out, f"generate-{args.mode}", [Path(args.config), Path(__file__), Path(__file__).with_name("stage7_common.py"),
                                                 sampler.ckpt, Path(cfg.data_dir) / "manifest.json"],
                 {"overrides": args.set, "state_dict_load": sampler.load_report})
    if args.mode == "measure":
        res = measure(cfg, out, sampler, dev)
        ok = True
        summary = res
    else:
        ok = run(cfg, out, sampler, shard)
        summary = {"complete": ok}
    if ok and args.completion:
        write_json_atomic(Path(args.completion), {"status": "complete", "mode": args.mode, "summary": summary,
                                                  "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    finish(0)


if __name__ == "__main__":
    main()
