#!/usr/bin/env python3
"""RI-039 Stage 7 (a): AudioSR posterior samples on VCTK 16 kHz -> 48 kHz (envs/audiosr, inference only).

  measure : seconds/sample and peak GPU memory for each gen_batch in cfg.measure (writes measure.json)
  run     : cfg.audiosr.runs; K samples per clip, written as raw AudioSR output (peak 0.5) FLAC + per-clip json.
            Resumes per clip (a clip counts as done when all its sample files exist).
Optional sampler settings in cfg.audiosr (all off by default; the default is audiosr's own generate_batch in FP32):
  sampler "own"   : batched sampling that keeps each sample's seed (AudioSRSampler.sample_seeds)
  batch_size      : samples per batch with sampler "own"
  bf16_unet       : bf16 autocast for the UNet calls (sampler "own")
  bf16_decode     : bf16 autocast for the VAE decoder and the vocoder (sampler "own")
Each run writes gen-stats-<shard>.json (sampling seconds per sample, peak GPU memory).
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

    def sample_seeds(self, x16: np.ndarray, sr_in: int, seeds: list[int], guidance: float, steps: int, eta: float,
                     bf16_unet: bool = False, bf16_decode: bool = False) -> np.ndarray:
        """Batched sampling that keeps every sample's seed: len(seeds) samples -> [k, T48] float32.

        Sample j matches sample() called with k=1 and seed seeds[j]: its batch (random low-pass filter type) and
        condition are built exactly as in that call, after seed_everything(seeds[j]); the CUDA generator state
        reached at that point becomes the sample's own torch.Generator, which then draws x_T and the per-step DDIM
        noise with the same shapes and order as audiosr's DDIM sampler (LatentDiffusion.generate_batch,
        DDIMSampler.ddim_sampling / p_sample_ddim, re-implemented here with the noise passed in). Remaining
        differences come only from batched kernels and, when enabled, bf16 autocast of the UNet (bf16_unet) or of
        the VAE decoder and vocoder (bf16_decode). DDIM arithmetic stays in FP32.
        """
        from audiosr.latent_diffusion.models.ddim import DDIMSampler  # noqa: PLC0415
        from audiosr.latent_diffusion.models.ddpm import DDPM  # noqa: PLC0415
        from audiosr.pipeline import make_batch_for_super_resolution, seed_everything  # noqa: PLC0415
        m = self.model
        f = self.tmpdir / "in.wav"
        sf.write(str(f), x16, sr_in, subtype="FLOAT")
        batches, conds, unconds, gens = [], [], [], []
        with torch.no_grad():
            for seed in seeds:
                seed_everything(int(seed))
                batch, duration = make_batch_for_super_resolution(str(f))
                z, c = m.get_input(batch, m.first_stage_key, unconditional_prob_cfg=0.0)
                m.latent_t_size = z.size(-2)
                c = m.filter_useful_cond_dict(c)
                uc = None
                if guidance != 1.0:
                    uc = {key: m.cond_stage_models[m.cond_stage_model_metadata[key]["model_idx"]]
                          .get_unconditional_condition(1) for key in m.cond_stage_model_metadata}
                g = torch.Generator(device=self.device)
                g.set_state(torch.cuda.get_rng_state(self.device))
                batches.append(batch)
                conds.append(c)
                unconds.append(uc)
                gens.append(g)
            k = len(seeds)
            batch = {key: (torch.cat([b[key] for b in batches], dim=0) if isinstance(v, torch.Tensor) else v)
                     for key, v in batches[0].items()}
            c = _cat_tree(conds)
            uc = _cat_tree(unconds) if guidance != 1.0 else None
            sampler = DDIMSampler(m, device=self.device)
            sampler.make_schedule(ddim_num_steps=steps, ddim_eta=eta, verbose=False)
            shape1 = (1, m.channels, m.latent_t_size, m.latent_f_size)
            noise = lambda: torch.cat([torch.randn(shape1, generator=g, device=self.device) for g in gens])  # noqa: E731
            x = noise()
            timesteps = sampler.ddim_timesteps
            total = timesteps.shape[0]
            amp = torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_unet, cache_enabled=False)
            for i, step in enumerate(np.flip(timesteps)):
                index = total - i - 1
                t = torch.full((k,), step, device=self.device, dtype=torch.long)
                with amp:
                    out_c = m.apply_model(x, t, c)
                    out = out_c if uc is None else m.apply_model(x, t, uc)
                out_c, out = out_c.float(), out.float()
                model_output = out_c if uc is None else out + guidance * (out_c - out)
                e_t = m.predict_eps_from_z_and_v(x, t, model_output) if m.parameterization == "v" else model_output
                full = lambda arr: torch.full((k, 1, 1, 1), arr[index], device=self.device)  # noqa: E731
                a_t, a_prev = full(sampler.ddim_alphas), full(sampler.ddim_alphas_prev)
                sigma_t, sq1m = full(sampler.ddim_sigmas), full(sampler.ddim_sqrt_one_minus_alphas)
                if m.parameterization != "v":
                    pred_x0 = (x - sq1m * e_t) / a_t.sqrt()
                else:
                    pred_x0 = m.predict_start_from_z_and_v(x, t, model_output)
                dir_xt = (1.0 - a_prev - sigma_t ** 2).sqrt() * e_t
                x = a_prev.sqrt() * pred_x0 + dir_xt + sigma_t * noise()
            dec = torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_decode, cache_enabled=False)
            with dec:
                mel = m.decode_first_stage(x)
            mel = m.mel_replace_ops(mel.float(), DDPM.get_input(m, batch, "lowpass_mel"))
            with dec:  # = mel_spectrogram_to_waveform(mel, save=False), with the output cast back to FP32
                wav = m.first_stage_model.vocoder((mel.squeeze(1) if mel.dim() == 4 else mel).permute(0, 2, 1))
            wav = wav.float().cpu().numpy()
        wav = m.postprocessing(np.asarray(wav, dtype=np.float32), DDPM.get_input(m, batch, "waveform_lowpass"))
        wav = 0.5 * wav / np.max(np.abs(wav), axis=-1)[..., None]
        wav = wav - np.mean(wav, axis=-1)[..., None]
        return np.asarray(wav, dtype=np.float32).reshape(k, -1)


def _cat_tree(items: list):
    """Concatenate along the batch axis per leaf, for the condition formats of generate_batch (tensor, list, dict)."""
    first = items[0]
    if isinstance(first, torch.Tensor):
        return torch.cat(items, dim=0)
    if isinstance(first, list):
        return [_cat_tree([it[i] for it in items]) for i in range(len(first))]
    if isinstance(first, dict):
        return {key: _cat_tree([it[key] for it in items]) for key in first}
    return first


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
    t_sample = 0.0
    torch.cuda.reset_peak_memory_stats()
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
            if a.get("sampler", "library") == "own":  # per-sample seeds as with gen_batch 1, sampled in batches
                bs = int(a.get("batch_size", 1))
                for j0 in range(0, r.samples, bs):
                    js = [q for q in range(j0, min(j0 + bs, r.samples)) if not files[q].is_file()]
                    if not js:
                        continue
                    seeds = [int(a["seed"]) + 1_000_000 * ri + 1000 * ci + q for q in js]
                    t0 = time.perf_counter()
                    ys = sampler.sample_seeds(x16, cfg.in_sr, seeds, r.guidance, int(a["ddim_steps"]), float(a["ddim_eta"]),
                                              bool(a.get("bf16_unet", False)), bool(a.get("bf16_decode", False)))
                    t_sample += time.perf_counter() - t0
                    for q, j_ in enumerate(js):
                        write_audio_atomic(files[j_], ys[q, :n48], cfg.out_sr)
                        meta["chunks"].append({"seed": seeds[q], "samples": [j_]})
                    n_new += len(js)
                j = r.samples
            while j < r.samples:
                k = min(gb, r.samples - j)
                seed = int(a["seed"]) + 1_000_000 * ri + 1000 * ci + chunk
                if all(f.is_file() for f in files[j : j + k]):
                    j += k
                    chunk += 1
                    continue
                t0 = time.perf_counter()
                ys = sampler.sample(x16, cfg.in_sr, k, seed, r.guidance, int(a["ddim_steps"]), float(a["ddim_eta"]))
                t_sample += time.perf_counter() - t0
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
    write_json_atomic(out / f"gen-stats-{shard[0]}of{shard[1]}.json", {
        "samples_new": n_new, "sampling_sec": t_sample, "sec_per_sample": t_sample / max(n_new, 1),
        "wall_sec": time.perf_counter() - t_start, "peak_alloc_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
        "sampler": a.get("sampler", "library"), "batch_size": int(a.get("batch_size", 1)),
        "bf16_unet": bool(a.get("bf16_unet", False)), "bf16_decode": bool(a.get("bf16_decode", False))})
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
