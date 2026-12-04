#!/usr/bin/env python3
"""RI-039 Stage 7 (b,c): baselines + full-reference scoring (ri016 env, frozen models only).

  baselines : sinc16k (no restoration), flashsr (YatharthS/FlashSR HierSpeech++ upsampler, deterministic),
              mfsr (ClearVoice MossFormer2_SR_48K, deterministic) -> out/base/<sys>/<clip>.flac
  score     : every system on every eval clip -> scores.jsonl (resumes per clip), plus gain-matched audio
              for FAD -> out/fadin/<system>/<clip>.flac
              --shard i/n scores only clips with index % n == i -> scores-{i}of{n}.jsonl, fadin/clipped-{i}of{n}.json
              (every clip is scored independently and deterministically, so shards give the same rows)
  merge     : --shards n joins the shard files -> scores.jsonl in clip order and fadin/clipped.json
Systems scored: baselines, alt (same speaker, other utterance: ignores the source), AudioSR samples s0..s{K-1}
per run, waveform means mean{N} and magnitude means magmean{N} of the first N samples.
All outputs get the same observed-band least-squares gain (stage7_common.band_gain) before scoring.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

_R = os.environ.get("RI039_ROOT", str(Path(__file__).resolve().parents[2]))  # repository root by default; optional extra packages (pydeps/) and external baseline models (ext_models/) live under it
for p in (f"{_R}/pydeps", f"{_R}/ext_pydeps", f"{_R}/ext_models/FlashSR", f"{_R}/src"):
    if p not in sys.path:
        sys.path.insert(0, p)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from stage7_common import (StopFlag, alt_for, band_gain, cfg_dict, clip_items, finish, fit_len, load_config,  # noqa: E402
                           load_ref, make_input, resamp, write_audio_atomic, write_inputs, write_json_atomic,
                           write_progress)

N_FFT, HOP = 2048, 512


class Baselines:
    def __init__(self, dev: torch.device, names: list[str]) -> None:
        self.dev = dev
        if "flashsr" in names:
            from FastAudioSR import FASR  # noqa: PLC0415
            self.fasr = FASR(f"{_R}/ext_models/FlashSR/upsampler.pth")
            self.fasr.model.to(dev).eval()
        if "mfsr" not in names:
            return
        from clearvoice import ClearVoice  # noqa: PLC0415
        cwd = os.getcwd()
        try:
            os.chdir(os.environ.get("RI039_CLEARVOICE_DIR", _R))  # ClearVoice caches its checkpoints under the cwd
            self.cv_sr = ClearVoice(task="speech_super_resolution", model_names=["MossFormer2_SR_48K"])
            net = self.cv_sr.models[0]
            for sub in (net.model if isinstance(net.model, list) else [net.model]):
                sub.eval()
        finally:
            os.chdir(cwd)

    @torch.inference_mode()
    def flashsr(self, x16: np.ndarray) -> np.ndarray:
        return self.fasr.model(torch.from_numpy(x16)[None, None, :].to(self.dev)).squeeze().float().cpu().numpy()

    def mfsr(self, x16: np.ndarray) -> np.ndarray:
        # same convention as stage5 (_run_cv): MossFormer2_SR_48K takes the band-limited 48 kHz signal, no audio_norm
        from clearvoice.utils.decode import decode_one_audio  # noqa: PLC0415
        net = self.cv_sr.models[0]
        x48 = resamp(x16, 16000, 48000).astype(np.float64)
        with torch.no_grad():
            y = decode_one_audio(net.model, net.device, x48.astype(np.float32)[None, :], net.args)
        return np.asarray(y, dtype=np.float32).reshape(-1)[: len(x48)]


def run_baselines(cfg, out: Path, dev: torch.device) -> bool:
    items = clip_items(cfg, "eval")
    names = [s for s in cfg.baselines if s in ("sinc16k", "flashsr", "mfsr")]
    b = Baselines(dev, names)  # loads only the models of the requested baselines
    stop = StopFlag()
    timing: dict[str, float] = {s: 0.0 for s in names}
    for ci, it in enumerate(items):
        if stop.stop:
            return False
        x16 = None
        for s in names:
            f = out / "base" / s / f"{it['id']}.flac"
            if f.is_file():
                continue
            if x16 is None:
                x16 = make_input(cfg, load_ref(cfg, "eval", it["id"]))
            n48 = len(x16) * (cfg.out_sr // cfg.in_sr)
            t0 = time.perf_counter()
            y = resamp(x16, cfg.in_sr, cfg.out_sr) if s == "sinc16k" else getattr(b, s)(x16)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            timing[s] += time.perf_counter() - t0
            write_audio_atomic(f, np.clip(fit_len(y, n48), -1, 1), cfg.out_sr)
        write_progress(ci + 1, len(items), "baseline outputs", "clips")
    write_json_atomic(out / "base" / "timing.json", timing)
    return True


def mag_mean(ys: list[np.ndarray]) -> np.ndarray:
    specs = [librosa.stft(y, n_fft=N_FFT, hop_length=HOP) for y in ys]
    mag = np.mean([np.abs(s) for s in specs], axis=0)
    return librosa.istft(mag * np.exp(1j * np.angle(specs[0])), hop_length=HOP, length=len(ys[0])).astype(np.float32)


def systems_for_clip(cfg, out: Path, it: dict[str, Any], ci: int, alts: dict[str, list[str]], ref: np.ndarray,
                     x16: np.ndarray) -> dict[str, np.ndarray]:
    n = len(ref)
    sys_out: dict[str, np.ndarray] = {}
    for s in cfg.baselines:
        if s == "alt":
            pool = alts[it["speaker"]]
            sys_out["alt"] = fit_len(load_ref(cfg, "alt", pool[ci % len(pool)]), n)
        else:
            y, _ = sf.read(str(out / "base" / s / f"{it['id']}.flac"), dtype="float32")
            sys_out[s] = fit_len(y, n)
    for r in cfg.runs:
        if ci >= r.n_clips:
            continue
        cdir = out / "audiosr" / r.name / it["id"]
        ys = [fit_len(sf.read(str(cdir / f"s{j}.flac"), dtype="float32")[0], n) for j in range(r.samples)]
        ys = [y * band_gain(cfg, y, x16) for y in ys]  # gain each sample before averaging
        for j, y in enumerate(ys):
            sys_out[f"asr_{r.name}_s{j}"] = y
        for m in cfg.means:
            if m <= r.samples and m > 1:
                sys_out[f"asr_{r.name}_mean{m}"] = np.mean(ys[:m], axis=0).astype(np.float32)
                sys_out[f"asr_{r.name}_magmean{m}"] = fit_len(mag_mean(ys[:m]), n)
    return sys_out


def fad_systems(cfg) -> list[str]:
    """Systems that get gain-matched audio for FAD (one file per clip each)."""
    names = ["ref"] + list(cfg.baselines)
    for r in cfg.runs:
        names += [f"asr_{r.name}_s0"] + ([f"asr_{r.name}_s1"] if r.samples > 1 else [])
        names += [f"asr_{r.name}_{k}{m}" for m in cfg.means if 1 < m <= r.samples for k in ("mean", "magmean")]
    return names


def run_score(cfg, out: Path, dev: torch.device, shard: tuple[int, int] = (0, 1)) -> bool:
    from ri039_eval_common import FullScorer  # noqa: PLC0415
    items = clip_items(cfg, "eval")
    alts = alt_for(cfg)
    scorer = FullScorer(dev)
    si, sn = shard
    tag = "" if sn == 1 else f"-{si}of{sn}"
    sfile = out / f"scores{tag}.jsonl"
    n_mine = sum(1 for ci in range(len(items)) if ci % sn == si)
    done_ids: set[str] = set()
    if sfile.is_file():
        for line in sfile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["clip"])
    fad_names = set(fad_systems(cfg))
    stop = StopFlag()
    t0 = time.perf_counter()
    n_new = 0
    cfile = out / "fadin" / f"clipped{tag}.json"
    clipped: dict[str, list[int]] = json.loads(cfile.read_text()) if sn > 1 and cfile.is_file() else {}
    with open(sfile, "a", encoding="utf-8") as fo:
        for ci, it in enumerate(items):
            if ci % sn != si or it["id"] in done_ids:
                continue
            if stop.stop:
                return False
            ref = load_ref(cfg, "eval", it["id"])
            x16 = make_input(cfg, ref)
            sys_out = systems_for_clip(cfg, out, it, ci, alts, ref, x16)
            if not sys_out:  # beyond every run's n_clips and no baselines: nothing to score, keep ref out of the FAD set
                continue
            prep = scorer.prepare(ref, cfg.out_sr)
            rows = {}
            for name, y in sys_out.items():
                if not name.startswith("asr_"):
                    y = y * band_gain(cfg, y, x16, mode="rms" if name == "alt" else "ls")
                    sys_out[name] = y
                rows[name] = scorer.score(prep, y)
            for name in fad_names:
                y = ref if name == "ref" else sys_out.get(name)
                if y is None:
                    continue
                if float(np.max(np.abs(y))) > 0.999:
                    clipped.setdefault(name, []).append(ci)
                write_audio_atomic(out / "fadin" / name / f"{it['id']}.flac", np.clip(y, -1, 1), cfg.out_sr)
            fo.write(json.dumps({"clip": it["id"], "speaker": it["speaker"], "idx": ci, "scores": rows}) + "\n")
            fo.flush()
            os.fsync(fo.fileno())
            n_new += 1
            if sn > 1:
                write_json_atomic(cfile, clipped)  # clip indices, so a resumed shard and the merge keep exact counts
            write_progress(len(done_ids) + n_new, n_mine,
                           f"scoring {len(done_ids) + n_new}/{n_mine} ({(time.perf_counter() - t0) / n_new:.1f}s/clip)", "clips")
    if sn == 1:
        write_json_atomic(cfile, {k: len(v) for k, v in clipped.items()})
    else:
        write_json_atomic(cfile, clipped)
    return True


def run_merge(cfg, out: Path, n: int) -> bool:
    """Join shard outputs: rows sorted by clip index (the single-process file order), clip counts per system in the
    order a single process would first meet them."""
    rows, hits = [], []
    for i in range(n):
        f = out / f"scores-{i}of{n}.jsonl"
        rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        for k, v in json.loads((out / "fadin" / f"clipped-{i}of{n}.json").read_text()).items():
            hits += [(ci, k) for ci in v]
    rows.sort(key=lambda r: r["idx"])
    if len({r["clip"] for r in rows}) != len(rows):
        raise SystemExit("duplicate clips across shards")
    tmp = out / "scores.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(out / "scores.jsonl")
    clipped: dict[str, int] = {}
    for _, k in sorted(hits):
        clipped[k] = clipped.get(k, 0) + 1
    write_json_atomic(out / "fadin" / "clipped.json", clipped)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baselines", "score", "merge"])
    ap.add_argument("--shard", default="0/1", help="i/n: score clips with index %% n == i (score mode)")
    ap.add_argument("--shards", type=int, default=0, help="number of shards to join (merge mode)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--completion", default=None)
    args = ap.parse_args()
    from stage7_common import cuda_setup  # noqa: PLC0415
    cuda_setup()
    cfg = load_config(args.config, args.set)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("RI039_THREADS", "8")))
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    write_json_atomic(out / f"RESOLVED-CONFIG-score-{args.mode}.json", cfg_dict(cfg))
    write_inputs(out, f"score-{args.mode}", [Path(args.config), Path(__file__), Path(__file__).with_name("stage7_common.py"),
                                              Path(__file__).with_name("ri039_eval_common.py"), Path(cfg.data_dir) / "manifest.json"],
                 {"overrides": args.set})
    if args.mode == "merge":
        ok = run_merge(cfg, out, args.shards)
    elif args.mode == "baselines":
        ok = run_baselines(cfg, out, dev)
    else:
        si, sn = (int(v) for v in args.shard.split("/"))
        ok = run_score(cfg, out, dev, (si, sn))
    if ok and args.completion:
        write_json_atomic(Path(args.completion), {"status": "complete", "mode": args.mode,
                                                  "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    finish(0)


if __name__ == "__main__":
    main()
