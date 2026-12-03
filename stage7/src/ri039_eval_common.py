"""Shared zero-shot evaluation helpers for RI-039 Stage 5/6 (frozen G1-v1 / G1-v2 checkpoints, no training)."""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal as sp_sig
from scipy.stats import kendalltau, spearmanr

import metrics_baseline

# Project root (checkpoints of the optional G1 scorer live under ROOT/runs). Override with RI039_ROOT.
ROOT = Path(os.environ.get("RI039_ROOT", Path(__file__).resolve().parents[2]))  # default: repository root
# The G1 learned scorer (ri039_metric, not part of this repository) is optional and not used in the report.
WITH_G1 = os.environ.get("RI039_WITH_G1", "0") == "1"
if WITH_G1:
    from ri039_metric.config import ModelConfig
    from ri039_metric.features import extract_band_and_landmarks
    from ri039_metric.model import TrapGuidedRefMetric
    from ri039_metric.state import load_checkpoint, load_trainable_state_dict

RI_RUNS = {
    "g1v1_fa": "ri039-g1-folda",
    "g1v1_fb": "ri039-g1-foldb",
    "g1v1_full": "ri039-g1-full",
    "g1v2_fa": "ri039-g1v2-folda",
    "g1v2_fb": "ri039-g1v2-foldb",
    "g1v2_full": "ri039-g1v2-full",
}

# +1: higher is better, -1: lower is better
METRIC_DIR: dict[str, int] = {
    "lsd_full": -1,
    "lsd_hf": -1,
    "sisdr_db": +1,
    "gompsnr_db": +1,
    "pesq_wb": +1,
    "cdpam_dist": -1,
    "ri_g1v1_full": -1,
    "ri_g1v1_oof": -1,
    "ri_g1v2_oof": -1,
    "ri_g1v2_full": -1,
}
METRIC_LABEL: dict[str, str] = {
    "lsd_full": "LSD (full band)",
    "lsd_hf": "LSD (above 4 kHz)",
    "sisdr_db": "SI-SDR",
    "gompsnr_db": "GOMPSNR",
    "pesq_wb": "PESQ-WB",
    "cdpam_dist": "CDPAM",
    "ri_g1v1_full": "RI-039 G1-v1 (Full)",
    "ri_g1v1_oof": "G1-v1 (fold mean)",
    "ri_g1v2_oof": "G1-v2 (fold mean)",
    "ri_g1v2_full": "RI-039 G1-v2 (Full)",
}


def write_progress(completed: int, total: int, label: str, unit: str = "items") -> None:
    pfile = os.environ.get("RI039_PROGRESS_FILE")
    if not pfile:
        return
    p = Path(pfile)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {
                "completed": completed,
                "total": total,
                "unit": unit,
                "label": label,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tmp.replace(p)


def mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1) if x.shape[0] > x.shape[1] else x.mean(axis=0)
    return x.astype(np.float32, copy=False)


def resamp(x: np.ndarray, s0: int, s1: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if s0 == s1:
        return x
    g = math.gcd(int(s0), int(s1))
    return sp_sig.resample_poly(x, int(s1) // g, int(s0) // g).astype(np.float32)


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y))).astype(np.float32)


class RIScorer:
    """Frozen RI-039 G1-v1/G1-v2 ensemble; computes shared WavLM + STFT features once across all 6 heads."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.models: dict = {}
        shared_ssl = None
        for key, run in RI_RUNS.items():
            ckpt = load_checkpoint(ROOT / "runs" / run / "checkpoints" / "latest.pt", map_location=device)
            mod = TrapGuidedRefMetric(ModelConfig(**ckpt["cfg"]["model"])).to(device).eval()
            load_trainable_state_dict(mod, ckpt["ema"])
            if shared_ssl is None:
                shared_ssl = mod.ssl
            else:
                mod.ssl = shared_ssl
            self.models[key] = mod
        assert shared_ssl is not None
        self.shared_ssl = shared_ssl
        self.checkpoints = {k: str(ROOT / "runs" / v / "checkpoints" / "latest.pt") for k, v in RI_RUNS.items()}

    @torch.inference_mode()
    def encode_all(self, wav: np.ndarray, sr: int) -> dict[str, dict[str, torch.Tensor]]:
        x = torch.from_numpy(np.ascontiguousarray(wav, dtype=np.float32))[None, :].to(self.device)
        ln = torch.tensor([len(wav)], device=self.device, dtype=torch.long)
        ssl_states = self.shared_ssl.extract_16k_layers(x, sr)
        bf_cache: dict[tuple[int, int, bool], dict[str, torch.Tensor]] = {}
        out: dict[str, dict[str, torch.Tensor]] = {}
        for key, mod in self.models.items():
            bkey = (mod.cfg.band_width_hz, mod.cfg.max_freq_hz, bool(mod.cfg.use_breath_floor_decomp))
            if bkey not in bf_cache:
                bf_cache[bkey] = extract_band_and_landmarks(
                    x, ln, sr, band_width_hz=bkey[0], max_freq_hz=bkey[1], perceptual_floor=bkey[2]
                )
            bf = bf_cache[bkey]
            t_common = min(bf["band_feats"].shape[1], ssl_states.shape[2])
            w_layer = torch.softmax(mod.layer_logits, dim=0)[None, :, None, None]
            ssl_mix = (ssl_states[:, :, :t_common, :].to(w_layer.dtype) * w_layer).sum(dim=1)
            z_ssl = mod.ssl_proj(ssl_mix)
            band_feats = bf["band_feats"][:, :t_common]
            if mod.fullband is not None:
                z_band = mod.fullband(band_feats, bf["valid_band_mask"])
                z = mod.fuse(torch.cat([z_ssl, z_band], dim=-1))
            else:
                z = mod.fuse(z_ssl)
            z = F.normalize(z.to(torch.float32), dim=-1)
            out[key] = {
                "z": z,
                "band_feats": band_feats,
                "valid_band_mask": bf["valid_band_mask"],
                "frame_mask": bf["frame_mask"][:, :t_common],
                "burst_mass": bf["burst_mass"][:, :t_common],
                "closure_mass": bf["closure_mass"][:, :t_common],
                "speech_active": bf["speech_active"][:, :t_common],
                "breath_mass": bf["breath_mass"][:, :t_common],
                "floor_level": bf["floor_level"],
            }
        return out

    @torch.inference_mode()
    def score_encoded(self, ref_enc: dict[str, dict[str, torch.Tensor]], deg_enc: dict[str, dict[str, torch.Tensor]]) -> dict[str, float]:
        raw = {
            k: float(mod.distance_from_encoded(ref_enc[k], deg_enc[k])["dist"].float().cpu().item())
            for k, mod in self.models.items()
        }
        return {
            "ri_g1v1_full": raw["g1v1_full"],
            "ri_g1v1_oof": 0.5 * (raw["g1v1_fa"] + raw["g1v1_fb"]),
            "ri_g1v2_full": raw["g1v2_full"],
            "ri_g1v2_oof": 0.5 * (raw["g1v2_fa"] + raw["g1v2_fb"]),
        }

    @torch.inference_mode()
    def pair(self, ref: np.ndarray, deg: np.ndarray, sr: int) -> dict[str, float]:
        m = min(len(ref), len(deg))
        return self.score_encoded(self.encode_all(ref[:m], sr), self.encode_all(deg[:m], sr))


class FullScorer:
    """Baseline full-reference metrics + RI-039 on the native sample rate of the reference."""

    def __init__(self, device: torch.device) -> None:
        self.base = metrics_baseline.BaselineScorer(use_cdpam=True, device=str(device))
        self.ri = RIScorer(device) if WITH_G1 else None

    def prepare(self, ref: np.ndarray, sr: int) -> dict[str, Any]:
        ri_ref = self.ri.encode_all(ref, sr) if self.ri is not None else None
        return {"ctx": self.base.prepare_reference(ref, sr), "ri_ref": ri_ref, "ref": ref, "sr": sr}

    def score(self, prep: dict[str, Any], deg: np.ndarray) -> dict[str, float | None]:
        ref, sr = prep["ref"], prep["sr"]
        deg = fit_len(deg, len(ref))
        b = self.base.score_with_prepared_ref(prep["ctx"], deg)
        out: dict[str, float | None] = {
            k: (None if b.get(k) is None else float(b[k]))
            for k in ("lsd_full", "lsd_hf", "sisdr_db", "gompsnr_db", "pesq_wb", "cdpam_dist")
        }
        if self.ri is not None:
            out.update(self.ri.score_encoded(prep["ri_ref"], self.ri.encode_all(deg, sr)))
        return out


def oriented(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    sgn = METRIC_DIR.get(key, +1)
    return np.array([np.nan if r.get(key) is None else sgn * float(r[key]) for r in rows], dtype=np.float64)


def corr_stats(score: np.ndarray, mos: np.ndarray) -> dict[str, float | int | None]:
    ok = np.isfinite(score) & np.isfinite(mos)
    if ok.sum() < 4 or np.std(score[ok]) == 0:
        return {"srcc": None, "ktau": None, "n": int(ok.sum())}
    return {
        "srcc": float(spearmanr(score[ok], mos[ok]).correlation),
        "ktau": float(kendalltau(score[ok], mos[ok]).correlation),
        "n": int(ok.sum()),
    }


def pair_accuracy(score: np.ndarray, pairs: list[tuple[int, int]]) -> dict[str, float | int | None]:
    """pairs = (winner_idx, loser_idx); ties of the metric count as half."""
    hits, n = 0.0, 0
    for w, lo in pairs:
        a, b = score[w], score[lo]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        n += 1
        hits += 1.0 if a > b else (0.5 if a == b else 0.0)
    return {"acc": (hits / n) if n else None, "n": n}
