"""RI-039 baseline reference metrics with torch.inference_mode() and per-reference caching."""
from __future__ import annotations

import math
import os
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy import signal

_PYDEPS = os.environ.get("RI039_PYDEPS", "")  # optional folder with extra packages (e.g. cdpam)
if _PYDEPS and os.path.isdir(_PYDEPS) and _PYDEPS not in sys.path:
    sys.path.insert(0, _PYDEPS)


def compute_lsd(ref: np.ndarray, deg: np.ndarray, sr: int, split_hz: float = 4000.0) -> dict[str, float]:
    m = min(len(ref), len(deg))
    r = ref[:m].astype(np.float32, copy=False)
    d = deg[:m].astype(np.float32, copy=False)
    n_fft = 2048 if sr >= 32000 else 1024
    hop = n_fft // 4
    freqs, _, zr = signal.stft(r, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, zd = signal.stft(d, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    pr = np.maximum(np.abs(zr) ** 2, 1e-10)
    pd = np.maximum(np.abs(zd) ** 2, 1e-10)
    diff_sq = (np.log10(pr) - np.log10(pd)) ** 2
    lf = freqs <= split_hz
    hf = freqs > split_hz
    lsd_full = float(np.mean(np.sqrt(np.mean(diff_sq, axis=0))))
    lsd_lf = float(np.mean(np.sqrt(np.mean(diff_sq[lf], axis=0)))) if np.any(lf) else 0.0
    lsd_hf = float(np.mean(np.sqrt(np.mean(diff_sq[hf], axis=0)))) if np.any(hf) else 0.0
    return {"lsd_full": lsd_full, "lsd_lf": lsd_lf, "lsd_hf": lsd_hf}


def compute_snr_sisdr(ref: np.ndarray, deg: np.ndarray) -> dict[str, float]:
    m = min(len(ref), len(deg))
    r = ref[:m].astype(np.float64)
    d = deg[:m].astype(np.float64)
    r_zm = r - np.mean(r)
    d_zm = d - np.mean(d)
    noise_snr = r - d
    snr = 10.0 * math.log10((np.sum(r ** 2) + 1e-12) / (np.sum(noise_snr ** 2) + 1e-12))
    alpha = float(np.dot(d_zm, r_zm) / (np.dot(r_zm, r_zm) + 1e-12))
    target = alpha * r_zm
    e_noise = d_zm - target
    sisdr = 10.0 * math.log10((np.sum(target ** 2) + 1e-12) / (np.sum(e_noise ** 2) + 1e-12))
    return {"snr_db": float(snr), "sisdr_db": float(sisdr)}


def compute_gompsnr(ref: np.ndarray, deg: np.ndarray, sr: int) -> float:
    m = min(len(ref), len(deg))
    r = ref[:m].astype(np.float32, copy=False)
    d = deg[:m].astype(np.float32, copy=False)
    n_fft = 1024 if sr <= 24000 else 2048
    hop = n_fft // 4
    _, _, zr = signal.stft(r, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    _, _, zd = signal.stft(d, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop)
    mr = np.abs(zr)
    md = np.abs(zd)
    dphi_r = np.angle(zr[:, 1:] * np.conj(zr[:, :-1]))
    dphi_d = np.angle(zd[:, 1:] * np.conj(zd[:, :-1]))
    delta_if = np.angle(np.exp(1j * (dphi_r - dphi_d)))
    mr1 = mr[:, 1:]
    md1 = md[:, 1:]
    err_power = mr1 ** 2 + md1 ** 2 - 2.0 * mr1 * md1 * np.cos(delta_if)
    sig_power = float(np.sum(mr1 ** 2) + 1e-12)
    err_sum = float(np.maximum(np.sum(err_power), 1e-12))
    return float(10.0 * math.log10(sig_power / err_sum))


class BaselineScorer:
    def __init__(self, use_cdpam: bool = True, device: str = "cpu") -> None:
        import pesq
        import pystoi
        torch.set_num_threads(min(8, torch.get_num_threads()))
        self._pesq = pesq
        self._pystoi = pystoi
        self._dev = device
        self._cdpam = None
        if use_cdpam:
            import cdpam
            self._cdpam = cdpam.CDPAM(dev=device)
            self._cdpam.model.eval()

    @torch.inference_mode()
    def _cdpam_encode(self, wav_22k_int16f: np.ndarray) -> torch.Tensor:
        assert self._cdpam is not None
        t = torch.from_numpy(wav_22k_int16f)[None, None, :].float().to(self._dev)
        _, a, _ = self._cdpam.model.base_encoder.forward(t)
        return F.normalize(a, dim=1)

    @torch.inference_mode()
    def _cdpam_dist_from_emb(self, a_ref: torch.Tensor, wav_22k_int16f: np.ndarray) -> float:
        assert self._cdpam is not None
        a_deg = self._cdpam_encode(wav_22k_int16f)
        return float(self._cdpam.model.model_dist.forward(a_ref, a_deg).item())

    def prepare_reference(self, ref: np.ndarray, sr: int) -> dict[str, Any]:
        r = ref.astype(np.float32, copy=False)
        g16 = math.gcd(sr, 16000)
        r16 = signal.resample_poly(r, 16000 // g16, sr // g16).astype(np.float32)
        ctx: dict[str, Any] = {"ref": r, "sr": sr, "r16": r16, "a_ref": None}
        if self._cdpam is not None:
            g22 = math.gcd(sr, 22050)
            r22 = np.round(signal.resample_poly(r, 22050 // g22, sr // g22) * 32768.0).astype(np.float32)
            ctx["r22"] = r22
            ctx["a_ref"] = self._cdpam_encode(r22)
        return ctx

    def score_with_prepared_ref(self, ctx: dict[str, Any], deg: np.ndarray) -> dict[str, Any]:
        ref = ctx["ref"]
        sr = int(ctx["sr"])
        out = {}
        out.update(compute_lsd(ref, deg, sr))
        out.update(compute_snr_sisdr(ref, deg))
        out["gompsnr_db"] = compute_gompsnr(ref, deg, sr)

        d = deg.astype(np.float32, copy=False)
        g16 = math.gcd(sr, 16000)
        d16 = signal.resample_poly(d, 16000 // g16, sr // g16).astype(np.float32)
        r16 = ctx["r16"]
        m16 = min(len(r16), len(d16))
        try:
            out["pesq_wb"] = float(self._pesq.pesq(16000, r16[:m16], d16[:m16], "wb"))
        except Exception:
            out["pesq_wb"] = None
        try:
            out["stoi"] = float(self._pystoi.stoi(r16[:m16], d16[:m16], 16000, extended=False))
        except Exception:
            out["stoi"] = None

        if self._cdpam is not None:
            g22 = math.gcd(sr, 22050)
            d22 = np.round(signal.resample_poly(d, 22050 // g22, sr // g22) * 32768.0).astype(np.float32)
            r22 = ctx["r22"]
            if len(d22) == len(r22) and ctx["a_ref"] is not None:
                out["cdpam_dist"] = self._cdpam_dist_from_emb(ctx["a_ref"], d22)
            else:
                m22 = min(len(r22), len(d22))
                a_r = self._cdpam_encode(r22[:m22])
                out["cdpam_dist"] = self._cdpam_dist_from_emb(a_r, d22[:m22])
        else:
            out["cdpam_dist"] = None
        return out

    def score_pair(self, ref: np.ndarray, deg: np.ndarray, sr: int) -> dict[str, Any]:
        m = min(len(ref), len(deg))
        ctx = self.prepare_reference(ref[:m], sr)
        return self.score_with_prepared_ref(ctx, deg[:m])
