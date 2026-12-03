"""RI-039 Stage 7 shared helpers (distortion-perception plane). Imported by both the AudioSR env (py3.11)
and the scoring env (py3.12); only numpy/scipy/soundfile here."""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal as sp_sig


@dataclass
class AudioSRRun:
    name: str
    guidance: float
    samples: int
    n_clips: int


@dataclass
class Stage7Config:
    data_dir: str
    out_dir: str
    max_sec: float
    in_sr: int
    out_sr: int
    gain_band_hz: list[float]
    audiosr: dict[str, Any]
    measure: dict[str, Any]
    means: list[int]
    baselines: list[str]
    fad: dict[str, Any]
    runs: list[AudioSRRun] = field(default_factory=list)

    def check(self) -> None:
        if not (0 < self.max_sec <= 10.24):
            raise ValueError("max_sec must be in (0, 10.24]")
        if self.out_sr % self.in_sr:
            raise ValueError("out_sr must be an integer multiple of in_sr")
        lo, hi = self.gain_band_hz
        if not (0 <= lo < hi <= self.in_sr / 2):
            raise ValueError("gain_band_hz must lie inside the input band")
        names = [r.name for r in self.runs]
        if len(set(names)) != len(names):
            raise ValueError("AudioSR run names must be unique")
        for r in self.runs:
            if r.samples < 1 or r.n_clips < 1:
                raise ValueError(f"run {r.name}: samples and n_clips must be >= 1")
        gb = self.audiosr["gen_batch"]
        if gb != "auto" and (not isinstance(gb, int) or gb < 1):
            raise ValueError("gen_batch must be 'auto' (fastest ok row of measure.json) or an int >= 1")


def load_config(path: str | Path, overrides: list[str] | None = None) -> Stage7Config:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    for ov in overrides or []:  # dotted.key=json_value
        key, val = ov.split("=", 1)
        node = raw
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = json.loads(val)
    cfg = Stage7Config(**raw)
    cfg.runs = [AudioSRRun(**r) for r in cfg.audiosr["runs"]]
    cfg.check()
    return cfg


def cfg_dict(cfg: Stage7Config) -> dict[str, Any]:
    d = dict(cfg.__dict__)
    d["runs"] = [r.__dict__ for r in cfg.runs]
    return d


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_audio_atomic(path: Path, y: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".tmp{os.getpid()}" + path.suffix)
    sf.write(str(tmp), np.asarray(y, dtype=np.float32), sr, subtype="PCM_24", format="FLAC")
    tmp.replace(path)


def write_progress(completed: int, total: int, label: str, unit: str) -> None:
    pfile = os.environ.get("RI039_PROGRESS_FILE")
    if not pfile:
        return
    write_json_atomic(Path(pfile), {"completed": completed, "total": total, "unit": unit, "label": label,
                                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})


def write_inputs(out_dir: Path, tag: str, files: list[Path], extra: dict[str, Any]) -> None:
    """Provenance only (never compared against anything)."""
    try:
        import torch  # noqa: PLC0415
        tv = {"torch": torch.__version__, "cuda": torch.version.cuda,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    except Exception:  # noqa: BLE001
        tv = {}
    try:
        drv = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:  # noqa: BLE001
        drv = None
    write_json_atomic(out_dir / f"INPUTS-{tag}.json", {
        "python": sys.version, "platform": platform.platform(), "driver": drv, **tv,
        "argv": sys.argv, "files": {str(p): {"sha256": sha256(p), "bytes": p.stat().st_size} for p in files if p.is_file()},
        **extra,
    })


class StopFlag:
    """SIGTERM/SIGINT: finish the current clip, then leave the loop."""

    def __init__(self) -> None:
        self.stop = False
        signal.signal(signal.SIGTERM, self._h)
        signal.signal(signal.SIGINT, self._h)

    def _h(self, signum: int, _frame: Any) -> None:
        print(f"[stage7] signal {signum}: stopping after current clip", flush=True)
        self.stop = True


def clip_items(cfg: Stage7Config, role: str) -> list[dict[str, Any]]:
    man = json.loads((Path(cfg.data_dir) / "manifest.json").read_text(encoding="utf-8"))
    return [it for it in man["items"] if it["role"] == role]


def alt_for(cfg: Stage7Config) -> dict[str, list[str]]:
    by_spk: dict[str, list[str]] = {}
    for it in clip_items(cfg, "alt"):
        by_spk.setdefault(it["speaker"], []).append(it["id"])
    return by_spk


def resamp(x: np.ndarray, s0: int, s1: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if s0 == s1:
        return x.astype(np.float32)
    g = math.gcd(int(s0), int(s1))
    return sp_sig.resample_poly(x, int(s1) // g, int(s0) // g).astype(np.float32)


def load_ref(cfg: Stage7Config, role: str, clip_id: str) -> np.ndarray:
    """48 kHz reference cropped to max_sec (crop is part of the protocol: AudioSR works on 5.12 s windows)."""
    y, sr = sf.read(str(Path(cfg.data_dir) / role / f"{clip_id}.flac"), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != cfg.out_sr:
        y = resamp(y, sr, cfg.out_sr)
    return y[: int(round(cfg.max_sec * cfg.out_sr))].astype(np.float32)


def make_input(cfg: Stage7Config, ref48: np.ndarray) -> np.ndarray:
    """Band-limited observation: proper anti-aliased decimation to in_sr (cutoff in_sr/2)."""
    return resamp(ref48, cfg.out_sr, cfg.in_sr)


def fit_len(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y))).astype(np.float32)


def band_gain(cfg: Stage7Config, y48: np.ndarray, x16: np.ndarray, mode: str = "ls") -> float:
    """Gain that matches y's observed band to the observation (uses only information the system was given).
    mode "ls": least-squares projection (every system whose output follows the source).
    mode "rms": band RMS ratio, for the source-ignoring output: an unrelated utterance projects to ~0,
    so "ls" would make it ~40 dB too quiet (stage 7 first scoring, 2026-12-01)."""
    lo, hi = cfg.gain_band_hz
    xu = resamp(x16, cfg.in_sr, cfg.out_sr)
    n = min(len(xu), len(y48))
    sos = sp_sig.butter(8, [lo, hi], btype="bandpass", fs=cfg.out_sr, output="sos")
    a = sp_sig.sosfiltfilt(sos, y48[:n].astype(np.float64))
    b = sp_sig.sosfiltfilt(sos, xu[:n].astype(np.float64))
    den = float(np.dot(a, a))
    if den <= 0:
        return 1.0
    if mode == "rms":
        return float(np.sqrt(np.dot(b, b) / den))
    if mode != "ls":
        raise ValueError(f"unknown gain mode {mode!r}")
    return float(np.dot(a, b) / den)


def cuda_setup() -> dict:
    """Machine settings from the job script (not experiment values): optional per-process CUDA memory cap
    (RI039_CUDA_MEM_FRACTION; use it where VRAM overflow spills into host memory instead of raising an OOM)
    and TF32 (RI039_TF32=1; default off, i.e. full FP32 as in the original runs)."""
    try:
        import torch  # noqa: PLC0415
    except ImportError:
        return {}
    tf32 = os.environ.get("RI039_TF32", "0") == "1"
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    frac = os.environ.get("RI039_CUDA_MEM_FRACTION")
    if frac and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(frac), 0)
    return {"tf32": tf32, "cuda_mem_fraction": float(frac) if frac else None}


def finish(code: int = 0) -> None:
    """Normal exit after everything is written: skip interpreter teardown (CUDA/thread races)."""
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
