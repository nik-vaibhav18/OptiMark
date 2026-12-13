"""Core plumbing: config, logging, offline guard, model manifest checks, ONNX Runtime sessions.

Nothing in this module (or anywhere in the runtime package) downloads files.
Downloading lives in scripts/assets.py, which is a dev-time tool and is not shipped.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import logging.handlers
import os
import socket
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("optimark")


# --------------------------------------------------------------------------- config
class Cfg(dict):
    """Dict with attribute access, applied recursively: cfg.match.t_accept."""

    def __getattr__(self, k: str) -> Any:
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v


def _wrap(d: Any) -> Any:
    return Cfg({k: _wrap(v) for k, v in d.items()}) if isinstance(d, dict) else d


def _coerce(raw: str) -> Any:
    return yaml.safe_load(raw)  # "0.4" -> 0.4, "true" -> True, "[a, b]" -> list


def _apply_env(raw: dict) -> None:
    """OPTIMARK__SECTION__KEY=value overrides config.yaml values."""
    for k, v in os.environ.items():
        if not k.startswith("OPTIMARK__"):
            continue
        *path, leaf = [p.lower() for p in k.split("__")[1:]]
        node = raw
        for p in path:
            node = node.setdefault(p, {})
        node[leaf] = _coerce(v)


def _validate(c: dict) -> None:
    need = ["profile", "paths", "db_url", "profiles", "video", "detect", "quality", "track", "match", "enroll"]
    missing = [k for k in need if k not in c]
    if missing:
        raise ValueError(f"config.yaml missing sections: {missing}")
    if c["profile"] not in c["profiles"]:
        raise ValueError(f"unknown profile '{c['profile']}', choose from {list(c['profiles'])}")
    m = c["match"]
    if not (0 < m["t_review"] <= m["t_accept"] < 1):
        raise ValueError("match: need 0 < t_review <= t_accept < 1")
    if c["video"]["sample_fps"] <= 0:
        raise ValueError("video.sample_fps must be > 0")
    for p in c["profiles"].values():
        if p["detector"] not in ("retinaface", "yunet") or p["embedder"] not in ("sface",):
            raise ValueError(f"unsupported detector/embedder in profile: {p}")


def has_cuda_driver() -> bool:
    """True when an NVIDIA driver is installed (the client machine may be CPU-only)."""
    import ctypes

    for lib in ("nvcuda.dll", "libcuda.so.1"):
        try:
            ctypes.CDLL(lib)
            return True
        except OSError:
            continue
    return False


def load_config(path: str | Path | None = None, profile: str | None = None) -> Cfg:
    """Load config.yaml, apply env overrides, pick the profile, resolve paths."""
    path = Path(path or os.environ.get("OPTIMARK_CONFIG") or ROOT / "config.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    _apply_env(raw)
    if os.environ.get("OPTIMARK_OFFLINE") is not None:
        raw["offline"] = os.environ["OPTIMARK_OFFLINE"].lower() in ("1", "true", "yes")
    raw["profile"] = profile or os.environ.get("OPTIMARK_PROFILE") or raw["profile"]
    _validate(raw)
    cfg = _wrap(raw)
    base = path.parent
    cfg.root = str(base)
    for k in ("data_dir", "models_dir", "manifest", "reports_dir"):
        cfg.paths[k] = str((base / cfg.paths[k]).resolve())
    if cfg.db_url.startswith("sqlite:///") and not cfg.db_url.startswith("sqlite:////"):
        rel = cfg.db_url[len("sqlite:///"):]
        if rel != ":memory:":
            cfg.db_url = "sqlite:///" + str((base / rel).resolve()).replace("\\", "/")
    cfg.prof = cfg.profiles[cfg.profile]  # active profile shortcut
    fb = raw.get("cpu_fallback_profile")
    if fb and fb in cfg.profiles and cfg.prof.providers[0] == "CUDAExecutionProvider" and not has_cuda_driver():
        logging.getLogger("optimark").warning("no NVIDIA driver found: switching profile %s -> %s (CPU)", cfg.profile, fb)
        cfg.profile, cfg.prof = fb, cfg.profiles[fb]
    return cfg


# --------------------------------------------------------------------------- logging
def setup_logging(cfg: Cfg | None = None, level: int = logging.INFO) -> None:
    root = logging.getLogger("optimark")
    if root.handlers:
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if cfg is not None:
        logs = Path(cfg.paths.data_dir) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(logs / "optimark.log", maxBytes=2_000_000, backupCount=3,
                                                  encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


# --------------------------------------------------------------------------- offline guard
_guard_on = False


def enforce_offline(cfg: Cfg) -> None:
    """When cfg.offline, refuse every socket connection except loopback (Streamlit / DB on localhost)."""
    global _guard_on
    if not cfg.offline or _guard_on:
        return
    real_connect = socket.socket.connect

    def _is_local(addr: Any) -> bool:
        if isinstance(addr, str):  # unix socket
            return True
        host = addr[0]
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return host in ("localhost",)

    def guarded(self: socket.socket, addr: Any) -> Any:
        if not _is_local(addr):
            raise ConnectionError(f"OptiMark offline mode: blocked network connection to {addr!r}")
        return real_connect(self, addr)

    socket.socket.connect = guarded  # type: ignore[method-assign]
    _guard_on = True
    log.info("offline guard active: non-loopback network connections are blocked")


# --------------------------------------------------------------------------- models
def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(cfg: Cfg) -> dict:
    return json.loads(Path(cfg.paths.manifest).read_text(encoding="utf-8"))["models"]


def model_path(cfg: Cfg, key: str, verify: bool = True) -> Path:
    """Resolve a model file from the manifest. Fails loudly if missing or the checksum is wrong."""
    entry = load_manifest(cfg).get(key)
    if entry is None:
        raise KeyError(f"model '{key}' not in manifest")
    p = Path(cfg.paths.models_dir) / entry["file"]
    if not p.exists():
        raise FileNotFoundError(f"Model file missing: {p}. Run `python scripts/assets.py download-models` "
                                f"(dev) or restore it from the offline bundle.")
    if verify and entry.get("sha256") and sha256_file(p) != entry["sha256"]:
        raise ValueError(f"Checksum mismatch for {p.name}: file is corrupted or modified")
    return p


def verify_models(cfg: Cfg) -> list[tuple[str, str, str]]:
    """Offline readiness check. Returns (key, file, status) for every manifest entry."""
    out = []
    for key, e in load_manifest(cfg).items():
        p = Path(cfg.paths.models_dir) / e["file"]
        if not p.exists():
            out.append((key, e["file"], "MISSING"))
        elif e.get("sha256") and sha256_file(p) != e["sha256"]:
            out.append((key, e["file"], "BAD CHECKSUM"))
        else:
            out.append((key, e["file"], "OK"))
    return out


# --------------------------------------------------------------------------- ONNX Runtime
_ort_ready = False


def _add_nvidia_dll_dirs() -> None:
    """Make the CUDA/cuDNN DLLs shipped in the nvidia-*-cu12 pip wheels discoverable (cuDNN loads its
    sub-libraries lazily from the search path). Works the same inside the packed offline env."""
    import site
    import sys

    roots = [Path(p) / "nvidia" for p in site.getsitepackages()] + [Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"]
    for root in roots:
        for d in root.glob("*/bin") if root.exists() else []:
            os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(d))


def _prepare_ort():
    global _ort_ready
    import onnxruntime as ort

    if not _ort_ready:
        _add_nvidia_dll_dirs()
        try:
            ort.preload_dlls()  # loads CUDA/cuDNN from the nvidia-*-cu12 pip wheels
        except Exception as e:  # CPU-only machine or old ORT: not fatal
            log.debug("preload_dlls skipped: %s", e)
        _ort_ready = True
    return ort


def make_session(cfg: Cfg, key: str):
    """Create an ONNX Runtime session with CUDA -> CPU fallback per the active profile."""
    ort = _prepare_ort()
    avail = ort.get_available_providers()
    wanted = [p for p in cfg.prof.providers if p in avail] or ["CPUExecutionProvider"]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(model_path(cfg, key)), sess_options=so, providers=wanted)
    log.info("model %s on %s", key, sess.get_providers()[0])
    return sess
