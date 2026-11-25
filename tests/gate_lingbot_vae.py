#!/usr/bin/env python3
"""LingBot-VA video VAE on the GPU against the upstream PyTorch encoder.

  tests/gate_lingbot_vae.py [SESSION_DIR ...] [--gguf ...] [--yardstick outputs/lingbot/vae_f32.npz]

Each SESSION_DIR is a python/lingbot_reference.py session (req_NNN.npz). An episode is one
session: reset, then every request that carries frames (the first predict's one frame, each
cache update's 12 or 16) is encoded in order, the way upstream's feat_cache sees them.

The reference is the upstream encoder in bf16 (the latents recorded in the session). The
yardstick is the same encoder in f32 (lingbot_reference.py vae_f32): a request passes when
its distance to the bf16 reference is at most the bf16 reference's own distance to f32, i.e.
the GPU's rounding is no larger than the rounding the upstream model itself does, and the
cosine is at least COS_MIN. max|delta| is reported: the latents reach about 5, where one
bf16 ulp is 0.031, so the absolute bar of AGENTS.md (3e-2) is below one ulp there.
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from lingbot_vae import LingbotVAE  # noqa: E402

COS_MIN = 0.9999
RATIO_MAX = 1.0


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def l2(a, b):
    return float(np.linalg.norm((a - b).astype(np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*", type=Path)
    ap.add_argument("--gguf", default="/home/amd/HF-MODELS/lingbot-va/lingbot_va_vae_encoder_f32.gguf")
    ap.add_argument("--yardstick", type=Path, default=ROOT / "outputs/lingbot/vae_f32.npz")
    ap.add_argument("--cos-min", type=float, default=COS_MIN)
    ap.add_argument("--ratio-max", type=float, default=RATIO_MAX)
    a = ap.parse_args()
    sessions = a.sessions or sorted(Path(p) for p in glob.glob(str(ROOT / "outputs/lingbot/ref_libero10_t*")))
    if not a.yardstick.exists():
        sys.exit(f"{a.yardstick} missing: python/lingbot_reference.py vae_f32 writes it")
    yard = np.load(a.yardstick)
    vae = LingbotVAE(a.gguf)
    ok, n, worst_ratio, worst_cos, worst_abs = True, 0, 0.0, 1.0, 0.0
    for s in sessions:
        vae.reset()
        for f in sorted(s.glob("req_*.npz")):
            d = np.load(f)
            frames = d["frames"]
            if frames.size == 0:
                continue
            key = f"{s.name}/{f.name}"
            if key not in yard.files:
                sys.exit(f"{key} missing from {a.yardstick}")
            ref = d["latent"].astype(np.float32)
            f32 = yard[key]
            lat = vae.encode(frames)
            if lat.shape != ref.shape:
                print(f"{key}: shape {lat.shape} vs reference {ref.shape}")
                ok = False
                continue
            c = cos(lat, ref)
            r = l2(lat, ref) / max(l2(ref, f32), 1e-12)
            m = float(np.abs(lat - ref).max())
            good = c >= a.cos_min and r <= a.ratio_max
            ok &= good
            n += 1
            worst_ratio = max(worst_ratio, r)
            worst_cos = min(worst_cos, c)
            worst_abs = max(worst_abs, m)
            print(f"{key} {str(d['kind']):>12} F={frames.shape[1]:2d} -> {lat.shape[1]} latent frames"
                  f" | cos {c:.7f} |d|/|bf16-f32| {r:.3f} max|d| {m:.3e}"
                  f" {'PASS' if good else 'FAIL'}")
    print(f"{n} requests, worst cos {worst_cos:.7f}, worst |d|/|bf16-f32| {worst_ratio:.3f}"
          f" (bar {a.ratio_max}), worst max|d| {worst_abs:.3e}: {'PASS' if ok and n else 'FAIL'}")
    sys.exit(0 if ok and n else 1)


if __name__ == "__main__":
    main()
