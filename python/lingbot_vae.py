#!/usr/bin/env python3
"""ctypes binding of LingBot-VA's video VAE encoder on the GPU (src/lingbot_vae.c).

    from lingbot_vae import LingbotVAE
    vae = LingbotVAE("/home/amd/HF-MODELS/lingbot-va/lingbot_va_vae_encoder_f32.gguf")
    vae.reset()                                   # episode start
    lat = vae.encode(frames)                      # frames uint8 [2, F, 128, 128, 3]

The library is liblingbot_hip.so (make HIP_ARCH=... liblingbot_hip.so). Each call
continues the episode's streaming cache: the first frame, then each cache update's frames.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class LingbotVAE:
    def __init__(self, gguf: str, lib: str | None = None):
        path = lib or os.environ.get("LINGBOT_HIP_LIB") or str(ROOT / "liblingbot_hip.so")
        self.lib = ctypes.CDLL(path)
        L = self.lib
        L.lingbot_vae_open.restype = ctypes.c_void_p
        L.lingbot_vae_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
        L.lingbot_vae_close.argtypes = [ctypes.c_void_p]
        L.lingbot_vae_reset.argtypes = [ctypes.c_void_p]
        L.lingbot_vae_encode.restype = ctypes.c_int
        L.lingbot_vae_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int),
        ]
        err = ctypes.c_char_p()
        self.h = L.lingbot_vae_open(gguf.encode(), ctypes.byref(err))
        if not self.h:
            raise RuntimeError(f"lingbot_vae_open: {err.value.decode() if err.value else 'failed'}")

    def close(self):
        if self.h:
            self.lib.lingbot_vae_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def reset(self):
        self.lib.lingbot_vae_reset(self.h)

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """frames uint8 [2, F, 128, 128, 3] (agentview, eye-in-hand). Returns the normalised
        latent [48, F', 8, 16] f32 holding bf16 values, F' = 1 on the episode's first call."""
        fr = np.ascontiguousarray(frames, dtype=np.uint8)
        if fr.ndim != 5 or fr.shape[0] != 2 or fr.shape[2:] != (128, 128, 3):
            raise ValueError(f"frames must be [2, F, 128, 128, 3] uint8, got {fr.shape}")
        F = fr.shape[1]
        flat = np.zeros(48 * 16 * 8 * 16, np.float32)
        nf = ctypes.c_int(0)
        rc = self.lib.lingbot_vae_encode(self.h, fr.ctypes.data, F, flat.ctypes.data,
                                         ctypes.byref(nf))
        if rc != 0:
            raise RuntimeError(f"lingbot_vae_encode failed ({rc})")
        return flat[: 48 * nf.value * 8 * 16].reshape(48, nf.value, 8, 16).copy()
