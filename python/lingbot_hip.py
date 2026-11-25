#!/usr/bin/env python3
"""ctypes binding of LingBot-VA's transformer engine on the GPU (src/lingbot.c).

    from lingbot_hip import LingbotTransformer
    eng = LingbotTransformer(gguf, norm_stat_f32)        # lingbot_va_transformer_bf16.gguf
    eng.reset(text_cond_u16, text_uncond_u16)             # [512 * 4096] bf16 bit patterns
    act, lat = eng.predict(init_latent, noise_lat, noise_act)   # init_latent only at frame 0
    eng.cache_update(latent, state)                       # latent [48, F, 8, 16], state [7, 4, 4]

Shapes and value conventions follow src/lingbot.h: latents and actions are f32 holding bf16
values. The library is liblingbot_hip.so (make HIP_ARCH=... liblingbot_hip.so).
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class LingbotTransformer:
    def __init__(self, gguf: str, norm: str, lib: str | None = None):
        path = lib or os.environ.get("LINGBOT_HIP_LIB") or str(ROOT / "liblingbot_hip.so")
        self.lib = L = ctypes.CDLL(path)
        vp, ip = ctypes.c_void_p, ctypes.c_int
        L.lingbot_open.restype = vp
        L.lingbot_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
        L.lingbot_close.argtypes = [vp]
        L.lingbot_reset.restype = ip
        L.lingbot_reset.argtypes = [vp, vp, vp]
        L.lingbot_predict.restype = ip
        L.lingbot_predict.argtypes = [vp, vp, vp, vp, vp, vp]
        L.lingbot_cache_update.restype = ip
        L.lingbot_cache_update.argtypes = [vp, vp, ip, vp]
        L.lingbot_frame_st.restype = ip
        L.lingbot_frame_st.argtypes = [vp]
        err = ctypes.c_char_p()
        self.h = L.lingbot_open(gguf.encode(), norm.encode(), ctypes.byref(err))
        if not self.h:
            raise RuntimeError(f"lingbot_open: {err.value.decode() if err.value else 'failed'}")

    def close(self):
        if self.h:
            self.lib.lingbot_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def frame_st(self) -> int:
        return int(self.lib.lingbot_frame_st(self.h))

    def reset(self, text_cond: np.ndarray, text_uncond: np.ndarray):
        c = np.ascontiguousarray(text_cond, dtype=np.uint16).reshape(-1)
        u = np.ascontiguousarray(text_uncond, dtype=np.uint16).reshape(-1)
        assert c.size == u.size == 512 * 4096, (c.size, u.size)
        if self.lib.lingbot_reset(self.h, c.ctypes.data, u.ctypes.data) != 0:
            raise RuntimeError("lingbot_reset failed")

    def predict(self, init_latent, noise_lat: np.ndarray, noise_act: np.ndarray):
        """init_latent f32 [48, 1, 8, 16] at the episode's first chunk (None afterwards),
        noise_lat [48, 4, 8, 16], noise_act [30, 4, 4]. Returns (act [7, 4, 4], lat [48, 4, 8, 16])."""
        nl = np.ascontiguousarray(noise_lat, dtype=np.float32)
        na = np.ascontiguousarray(noise_act, dtype=np.float32)
        assert nl.shape == (48, 4, 8, 16) and na.shape == (30, 4, 4), (nl.shape, na.shape)
        init_ptr = None
        keep = None
        if init_latent is not None:
            keep = np.ascontiguousarray(init_latent, dtype=np.float32).reshape(48, 1, 8, 16)
            init_ptr = keep.ctypes.data
        act = np.zeros((7, 4, 4), np.float32)
        lat = np.zeros((48, 4, 8, 16), np.float32)
        rc = self.lib.lingbot_predict(self.h, init_ptr, nl.ctypes.data, na.ctypes.data,
                                      act.ctypes.data, lat.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"lingbot_predict failed ({rc})")
        return act, lat

    def cache_update(self, latent: np.ndarray, state: np.ndarray):
        """latent [48, F, 8, 16] with F = 3 or 4 (the cache update's frames), state [7, 4, 4]."""
        lat = np.ascontiguousarray(latent, dtype=np.float32)
        assert lat.ndim == 4 and lat.shape[0] == 48 and lat.shape[2:] == (8, 16), lat.shape
        st = np.ascontiguousarray(state, dtype=np.float32).reshape(7, 4, 4)
        rc = self.lib.lingbot_cache_update(self.h, lat.ctypes.data, int(lat.shape[1]), st.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"lingbot_cache_update failed ({rc})")
