"""Embodied.cpp's CPU engine for Xiaomi-Robotics-0 behind ``vla_hip.Model``'s call.

``make xr0-oracle`` builds ``libxr0_oracle.so`` (tools/xr0_oracle.cpp, linked to
Embodied.cpp's build-cpu). The class has the attributes and the ``predict`` that
python/xr0_libero.py and bench/noise_floor.py use, so a closed loop or a
noise-floor run can swap the engine without another code path. Like xr0-parity
it needs the mmproj beside the checkpoint (``xr0-mmproj.gguf``) or
``VLA_XR0_MMPROJ``.
"""

import ctypes
import os
from pathlib import Path

import numpy as np

_f32p = ctypes.POINTER(ctypes.c_float)


class Xr0Oracle:
    chunk = 30
    action_dim = 32
    max_action_dim = 32
    max_state_dim = 32
    image_side = 256
    max_views = 2

    def __init__(self, gguf, lib=None, mmproj=None):
        path = lib or os.environ.get("XR0_ORACLE_LIB") or Path(__file__).resolve().parent.parent / "libxr0_oracle.so"
        self._lib = ctypes.CDLL(str(path))
        self._lib.xr0o_load.restype = ctypes.c_void_p
        self._lib.xr0o_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._lib.xr0o_free.argtypes = [ctypes.c_void_p]
        self._lib.xr0o_predict.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_int32), ctypes.c_int, _f32p, _f32p, _f32p,
                                           ctypes.c_int, _f32p]
        gguf = Path(gguf)
        mm = mmproj or os.environ.get("VLA_XR0_MMPROJ") or gguf.with_name("xr0-mmproj.gguf")
        self._h = self._lib.xr0o_load(os.fsencode(str(mm)), os.fsencode(str(gguf)))
        if not self._h:
            raise RuntimeError(f"xr0-oracle: cannot load {gguf} with {mm}")
        self.last_ms = 0.0

    def close(self):
        if getattr(self, "_h", None):
            self._lib.xr0o_free(self._h)
            self._h = None

    def __del__(self):
        self.close()

    def new_noise(self, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        return rng.standard_normal((self.chunk, self.max_action_dim)).astype(np.float32)

    def predict(self, images, tokens, noise=None, state=None):
        px = np.ascontiguousarray(np.stack([np.asarray(im, np.uint8) for im in images]))
        if px.shape[1:] != (self.image_side, self.image_side, 3):
            raise ValueError(f"images must be {self.image_side} px RGB, got {px.shape}")
        tok = np.ascontiguousarray(tokens, np.int32).ravel()
        st = np.ascontiguousarray(np.zeros(self.max_state_dim) if state is None else state, np.float32).ravel()
        nz = np.ascontiguousarray(self.new_noise() if noise is None else noise, np.float32).ravel()
        out = np.empty((self.chunk, self.max_action_dim), np.float32)
        ms = ctypes.c_float(0)
        rc = self._lib.xr0o_predict(self._h, px.tobytes(), px.shape[0], self.image_side,
                                    tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), tok.size,
                                    st.ctypes.data_as(_f32p), nz.ctypes.data_as(_f32p),
                                    out.ctypes.data_as(_f32p), out.size, ctypes.byref(ms))
        if rc:
            raise RuntimeError(f"xr0-oracle: predict failed ({rc})")
        self.last_ms = ms.value
        return out
