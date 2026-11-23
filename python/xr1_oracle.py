"""The checkpoint's own PyTorch model for Xiaomi-Robotics-1 behind ``vla_hip.Model``'s call.

tools/xr1_reference.py's ``Reference`` (transformers 4.57.1, eager attention, f32
or bf16 on the CPU) with the attributes and the ``predict`` that
bench/noise_floor.py uses, so a noise-floor run can swap the engine without
another code path. The model builds its prompt from the instruction text, so the
recorded request's ``instruction`` goes in through ``begin`` (noise_floor.py
calls it per request); ``tokens`` is ignored.

Run it in a python with torch and transformers 4.57.1 (.cache/xr1/robocasa-venv
or ref-venv).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


class Xr1Reference:
    chunk = 10
    max_action_dim = 60
    image_side = 256
    max_views = 3

    def __init__(self, model_dir, dtype="f32"):
        import torch

        import xr1_reference as R

        torch.set_num_threads(int(__import__("os").environ.get("XR1_REF_THREADS", "16")))
        self._R = R
        self._ref = R.Reference(str(model_dir), dtype)
        self.instruction = ""

    def begin(self, z):
        self.instruction = str(z["instruction"])

    def new_noise(self, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        return rng.standard_normal((self.chunk, self.max_action_dim)).astype(np.float32)

    def predict(self, images, tokens, noise=None, state=None):
        from PIL import Image

        ims = [Image.fromarray(np.asarray(im, np.uint8)) for im in images]
        state = np.zeros(self.max_action_dim, np.float32) if state is None else np.asarray(state, np.float32).ravel()
        noise = self.new_noise() if noise is None else np.asarray(noise, np.float32)
        data = self._ref.inputs(ims, self.instruction, state)
        out = self._ref.predict(data, noise.reshape(1, self.chunk, self.max_action_dim))
        return np.asarray(out, np.float32).reshape(self.chunk, self.max_action_dim)
