"""Python binding for vla-hip (libvla_hip.so), a pi0.5 prompt tokenizer, and an
action-chunk adapter for FlashRT's asynchronous runners (``flash_rt.runtime``).

    import vla_hip
    model = vla_hip.Model("/path/to/pi05-libero.gguf")
    tok = vla_hip.Pi05Tokenizer.from_model(model)          # needs sentencepiece
    policy = vla_hip.Pi05Policy(model, tok, "put the bowl on the plate")
    actions = policy.infer_actions({"images": [view0, view1], "state": state})

Build the library with ``make HIP_ARCH=gfx1151 libvla_hip.so``; ``VLA_HIP_LIB``
overrides where it is loaded from. ctypes releases the GIL while a prediction
runs, so a background thread can predict while the caller keeps going. The C
library exits the process on HIP errors.
"""

import ctypes
import math
import os
import threading
from pathlib import Path

import numpy as np

MAX_VIEWS = 4
DEFAULT_SPM = Path.home() / ".cache/flash_rt/paligemma_tokenizer.model"

_f32p = ctypes.POINTER(ctypes.c_float)


class _Dims(ctypes.Structure):
    _fields_ = [("chunk", ctypes.c_int), ("max_action_dim", ctypes.c_int),
                ("real_action_dim", ctypes.c_int), ("max_state_dim", ctypes.c_int),
                ("image_side", ctypes.c_int), ("num_steps", ctypes.c_int)]


class Stats(ctypes.Structure):
    """Timings of the last call, in ms (vision / prefix / denoise need phase_timing)."""

    _fields_ = [("ms_total", ctypes.c_double), ("ms_vision", ctypes.c_double),
                ("ms_prefix", ctypes.c_double), ("ms_denoise", ctypes.c_double),
                ("used_graph", ctypes.c_int)]


class _Opts(ctypes.Structure):
    _fields_ = [("use_graph", ctypes.c_int), ("gelu_fp16_lut", ctypes.c_int),
                ("phase_timing", ctypes.c_int)]


class _Inputs(ctypes.Structure):
    _fields_ = [("n_views", ctypes.c_int), ("side", ctypes.c_int),
                ("images", ctypes.POINTER(ctypes.c_uint8) * MAX_VIEWS),
                ("tokens", ctypes.POINTER(ctypes.c_int32)), ("n_tokens", ctypes.c_int),
                ("state", _f32p), ("n_state", ctypes.c_int),
                ("noise", _f32p), ("n_noise", ctypes.c_int),
                ("images_f32", _f32p * MAX_VIEWS)]


_LIB = None
_LIB_LOCK = threading.Lock()


def _lib():
    global _LIB
    with _LIB_LOCK:
        if _LIB is None:
            path = os.environ.get("VLA_HIP_LIB") or Path(__file__).resolve().parent.parent / "libvla_hip.so"
            lib = ctypes.CDLL(str(path))
            lib.vla_hip_load.restype = ctypes.c_void_p
            lib.vla_hip_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(_Opts)]
            lib.vla_hip_free.argtypes = [ctypes.c_void_p]
            lib.vla_hip_get_dims.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Dims)]
            lib.vla_hip_predict.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Inputs), _f32p,
                                            ctypes.POINTER(Stats)]
            lib.vla_hip_predict_reuse_prefix.argtypes = [ctypes.c_void_p, _f32p, ctypes.c_int,
                                                         _f32p, ctypes.POINTER(Stats)]
            lib.vla_hip_get_state_quantiles.argtypes = [ctypes.c_void_p, _f32p, _f32p, ctypes.c_int]
            _LIB = lib
        return _LIB


class Model:
    """One loaded GGUF. Calls are serialized; actions come back in robot units,
    shaped ``[chunk, action_dim]`` (the model's real action dims)."""

    def __init__(self, gguf, max_views=2, use_graph=True, phase_timing=False):
        self._lib = _lib()
        opts = _Opts(int(use_graph), 0, int(phase_timing))
        self._h = self._lib.vla_hip_load(os.fsencode(str(gguf)), int(max_views), ctypes.byref(opts))
        if not self._h:
            raise RuntimeError(f"vla-hip: cannot load {gguf}")
        d = _Dims()
        self._lib.vla_hip_get_dims(self._h, ctypes.byref(d))
        self.chunk, self.max_action_dim = d.chunk, d.max_action_dim
        self.action_dim, self.max_state_dim = d.real_action_dim, d.max_state_dim
        self.image_side, self.num_steps = d.image_side, d.num_steps
        self.max_views = int(max_views)
        self.last_stats = Stats()
        self._out = np.empty((self.chunk, self.max_action_dim), np.float32)
        self._lock = threading.Lock()

    def close(self):
        if getattr(self, "_h", None):
            self._lib.vla_hip_free(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        self.close()

    def new_noise(self, rng=None):
        """Standard-normal initial noise ``[chunk, max_action_dim]``."""
        rng = rng if rng is not None else np.random.default_rng()
        return rng.standard_normal((self.chunk, self.max_action_dim)).astype(np.float32)

    def _noise(self, noise):
        n = self.new_noise() if noise is None else np.ascontiguousarray(noise, np.float32).ravel()
        if n.size < self.chunk * self.max_action_dim:
            raise ValueError(f"noise needs {self.chunk * self.max_action_dim} values, got {n.size}")
        return np.ascontiguousarray(n.ravel())

    def predict(self, images, tokens, noise=None, state=None):
        """Full prediction: vision, prefix and denoise.

        images: up to max_views RGB views [image_side, image_side, 3], uint8, or
                float32 in [0, 1] (vla.cpp's F32_RGB_01; u8 / 255 gives the uint8 result).
        tokens: prompt token ids (int32); for pi05 the state is part of the prompt.
        noise:  initial noise, at least chunk * max_action_dim values; random if None.
        state:  raw robot state, used by models that take it as an input vector.
        """
        imgs = [np.ascontiguousarray(im, np.float32 if np.asarray(im).dtype == np.float32 else np.uint8)
                for im in images]
        side = self.image_side
        if not 1 <= len(imgs) <= self.max_views:
            raise ValueError(f"expected 1..{self.max_views} views, got {len(imgs)}")
        for im in imgs:
            if im.shape != (side, side, 3):
                raise ValueError(f"images must be [{side}, {side}, 3], got {im.shape}")
        tok = np.ascontiguousarray(tokens, np.int32).ravel()
        st = np.ascontiguousarray(np.zeros(self.max_state_dim) if state is None else state,
                                  np.float32).ravel()
        nz = self._noise(noise)
        inp = _Inputs()
        inp.n_views, inp.side = len(imgs), side
        for i, im in enumerate(imgs):
            if im.dtype == np.float32:
                inp.images_f32[i] = im.ctypes.data_as(_f32p)
            else:
                inp.images[i] = im.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        inp.tokens, inp.n_tokens = tok.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), tok.size
        inp.state, inp.n_state = st.ctypes.data_as(_f32p), st.size
        inp.noise, inp.n_noise = nz.ctypes.data_as(_f32p), nz.size
        with self._lock:
            rc = self._lib.vla_hip_predict(self._h, ctypes.byref(inp),
                                           self._out.ctypes.data_as(_f32p),
                                           ctypes.byref(self.last_stats))
            if rc:
                raise RuntimeError("vla-hip: predict failed")
            return self._out[:, :self.action_dim].copy()

    def predict_reuse_prefix(self, noise=None):
        """Denoise against the prefix of the last ``predict`` (same images and
        prompt) from new noise: another action sample for that observation at
        the cost of the denoise phase only. pi05 only."""
        nz = self._noise(noise)
        with self._lock:
            rc = self._lib.vla_hip_predict_reuse_prefix(self._h, nz.ctypes.data_as(_f32p), nz.size,
                                                        self._out.ctypes.data_as(_f32p),
                                                        ctypes.byref(self.last_stats))
            if rc:
                raise RuntimeError("vla-hip: no prefix to reuse (predict first; pi05 only)")
            return self._out[:, :self.action_dim].copy()

    def state_quantiles(self):
        """(q01, q99) the pi05 prompt uses to discretize the state, or None."""
        q01 = np.zeros(64, np.float32)
        q99 = np.zeros(64, np.float32)
        n = self._lib.vla_hip_get_state_quantiles(self._h, q01.ctypes.data_as(_f32p),
                                                  q99.ctypes.data_as(_f32p), q01.size)
        return (q01[:n].copy(), q99[:n].copy()) if n > 0 else None


class Pi05Tokenizer:
    """pi0.5 prompt ids, built like vla.cpp's ``tokenizer.cpp``:
    ``"Task: {task}, State: {bins};\\nAction: "`` encoded with BOS, where each
    state value maps to 256 bins over [-1, 1] after scaling by q01 / q99."""

    def __init__(self, spm_model, q01, q99, max_length=200):
        import sentencepiece

        self._sp = sentencepiece.SentencePieceProcessor(model_file=str(spm_model))
        self.q01 = np.asarray(q01, np.float32)
        self.q99 = np.asarray(q99, np.float32)
        self.max_length = int(max_length)
        self._lock = threading.Lock()

    @classmethod
    def from_model(cls, model, spm_model=None, max_length=200):
        """Statistics from the GGUF; the PaliGemma SentencePiece model from
        spm_model, VLA_HIP_SPM, or FlashRT's cache."""
        q = model.state_quantiles()
        if q is None:
            raise ValueError("the model has no state_q01 / state_q99")
        path = spm_model or os.environ.get("VLA_HIP_SPM") or DEFAULT_SPM
        return cls(path, q[0], q[1], max_length)

    _EDGES = -1.0 + np.arange(256) / 128.0

    def state_bins(self, state):
        s = np.asarray(state, np.float32).ravel()
        if s.size < self.q01.size:
            raise ValueError(f"state has {s.size} values, the statistics describe {self.q01.size}")
        bins = []
        for i in range(self.q01.size):
            # float32 like the C++ reference; the bin is the last edge <= x (-1 below -1, 255 for
            # NaN, which q01 == q99 produces)
            with np.errstate(invalid="ignore", divide="ignore"):
                x = float(np.float32(2.0) * (s[i] - self.q01[i]) / (self.q99[i] - self.q01[i])
                          - np.float32(1.0))
            bins.append(255 if math.isnan(x) else int(np.count_nonzero(self._EDGES <= x)) - 1)
        return bins

    def prompt(self, task, state):
        cleaned = task.strip(" \t\n\r\f\v").replace("_", " ").replace("\n", " ")
        bins = " ".join(str(b) for b in self.state_bins(state))
        return f"Task: {cleaned}, State: {bins};\nAction: "

    def encode(self, task, state):
        with self._lock:
            ids = self._sp.encode(self.prompt(task, state), add_bos=True)
        return np.asarray(ids[:self.max_length], np.int32)

    def decode(self, ids):
        with self._lock:
            return self._sp.decode([int(i) for i in ids])


class Pi05Policy:
    """``flash_rt.runtime`` ActionChunkAdapter over a vla-hip pi0.5 model.

    observation: mapping with ``images`` (sequence of uint8 [side, side, 3]
    views) and ``state`` (raw robot state; it goes into the prompt).

    cache_frames=K: every K-th call runs the full model; the calls in between
    reuse the previous full call's prefix (its images and state) with new
    noise and only denoise. FlashRT calls the same idea ``cache_frames=2``.
    """

    def __init__(self, model, tokenizer, task, cache_frames=1, seed=None):
        if cache_frames < 1:
            raise ValueError("cache_frames must be >= 1")
        self.model, self.tokenizer, self.task = model, tokenizer, task
        self.cache_frames = int(cache_frames)
        self.calls = 0
        self.latencies_ms = []
        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

    def infer_actions(self, observation):
        with self._lock:
            reuse = self.calls % self.cache_frames != 0
            self.calls += 1
            noise = self.model.new_noise(self._rng)
            if reuse:
                actions = self.model.predict_reuse_prefix(noise)
            else:
                ids = self.tokenizer.encode(self.task, observation["state"])
                actions = self.model.predict(observation["images"], ids, noise)
            self.latencies_ms.append(self.model.last_stats.ms_total)
            return actions


class Xr0Tokenizer:
    """Qwen chat prompt for Xiaomi-Robotics-0.

    One ``<|image_pad|>`` per merged 2x2 patch (``(side / 32) ** 2``; 64 at
    256 px). The string is the LIBERO prompt from the model's deploy path:
    two views are ``# Base View`` then ``# Left-Wrist View``. ``task`` is the
    instruction already capitalized and with the trailing period. Tokens come
    from a local tokenizer directory (the HF snapshot); special tokens are not
    added a second time.
    """

    IMAGE_PAD = "<|image_pad|>"
    _VIEWS = ("# Base View", "# Left-Wrist View", "# Right-Wrist View", "# Extra View")

    def __init__(self, tokenizer_dir, max_length=512):
        from tokenizers import Tokenizer

        # tokenizer.json alone. AutoTokenizer on this snapshot asks to execute
        # the repo's custom modeling code, and the ids from this file match
        # that slow tokenizer (checked on the LIBERO prompt).
        self._tok = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
        self.max_length = int(max_length)
        pad = self._tok.encode(self.IMAGE_PAD, add_special_tokens=False).ids
        if len(pad) != 1:
            raise ValueError(f"{self.IMAGE_PAD} encoded to {pad}, expected one id")
        self.image_pad_id = int(pad[0])

    def prompt(self, task, n_views, side):
        if side % 32 or n_views < 1:
            raise ValueError(f"XR0 wants square sides divisible by 32 and at least one view, got {n_views} x {side}")
        pads = (side // 32) * (side // 32)
        views = []
        for v in range(n_views):
            name = self._VIEWS[v] if v < len(self._VIEWS) else f"# View {v}"
            views.append(f"{name}\n<|vision_start|>{self.IMAGE_PAD * pads}<|vision_end|>")
        obs = "\n".join(views)
        return (
            f"<|im_start|>user\n"
            f"The following observations are captured from multiple views.\n"
            f"{obs}\n"
            f"Generate robot actions for the task:\n"
            f"{task} /no_cot<|im_end|>\n"
            f"<|im_start|>assistant\n"
            f"<cot></cot><|im_end|>\n"
        )

    def encode(self, task, n_views, side):
        ids = self._tok.encode(self.prompt(task, n_views, side), add_special_tokens=False).ids
        if len(ids) > self.max_length:
            raise ValueError(f"prompt is {len(ids)} tokens, the budget is {self.max_length}")
        pads = n_views * (side // 32) * (side // 32)
        if ids.count(self.image_pad_id) != pads:
            raise ValueError(f"prompt has {ids.count(self.image_pad_id)} image pads, expected {pads}")
        return np.asarray(ids, np.int32)
