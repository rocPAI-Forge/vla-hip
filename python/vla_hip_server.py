#!/usr/bin/env python3
"""vla-hip behind vla.cpp's ``vla-server`` protocol (ZeroMQ REP + protobuf).

    python python/vla_hip_server.py --gguf gr00tn1d7-libero-object.gguf \\
        [--addr tcp://*:5555] [--proto ../vla.cpp/src/serving/vla.proto]

vla.cpp's eval clients (``eval/client/run_sim_client_direct.py`` for LIBERO)
then drive vla-hip unchanged: they tokenize, normalize state and unnormalize
actions; this server only runs the model. Each ``PredictRequest`` carries the
views (``RGB_U8``, ``F32_RGB_01`` or ``JPEG``) at the model's image side, the
token ids, the state and optionally the noise; without noise the server draws
it from a generator seeded with ``--seed``. The reply holds ``Model.predict``'s
[chunk, action_dim]; for GR00T N1.7 and VLA-JEPA that is the raw normalized
[40][132] / [7][7] chunk vla-server sends too. ``F32_RGB_01`` views reach the
engine as float pixels,
as in vla-server (vla.cpp's SmolVLA and pi0.5 clients resize with bilinear
interpolation, so their pixels are not u8 levels).

``VLA_GR00T_EMBODIMENT`` and ``VLA_HIP_EXPERT_I8`` apply as for ``vla-hip``.
The message types come from vla.cpp's ``vla.proto`` (``--proto`` or
``VLA_CPP_PROTO``), compiled at start with grpcio-tools.

``--oracle path/to/libvla.so`` serves vla.cpp's CPU engine through the same
loop instead (what ``vla-oracle`` runs for the gate), for closed-loop A/B runs
against the oracle on the same machine and simulator.

``--record DIR`` saves every ``--record-every``-th raw request (up to
``--record-max``) as ``DIR/req_NNNN.bin``: real closed-loop observations for
``bench/noise_floor.py``.
"""

import argparse
import ctypes
import io
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_hip

DEFAULT_PROTO = Path(__file__).resolve().parents[2] / "vla.cpp" / "src" / "serving" / "vla.proto"

_i32, _i64, _f32p = ctypes.c_int32, ctypes.c_int64, ctypes.POINTER(ctypes.c_float)


class _Config(ctypes.Structure):  # vla_config in vla.cpp's include/vla.h
    _fields_ = ([(n, _i64) for n in ("n_img", "n_lang", "n_state", "n_prefix", "n_suffix", "n_full",
                                      "hidden", "expert_h", "intermediate", "expert_inter",
                                      "n_q_heads", "n_kv_heads", "head_dim", "q_full_dim",
                                      "kv_full_dim", "n_layers")]
                + [("self_attn_every_n", _i32)]
                + [(n, _i64) for n in ("max_state_dim", "max_action_dim", "real_state_dim",
                                       "real_action_dim")]
                + [("norm_eps", ctypes.c_float), ("min_period", ctypes.c_double),
                   ("max_period", ctypes.c_double), ("num_steps", _i32), ("rms_eps", ctypes.c_float),
                   ("rope_n_dims", _i32), ("rope_mode", _i32), ("rope_freq_base", ctypes.c_float),
                   ("denormalized", _i32)])


class _Image(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("w", _i32), ("h", _i32), ("format", _i32)]


class _Inputs(ctypes.Structure):
    _fields_ = [("images", ctypes.POINTER(_Image)), ("n_images", _i32),
                ("precomputed_img_emb", _f32p), ("n_img_views", _i32),
                ("lang_tokens", ctypes.POINTER(_i32)), ("n_lang", _i32),
                ("state", _f32p), ("noise", _f32p),
                ("attention_mask", ctypes.POINTER(_i32)), ("attention_mask_n", _i32),
                ("timing_detail", _i32)]


class _Stats(ctypes.Structure):
    _fields_ = [(n, ctypes.c_float) for n in ("ms_total", "ms_vision", "ms_inference",
                                              "ms_prefill", "ms_denoise")]


class OracleModel:
    """vla.cpp's libvla behind the calls the server makes on ``vla_hip.Model``.
    Returns what vla.cpp's vla-server sends: [n_suffix, max_action_dim]."""

    def __init__(self, lib, gguf, max_views):
        L = self._lib = ctypes.CDLL(str(lib))
        L.vla_model_load.restype = ctypes.c_void_p
        L.vla_model_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        L.vla_model_config.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        L.vla_predict.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Inputs),
                                  ctypes.POINTER(_f32p), ctypes.POINTER(_i64)]
        L.vla_free_actions.argtypes = [_f32p]
        L.vla_last_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Stats)]
        self._m = L.vla_model_load(None, os.fsencode(str(gguf)), None)
        if not self._m:
            raise RuntimeError(f"vla.cpp: cannot load {gguf}")
        buf = (ctypes.c_char * 4096)()  # room for fields a newer vla_config may append
        L.vla_model_config(self._m, buf)
        cfg = _Config.from_buffer_copy(buf)
        self.chunk, self.max_action_dim = cfg.n_suffix, cfg.max_action_dim
        self.action_dim, self.max_state_dim = cfg.max_action_dim, cfg.max_state_dim
        self.image_side, self.max_views = None, max_views
        self.last_stats = vla_hip.Stats()

    def new_noise(self, rng):
        return rng.standard_normal((self.chunk, self.max_action_dim)).astype(np.float32)

    def predict(self, images, tokens, noise, state=None):
        imgs = [np.ascontiguousarray(im) for im in images]
        for im in imgs:
            if im.dtype not in (np.uint8, np.float32):
                raise ValueError(f"views must be uint8 or float32, got {im.dtype}")
        views = (_Image * len(imgs))(*[_Image(im.ctypes.data, im.shape[1], im.shape[0],
                                              int(im.dtype == np.float32)) for im in imgs])
        tok = np.ascontiguousarray(tokens, np.int32).ravel()
        st = np.zeros(self.max_state_dim, np.float32)
        if state is not None:
            s = np.asarray(state, np.float32).ravel()[:self.max_state_dim]
            st[:s.size] = s
        nz = np.ascontiguousarray(noise, np.float32).ravel()
        if nz.size != self.chunk * self.max_action_dim:
            raise ValueError(f"noise needs {self.chunk * self.max_action_dim} values, got {nz.size}")
        inp = _Inputs(views, len(imgs), None, 0, tok.ctypes.data_as(ctypes.POINTER(_i32)), tok.size,
                      st.ctypes.data_as(_f32p), nz.ctypes.data_as(_f32p), None, 0, 0)
        out, n = _f32p(), _i64()
        if self._lib.vla_predict(self._m, ctypes.byref(inp), ctypes.byref(out), ctypes.byref(n)):
            raise RuntimeError("vla.cpp: predict failed")
        a = np.ctypeslib.as_array(out, (n.value,)).copy()
        self._lib.vla_free_actions(out)
        s = _Stats()
        self._lib.vla_last_stats(self._m, ctypes.byref(s))
        self.last_stats.ms_total, self.last_stats.ms_vision = s.ms_total, s.ms_vision
        self.last_stats.ms_prefix, self.last_stats.ms_denoise = s.ms_prefill, s.ms_denoise
        return a.reshape(-1, self.max_action_dim)


def load_pb(proto):
    from grpc_tools import protoc

    proto = Path(proto).resolve()
    if not proto.exists():
        raise FileNotFoundError(f"{proto} not found; pass --proto or set VLA_CPP_PROTO")
    out = tempfile.mkdtemp(prefix="vla_hip_pb_")
    rc = protoc.main(["protoc", f"--proto_path={proto.parent}", f"--python_out={out}", str(proto)])
    if rc:
        raise RuntimeError(f"protoc failed on {proto}")
    sys.path.insert(0, out)
    import vla_pb2

    return vla_pb2


def decode_image(pb, img, side):
    h, w = img.height, img.width
    if img.encoding == pb.Image.RGB_U8:
        px = np.frombuffer(img.data, np.uint8).reshape(h, w, 3)
    elif img.encoding == pb.Image.F32_RGB_01:
        px = np.frombuffer(img.data, np.float32).reshape(h, w, 3)
    else:
        from PIL import Image

        px = np.asarray(Image.open(io.BytesIO(img.data)).convert("RGB"))
    if side is not None and px.shape != (side, side, 3):
        raise ValueError(f"image {px.shape[1]}x{px.shape[0]}: this model takes {side}x{side}")
    return px


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--addr", default="tcp://*:5555")
    ap.add_argument("--proto", default=os.environ.get("VLA_CPP_PROTO", str(DEFAULT_PROTO)))
    ap.add_argument("--max-views", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="noise generator seed when requests carry none")
    ap.add_argument("--no-graph", action="store_true", help="launch kernels eagerly")
    ap.add_argument("--oracle", metavar="LIBVLA", help="serve vla.cpp's libvla.so (CPU) instead")
    ap.add_argument("--record", metavar="DIR", help="save raw requests to DIR/req_NNNN.bin")
    ap.add_argument("--record-every", type=int, default=5, metavar="N")
    ap.add_argument("--record-max", type=int, default=40, metavar="M")
    ap.add_argument("--timing", metavar="FILE",
                    help="append one JSON line per request: index, arrival time, total and inference ms")
    args = ap.parse_args()
    if args.record:
        Path(args.record).mkdir(parents=True, exist_ok=True)
    timing = open(args.timing, "a", buffering=1) if args.timing else None

    pb = load_pb(args.proto)
    if args.oracle:
        model = OracleModel(args.oracle, args.gguf, args.max_views)
    else:
        model = vla_hip.Model(args.gguf, max_views=args.max_views, use_graph=not args.no_graph)
    rng = np.random.default_rng(args.seed)
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(args.addr)
    print(f"vla-hip-server: {args.gguf} on {args.addr} ({'vla.cpp ' if args.oracle else ''}"
          f"chunk {model.chunk} x {model.action_dim}, up to {model.max_views} views)", flush=True)
    n = saved = 0
    while True:
        msg = sock.recv()
        t0 = time.perf_counter()
        arrived = time.time()
        if args.record and n % args.record_every == 0 and saved < args.record_max:
            (Path(args.record) / f"req_{n:04d}.bin").write_bytes(msg)
            saved += 1
        req = pb.PredictRequest()
        resp = pb.PredictResponse()
        try:
            req.ParseFromString(msg)
            resp.request_id = req.request_id
            images = [decode_image(pb, im, model.image_side) for im in req.images]
            tokens = np.asarray(req.lang_tokens, np.int32)
            state = np.asarray(req.state, np.float32) if len(req.state) else None
            noise = np.asarray(req.noise, np.float32) if len(req.noise) else model.new_noise(rng)
            t1 = time.perf_counter()
            actions = model.predict(images, tokens, noise=noise, state=state)
            t2 = time.perf_counter()
            resp.action_chunk.extend(actions.ravel().tolist())
            resp.chunk_size, resp.action_dim = actions.shape
            st = model.last_stats
            resp.latency_ms_inference = (t2 - t1) * 1e3
            resp.latency_ms_vision = st.ms_vision
            resp.latency_ms_prefill = st.ms_prefix
            resp.latency_ms_denoise = st.ms_denoise
        except Exception as e:  # noqa: BLE001  (a REP socket must answer every request)
            resp.error = f"{type(e).__name__}: {e}"
        resp.latency_ms_total = (time.perf_counter() - t0) * 1e3
        sock.send(resp.SerializeToString())
        if timing:
            timing.write(json.dumps({"n": n, "t": arrived, "ms_total": round(resp.latency_ms_total, 3),
                                     "ms_inference": round(resp.latency_ms_inference, 3)}) + "\n")
        n += 1
        if n == 1 or n % 100 == 0 or resp.error:
            print(f"vla-hip-server: request {n} {resp.latency_ms_inference:.1f} ms"
                  + (f" error: {resp.error}" if resp.error else ""), flush=True)


if __name__ == "__main__":
    main()
