#!/usr/bin/env python3
"""Isaac-GR00T's policy-server protocol in front of vla-hip, for GR00T N1.7 GGUFs.

    python python/vla_hip_gr00t_server.py --gguf gr00t-sonic.gguf \\
        --embodiment-tag unitree_g1_sonic --tokenizer DIR [--port 5555] \\
        [--use-sim-policy-wrapper] [--seed 0] [--api-token T] [--oracle LIBVLA]

A drop-in for Isaac-GR00T's `python -m gr00t.eval.run_gr00t_server` (3df8b38,
the commit that added the unitree_g1_sonic embodiment): ZeroMQ REP on
tcp://HOST:PORT, msgpack-numpy requests {"endpoint", "data", "api_token"}, the
endpoints ping, kill, reset, get_modality_config and get_action. get_action
takes Gr00tPolicy's nested observation (video {key: uint8 (B, T, H, W, 3)},
state {key: float32 (B, T, D)}, language {key: [[str]] per batch item}) or,
with --use-sim-policy-wrapper, the flat one ('video.key', 'state.key', the
language key: [str] per item), and answers ({key, or 'action.key': float32
(B, horizon, D)}, {"vla_hip_ms", "pre_ms", "post_ms": [per item]}): the
engine's time, and the server's own before (image, prompt, state) and after
(unnormalizing). --oracle serves vla.cpp's libvla.so (its CPU or ROCm build)
in vla-hip's place, through python/vla_hip_server.py's OracleModel.

Everything else comes from the GGUF that vla.cpp's converter writes: the
embodiment's modality config (processor_config_json), its statistics
(statistics_json), its projector slot (embodiment_id_mapping) and the image
sizes. Observations follow Isaac-GR00T's eval path, as bench/gr00t_sonic.py
does: letterbox to square, shortest edge, centre crop, shortest edge; the
prompt lower-cased without punctuation in the Qwen3-VL chat template, from
--tokenizer's tokenizer.json (e.g. Qwen/Qwen3-VL-2B-Instruct's); q01 / q99
min-max state normalisation (min / max without use_percentiles), clipped.
Not covered (refused at start): relative actions, sin / cos and mean / std
state encodings, more than one state frame. options={"noise": float32
[40, 132]} replaces the server's noise draw for that call.
"""

import argparse
import json
import os
import re
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

A = "gr00t_n1_7."
CHUNK, MAX_DIM = 40, 132


def gguf_kv(path, keys):
    """The wanted scalar and string metadata of a GGUF file."""
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q",
           11: "<q", 12: "<d"}
    want, out = set(keys), {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF" or struct.unpack("<I", f.read(4))[0] < 2:
            raise ValueError(f"{path}: not a GGUF v2+ file")
        _, n_kv = struct.unpack("<QQ", f.read(16))

        def string():
            return f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8")

        def value(t, keep):
            if t == 8:
                s = string()
                return s if keep else None
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et in fmt and not keep:
                    f.seek(n * struct.calcsize(fmt[et]), 1)
                    return None
                return [value(et, keep) for _ in range(n)]
            return struct.unpack(fmt[t], f.read(struct.calcsize(fmt[t])))[0]

        for _ in range(n_kv):
            k = string()
            v = value(struct.unpack("<I", f.read(4))[0], k in want)
            if k in want:
                out[k] = v
    return out


class Gr00tPolicy:
    """One embodiment of a GR00T N1.7 GGUF behind Gr00tPolicy.get_action's interface."""

    def __init__(self, gguf, tag, tokenizer, seed=0, oracle=None):
        kv = gguf_kv(gguf, [A + k for k in (
            "processor_config_json", "statistics_json", "embodiment_id_mapping",
            "image_target_size", "shortest_image_edge", "crop_fraction",
            "n_img_tokens_per_view", "image_token_index", "action_horizon", "action_dim",
            "max_state_dim")])
        proc = json.loads(kv[A + "processor_config_json"]).get("processor_kwargs", {})
        mods = proc.get("modality_configs", {})
        if tag not in mods:
            raise SystemExit(f"{gguf}: no modality config for '{tag}'; have {sorted(mods)}")
        if tag not in json.loads(kv[A + "embodiment_id_mapping"]):
            raise SystemExit(f"{gguf}: '{tag}' is not in the embodiment mapping")
        self.cfg = mods[tag]
        stats = json.loads(kv[A + "statistics_json"])[tag]
        st, ac = self.cfg["state"], self.cfg["action"]
        if len(st["delta_indices"]) != 1 or st.get("sin_cos_embedding_keys") or \
                st.get("mean_std_embedding_keys") or proc.get("apply_sincos_state_encoding"):
            raise SystemExit(f"'{tag}': state history or sin/cos / mean-std encodings are not covered")
        if proc.get("use_relative_action") and any(
                str(c.get("rep", "")).upper() == "RELATIVE" for c in ac.get("action_configs") or []):
            raise SystemExit(f"'{tag}': relative actions are not covered")
        lo, hi = ("q01", "q99") if proc.get("use_percentiles", True) else ("min", "max")

        def bounds(group, keys):
            return [(np.asarray(stats[group][k][lo], np.float64).ravel(),
                     np.asarray(stats[group][k][hi], np.float64).ravel()) for k in keys]

        self.views, self.t_video = self.cfg["video"]["modality_keys"], len(self.cfg["video"]["delta_indices"])
        self.state_keys, self.action_keys = st["modality_keys"], ac["modality_keys"]
        self.horizon = min(len(ac["delta_indices"]), int(kv[A + "action_horizon"]))
        self.lang_key = self.cfg["language"]["modality_keys"][0]
        sb, self.ab = bounds("state", self.state_keys), bounds("action", self.action_keys)
        self.s_lo, self.s_hi = np.concatenate([b[0] for b in sb]), np.concatenate([b[1] for b in sb])
        self.s_mask = ~np.isclose(self.s_hi, self.s_lo)
        if sum(b[0].size for b in self.ab) > int(kv[A + "action_dim"]) or \
                self.s_lo.size > int(kv[A + "max_state_dim"]):
            raise SystemExit(f"'{tag}': statistics wider than the model")
        self.formalize = proc.get("formalize_language", True)
        self.side, self.edge = int(kv[A + "image_target_size"]), int(kv[A + "shortest_image_edge"])
        self.crop = float(kv[A + "crop_fraction"])

        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(Path(tokenizer) / "tokenizer.json"))
        tid = self.tok.token_to_id
        self.head = self.tok.encode("<|im_start|>user\n", add_special_tokens=False).ids
        self.tail = self.tok.encode("<|im_end|>\n", add_special_tokens=False).ids
        self.view = ([tid("<|vision_start|>")] + [int(kv[A + "image_token_index"])] *
                     int(kv[A + "n_img_tokens_per_view"]) + [tid("<|vision_end|>")])

        os.environ["VLA_GR00T_EMBODIMENT"] = tag
        n = self.t_video * len(self.views)
        if oracle:
            from vla_hip_server import OracleModel
            self.model = OracleModel(oracle, gguf, n)
        else:
            import vla_hip
            self.model = vla_hip.Model(gguf, max_views=n)
        self.rng = np.random.default_rng(seed)
        # the first call loads kernels and captures a graph: keep that out of the first request
        self.model.predict([np.zeros((self.side, self.side, 3), np.uint8)] * n, self.tokens("stand", n),
                           np.zeros((CHUNK, MAX_DIM), np.float32), self.state(np.zeros(self.s_lo.size)))

    def modality_config(self):
        return {m: {"__ModalityConfig__": True, "as_json": c} for m, c in self.cfg.items()}

    def image(self, rgb):
        """[H, W, 3] uint8 -> [side, side, 3] uint8, Isaac-GR00T's eval transform."""
        import cv2

        def shortest(img):
            h, w = img.shape[:2]
            s = self.edge / min(h, w)
            if s == 1.0:
                return img
            return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)

        rgb = np.ascontiguousarray(rgb, np.uint8)
        h, w = rgb.shape[:2]
        if h != w:
            s = max(h, w)
            top, left = (s - h) // 2, (s - w) // 2
            rgb = cv2.copyMakeBorder(rgb, top, s - h - top, left, s - w - left,
                                     cv2.BORDER_CONSTANT, value=0)
        rgb = shortest(rgb)
        h, w = rgb.shape[:2]
        ch, cw = int(h * self.crop), int(w * self.crop)
        y, x = (h - ch) // 2, (w - cw) // 2
        rgb = shortest(rgb[y:y + ch, x:x + cw])
        if rgb.shape[:2] != (self.side, self.side):
            rgb = cv2.resize(rgb, (self.side, self.side), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(rgb)

    def tokens(self, text, n_images):
        if self.formalize:
            text = re.sub(r"[^\w\s]", "", text.lower())
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return np.asarray(self.head + self.view * n_images + ids + self.tail, np.int32)

    def state(self, raw):
        out = np.zeros(raw.size, np.float64)
        m = self.s_mask
        out[m] = 2 * (raw[m] - self.s_lo[m]) / (self.s_hi[m] - self.s_lo[m]) - 1
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def nest(self, obs):
        """--use-sim-policy-wrapper's flat observation in Gr00tPolicy's nested form."""
        return {"video": {k: obs[f"video.{k}"] for k in self.views},
                "state": {k: obs[f"state.{k}"] for k in self.state_keys},
                "language": {self.lang_key: [[str(s)] for s in obs[self.lang_key]]}}

    def get_action(self, observation, options=None, flat=False):
        obs = self.nest(observation) if flat else observation
        video, state, lang = obs["video"], obs["state"], obs["language"]
        n = len(video[self.views[0]])
        out = {k: np.zeros((n, self.horizon, b[0].size), np.float32)
               for k, b in zip(self.action_keys, self.ab)}
        ms, pre, post = [], [], []
        for i in range(n):
            t0 = time.perf_counter()
            imgs = [self.image(np.asarray(video[v][i][t]))
                    for t in range(self.t_video) for v in self.views]
            raw = np.concatenate([np.asarray(state[k][i][-1], np.float64).ravel()
                                  for k in self.state_keys])
            noise = (options or {}).get("noise")
            if noise is None:
                noise = self.rng.standard_normal((CHUNK, MAX_DIM)).astype(np.float32)
            ids, st = self.tokens(lang[self.lang_key][i][0], len(imgs)), self.state(raw)
            t1 = time.perf_counter()
            chunk = self.model.predict(imgs, ids, noise, st)
            t2 = time.perf_counter()
            ms.append(self.model.last_stats.ms_total)
            off = 0
            for k, (lo, hi) in zip(self.action_keys, self.ab):
                a = np.clip(chunk[:self.horizon, off:off + lo.size].astype(np.float64), -1.0, 1.0)
                out[k][i] = (a + 1) / 2 * (hi - lo) + lo
                off += lo.size
            pre.append(1e3 * (t1 - t0))
            post.append(1e3 * (time.perf_counter() - t2))
        if flat:
            out = {f"action.{k}": v for k, v in out.items()}
        # vla_hip_ms is the engine's own time (vla.cpp's with --oracle); the others are this server's
        return out, {"vla_hip_ms": ms, "pre_ms": pre, "post_ms": post}


def serve(policy, host, port, api_token=None, flat=False):
    import msgpack_numpy as mnp
    import zmq
    sock = zmq.Context().socket(zmq.REP)
    sock.bind(f"tcp://{host}:{port}")
    state = {"running": True}
    endpoints = {
        "ping": (lambda: {"status": "ok", "message": "Server is running"}, False),
        "kill": (lambda: state.update(running=False), False),
        "reset": (lambda options=None: {}, True),
        "get_modality_config": (policy.modality_config, False),
        "get_action": (lambda observation, options=None:
                       list(policy.get_action(observation, options, flat)), True),
    }
    print(f"vla-hip-gr00t-server: listening on {sock.getsockopt_string(zmq.LAST_ENDPOINT)}",
          flush=True)
    while state["running"]:
        msg = sock.recv()
        try:
            req = mnp.unpackb(msg, object_hook=mnp.decode, raw=False)
            if api_token is not None and req.get("api_token") != api_token:
                sock.send(mnp.packb({"error": "Unauthorized: Invalid API token"}))
                continue
            name = req.get("endpoint", "get_action")
            if name not in endpoints:
                raise ValueError(f"Unknown endpoint: {name}")
            fn, takes = endpoints[name]
            res = fn(**req.get("data", {})) if takes else fn()
            sock.send(mnp.packb(res, default=mnp.encode))
        except Exception as e:  # the client gets {"error"}, as from Isaac-GR00T's server
            traceback.print_exc()
            sock.send(mnp.packb({"error": str(e)}))
    sock.close(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--embodiment-tag", required=True)
    ap.add_argument("--tokenizer", required=True, help="directory with the Qwen3-VL tokenizer.json")
    ap.add_argument("--host", default="*")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--use-sim-policy-wrapper", action="store_true")
    ap.add_argument("--api-token", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--oracle", metavar="LIBVLA",
                    help="serve vla.cpp's libvla.so (its CPU or ROCm build) instead, for A/B runs")
    a = ap.parse_args()
    t0 = time.perf_counter()
    policy = Gr00tPolicy(a.gguf, a.embodiment_tag, a.tokenizer, a.seed, a.oracle)
    print(f"vla-hip-gr00t-server: {a.gguf} ({a.embodiment_tag}{', vla.cpp ' + a.oracle if a.oracle else ''}) "
          f"loaded in {time.perf_counter() - t0:.1f} s", flush=True)
    serve(policy, a.host, a.port, a.api_token, a.use_sim_policy_wrapper)


if __name__ == "__main__":
    main()
