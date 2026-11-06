#!/usr/bin/env python3
"""python/vla_hip_gr00t_server.py against bench/gr00t_sonic.py on the GEAR-SONIC checkpoint.

    python tests/test_gr00t_server.py [--gguf G] [--tokenizer DIR] [--port 5599]

Defaults: GR00T_SONIC_GGUF and the paths of bench/gr00t_sonic.py; SONIC_TOKENIZER,
a directory with Qwen3-VL's tokenizer.json.

Computes two dataset frames' actions in-process the way bench/gr00t_sonic.py does
(the state rounded to float32, as Isaac-GR00T's interface carries it), frees the
model, then asks the server through Isaac-GR00T's wire protocol (msgpack-numpy
over ZeroMQ REQ): ping, get_modality_config, get_action with both frames in one
batch in the nested form, reset; then again with --use-sim-policy-wrapper in
the flat form; kill. The actions must match bit for bit.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "python"))


def call(sock, endpoint, data=None):
    import msgpack_numpy as mnp
    req = {"endpoint": endpoint}
    if data is not None:
        req["data"] = data
    sock.send(mnp.packb(req, default=mnp.encode))
    res = mnp.unpackb(sock.recv(), object_hook=mnp.decode, raw=False)
    if isinstance(res, dict) and "error" in res:
        raise RuntimeError(res["error"])
    return res


def start(args, flat):
    cmd = [sys.executable, str(ROOT / "python/vla_hip_gr00t_server.py"), "--gguf", args.gguf,
           "--embodiment-tag", "unitree_g1_sonic", "--tokenizer", args.tokenizer,
           "--host", "127.0.0.1", "--port", str(args.port)] + (["--use-sim-policy-wrapper"] if flat else [])
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if "listening" in line:
            return p
    raise RuntimeError("server did not start")


def main():
    import gr00t_sonic as gs
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(gs.GGUF))
    ap.add_argument("--tokenizer", default=os.environ.get("SONIC_TOKENIZER", str(ROOT / ".cache/cosmos_r2_tok")))
    ap.add_argument("--port", type=int, default=5599)
    args = ap.parse_args()
    import zmq

    picked = {}
    for s in gs.samples(gs.DS, 2):
        if s[2] in ("squat", "walk and turn around"):
            picked.setdefault(s[2], s)
    data = [picked["squat"], picked["walk and turn around"]]
    noise = np.random.default_rng(7).standard_normal((gs.CHUNK, gs.MAX_DIM)).astype(np.float32)
    model, norm = gs.load_model(args.gguf), gs.Norm(gs.STATS)
    ref = []
    for _, _, task, rgb, raw, _ in data:
        raw32 = raw.astype(np.float32).astype(np.float64)
        act = norm.action(model.predict([gs.image(rgb)], gs.tokens(task), noise, norm.state(raw32)))
        ref.append(act)
    model.close()
    del model

    mod = None
    fail = 0
    for flat in (False, True):
        server = start(args, flat)
        sock = zmq.Context().socket(zmq.REQ)
        sock.setsockopt(zmq.RCVTIMEO, 120000)
        sock.connect(f"tcp://127.0.0.1:{args.port}")
        assert call(sock, "ping")["status"] == "ok"
        mod = call(sock, "get_modality_config")
        cfg = {m: c["as_json"] for m, c in mod.items()}
        video = {cfg["video"]["modality_keys"][0]: np.stack([s[3] for s in data])[:, None]}
        # the groups of each frame's 46-d raw state, in the processor's order (bench/gr00t_sonic.py)
        states, off = {}, 0
        for k in cfg["state"]["modality_keys"]:
            w = gs._state_layout(gs.DS)[k]["end"] - gs._state_layout(gs.DS)[k]["start"]
            states[k] = np.stack([np.asarray(s[4][off:off + w], np.float32) for s in data])[:, None]
            off += w
        lang_key = cfg["language"]["modality_keys"][0]
        if flat:
            obs = {**{f"video.{k}": v for k, v in video.items()},
                   **{f"state.{k}": v for k, v in states.items()},
                   lang_key: [s[2] for s in data]}
        else:
            obs = {"video": video, "state": states, "language": {lang_key: [[s[2]] for s in data]}}
        t0 = time.perf_counter()
        action, info = call(sock, "get_action", {"observation": obs, "options": {"noise": noise}})
        ms = 1e3 * (time.perf_counter() - t0)
        keys = [("action." if flat else "") + k for k in cfg["action"]["modality_keys"]]
        got = np.concatenate([action[k] for k in keys], axis=-1)
        for i, r in enumerate(ref):
            same = got[i].shape == r.shape and np.array_equal(got[i], r)
            print(f"[{'flat' if flat else 'nested'} item {i}: {data[i][2]}] actions {got[i].shape} "
                  f"{'bitwise equal' if same else 'DIFFER max %.3g' % np.abs(got[i] - r).max()} "
                  f"-> {'PASS' if same else 'FAIL'}")
            fail |= not same
        print(f"  round trip of 2 items {ms:.1f} ms, engine " +
              " / ".join(f"{x:.1f}" for x in info["vla_hip_ms"]) + " ms")
        if not flat:
            one = {"video": {k: v[:1] for k, v in video.items()},
                   "state": {k: v[:1] for k, v in states.items()},
                   "language": {lang_key: [[data[0][2]]]}}
            rt, eng = [], []
            for _ in range(30):
                t0 = time.perf_counter()
                _, info = call(sock, "get_action", {"observation": one, "options": None})
                rt.append(1e3 * (time.perf_counter() - t0))
                eng.append(info["vla_hip_ms"][0])
            print(f"  one 640x480 frame back to back, 30 calls: round trip p50 "
                  f"{np.percentile(rt, 50):.1f} p99 {np.percentile(rt, 99):.1f} ms, "
                  f"engine p50 {np.percentile(eng, 50):.1f} ms")
            eng = []
            for j in range(10):  # the two prompts' geometries alternate: a graph each
                d = data[j % 2]
                alt = {"video": {k: v[j % 2:j % 2 + 1] for k, v in video.items()},
                       "state": {k: v[j % 2:j % 2 + 1] for k, v in states.items()},
                       "language": {lang_key: [[d[2]]]}}
                eng.append(call(sock, "get_action", {"observation": alt, "options": None})[1]["vla_hip_ms"][0])
            print("  prompts alternating, engine ms: " + " ".join(f"{x:.1f}" for x in eng))
        assert call(sock, "reset", {"options": None}) == {}
        call(sock, "kill")
        server.wait(timeout=60)
    print("test_gr00t_server: " + ("FAIL" if fail else "PASS"))
    return fail


if __name__ == "__main__":
    sys.exit(main())
