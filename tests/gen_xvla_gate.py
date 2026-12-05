#!/usr/bin/env python3
"""Write the X-VLA gate input sets under tests/data/xvla_gate/ and their references.

    gen_xvla_gate.py [--out tests/data/xvla_gate] [--model DIR] [--ref GGUF]

Views are 224x224 (the client resizes LIBERO's frames to that, bicubic),
built from the real scene tests/data/front/image0.rgb as in
gen_vla_adapter_gate.py: the scene resized and a centre crop of it, or noise.
Prompts are LIBERO tasks through the checkpoint's BartTokenizer as X-VLA's
processor calls it (padding to 50 with id 1, truncation). The state is the
LIBERO client's 20-vector: end-effector position, the rotation's first two
columns, gripper 0, then ten zeros. Noise is N(0, 1) [30][20].

With --ref, Embodied.cpp's xvla-parity (XVLA_PARITY, default its
build-xvla-cpu) replays every set on the CPU: ref.f32 with
VLA_XVLA_F32_WEIGHTS=1 (the gate's reference) and ref_bf16.f32 with its
default BF16 weights (how far Embodied.cpp's own BF16 path lands). Domain 3
(LIBERO), as vla-hip's VLA_XVLA_DOMAIN default.

    gen_xvla_gate.py --ref GGUF --time front [--runs 3]

times xvla-parity's predict on an existing set, BF16 then F32 weights (its
threads: min(cores, 8)), and prints each run and the median.
"""

import argparse
import os
import re
import statistics
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 224
CHUNK, ACTION_DIM, STATE_DIM = 30, 20, 20
DOMAIN = 3
TASKS = {
    "soup": "pick up the alphabet soup and place it in the basket",
    "bowl": "put the black bowl on the plate",
    "drawer": "open the top drawer and put the bowl inside",
    "stove": "turn on the stove and put the moka pot on it",
}


def resize(px, box=None):
    im = Image.fromarray(px)
    if box:
        im = im.crop(box)
    return np.asarray(im.resize((SIDE, SIDE), Image.BICUBIC))


def state(seed):
    rng = np.random.default_rng(100 + seed)
    pos = rng.uniform([-0.2, -0.3, 0.8], [0.2, 0.3, 1.2])
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    s = np.zeros(STATE_DIM, np.float32)
    s[:3] = pos
    s[3:6] = rot[:, 0]
    s[6:9] = rot[:, 1]
    return s


def parity(exe, gguf, d, views, tokens, st, noise, f32, write=True):
    """Returns xvla-parity's predict time (ms, its "total")."""
    with tempfile.TemporaryDirectory() as tmp:
        with open(Path(tmp) / "xvla_parity_inputs.bin", "wb") as f:
            f.write(struct.pack("<iii", len(views), DOMAIN, len(tokens)))
            f.write(np.asarray(tokens, np.int32).tobytes())
            for v in views:
                f.write(np.ascontiguousarray(v, np.uint8).tobytes())
            f.write(st.astype(np.float32).tobytes())
            f.write(noise.astype(np.float32).tobytes())
        env = dict(os.environ)
        env.pop("VLA_XVLA_F32_WEIGHTS", None)
        if f32:
            env["VLA_XVLA_F32_WEIGHTS"] = "1"
        log = subprocess.run([exe, gguf, tmp], check=True, env=env, capture_output=True,
                             text=True).stdout
        out = np.fromfile(Path(tmp) / "xvla_parity_out.bin", np.float32)
    if write:
        out.tofile(d / ("ref.f32" if f32 else "ref_bf16.f32"))
    return float(re.search(r"total=([0-9.]+) ms", log).group(1))


def time_set(exe, gguf, d, runs):
    """xvla-parity's predict on set d, BF16 then F32 weights: median of runs."""
    views = [np.fromfile(p, np.uint8) for p in sorted(d.glob("image*.rgb"))]
    tokens = np.fromfile(d / "tokens.i32", np.int32)
    st = np.fromfile(d / "state.f32", np.float32)
    noise = np.fromfile(d / "noise.f32", np.float32)
    for f32 in (False, True):
        ms = [parity(exe, gguf, d, views, tokens, st, noise, f32, write=False) for _ in range(runs)]
        print(f"xvla-parity {'F32' if f32 else 'BF16'} {d.name}: "
              f"{' '.join(f'{x:.1f}' for x in ms)} ms, median {statistics.median(ms):.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/xvla_gate")
    ap.add_argument("--model", default="/home/amd/HF-MODELS/xvla-libero")
    ap.add_argument("--ref", help="GGUF to replay the sets through xvla-parity")
    ap.add_argument("--time", metavar="SET", help="time xvla-parity on an existing set (needs --ref)")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()
    exe = os.environ.get("XVLA_PARITY",
                         "/home/amd/Repo/Embodied.cpp/build-xvla-cpu/xvla-parity")
    if args.time:
        if not args.ref:
            ap.error("--time needs --ref GGUF")
        time_set(exe, args.ref, Path(args.out) / args.time, args.runs)
        return
    from transformers import BartTokenizerFast

    tok = BartTokenizerFast.from_pretrained(args.model)

    scene = np.fromfile("tests/data/front/image0.rgb", np.uint8).reshape(512, 512, 3)
    front = resize(scene)
    zoom = resize(scene, (102, 102, 410, 410))
    bright = [np.clip(x.astype(np.int32) * 14 // 10 + 20, 0, 255).astype(np.uint8)
              for x in (front, zoom)]
    rng = np.random.default_rng(7)
    rand = [rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8) for _ in range(2)]

    # name: (views, task, seed)
    cases = {
        "front": ([front, zoom], "soup", 0),
        "state1": ([front, zoom], "soup", 1),
        "bowl": ([front, zoom], "bowl", 2),
        "drawer": ([front, zoom], "drawer", 3),
        "swapviews": ([zoom, front], "stove", 4),
        "bright": (bright, "bowl", 5),
        "randimg": (rand, "drawer", 6),
        "oneview": ([front], "soup", 7),
    }
    for name, (views, task, seed) in cases.items():
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(views):
            np.ascontiguousarray(v, dtype=np.uint8).tofile(d / f"image{i}.rgb")
        ids = tok(TASKS[task], padding="max_length", max_length=50, truncation=True)["input_ids"]
        np.asarray(ids, np.int32).tofile(d / "tokens.i32")
        (d / "instruction.txt").write_text(TASKS[task] + "\n")
        st = state(seed)
        st.tofile(d / "state.f32")
        noise = np.random.default_rng(seed).standard_normal((CHUNK, ACTION_DIM)).astype(np.float32)
        noise.tofile(d / "noise.f32")
        if args.ref:
            parity(exe, args.ref, d, views, ids, st, noise, True)
            parity(exe, args.ref, d, views, ids, st, noise, False)
        print(f"{name}: {len(views)} views, {sum(i != 1 for i in ids)} tokens")


if __name__ == "__main__":
    main()
