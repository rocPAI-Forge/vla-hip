#!/usr/bin/env python3
"""Write the TurboVLA gate input sets under tests/data/turbovla_gate/.

    gen_turbovla_gate.py [--out tests/data/turbovla_gate]

Two 256x256 views (agentview, wrist) built from the real scene
tests/data/front/image0.rgb as in gen_gr00t_gate.py: the scene resized and a
centre crop of it, or noise. Tokens are bert-base-uncased ids with [CLS] and
[SEP] and no padding, as vla.cpp's client sends them; the GGUF's table pads a
training instruction to its batch's length (11, 14 or 21) and anything else
to 21, and "padded" sends trailing [PAD]s to pick the length itself. State is
the client's mean / std normalized 8-D state, drawn from N(0, 1). TurboVLA has
no noise; noise.f32 is zeros of the chunk's size for ./vla-oracle.
ref.f32 files come from ./vla-oracle: REGEN=1 tests/run_gate_turbovla.sh.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 256
CHUNK, ACTION_DIM, STATE_DIM = 12, 7, 8
PROMPTS = {
    # "put the bowl on the plate" (padded to 11)
    "bowl": [101, 2404, 1996, 4605, 2006, 1996, 5127, 102],
    # "pick up the alphabet soup and place it in the basket" (14)
    "soup": [101, 4060, 2039, 1996, 12440, 11350, 1998, 2173, 2009, 1999, 1996, 10810, 102],
    # "put both the cream cheese box and the butter in the basket" (21)
    "cheese": [101, 2404, 2119, 1996, 6949, 8808, 3482, 1998, 1996, 12136, 1999, 1996, 10810,
               102],
    # "pick up the red cup" (not a training instruction: 21)
    "redcup": [101, 4060, 2039, 1996, 2417, 2452, 102],
    # "pick up the bowl. put it on the plate" (two sub-sentences, 21)
    "twosent": [101, 4060, 2039, 1996, 4605, 1012, 2404, 2009, 2006, 1996, 5127, 102],
    # "turn on the stove" (11)
    "stove": [101, 2735, 2006, 1996, 16247, 102],
    # "put the wine bottle on the rack" (11)
    "wine": [101, 2404, 1996, 4511, 5835, 2006, 1996, 14513, 102],
}


def resize(px, box=None):
    im = Image.fromarray(px)
    if box:
        im = im.crop(box)
    return np.asarray(im.resize((SIDE, SIDE), Image.BICUBIC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/turbovla_gate")
    args = ap.parse_args()

    scene = np.fromfile("tests/data/front/image0.rgb", np.uint8).reshape(512, 512, 3)
    front = resize(scene)
    zoom = resize(scene, (102, 102, 410, 410))
    bright = [np.clip(x.astype(np.int32) * 14 // 10 + 20, 0, 255).astype(np.uint8)
              for x in (front, zoom)]
    rng = np.random.default_rng(7)
    rand = [rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8) for _ in range(2)]

    # name: (views, tokens, state seed)
    cases = {
        "front": ([front, zoom], PROMPTS["bowl"], 0),
        "soup": ([front, zoom], PROMPTS["soup"], 1),
        "cheese": ([front, zoom], PROMPTS["cheese"], 2),
        "redcup": ([front, zoom], PROMPTS["redcup"], 3),
        "twosent": ([front, zoom], PROMPTS["twosent"], 4),
        "padded": ([front, zoom], PROMPTS["stove"] + [0] * 10, 5),
        "swapbright": ([bright[1], bright[0]], PROMPTS["wine"], 6),
        "randimg": (rand, PROMPTS["soup"], 7),
    }
    for name, (views, tokens, seed) in cases.items():
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(views):
            np.ascontiguousarray(v, dtype=np.uint8).tofile(d / f"image{i}.rgb")
        np.asarray(tokens, np.int32).tofile(d / "tokens.i32")
        np.random.default_rng(seed).standard_normal(STATE_DIM).astype(np.float32).tofile(
            d / "state.f32")
        np.zeros(CHUNK * ACTION_DIM, np.float32).tofile(d / "noise.f32")
        print(f"{name}: {len(views)} views, {len(tokens)} tokens")


if __name__ == "__main__":
    main()
