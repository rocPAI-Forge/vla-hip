#!/usr/bin/env python3
"""Write the VLA-Adapter gate input sets under tests/data/vla_adapter_gate/.

    gen_vla_adapter_gate.py [--out tests/data/vla_adapter_gate]

Views are 224x224 (the towers' size), built from the real scene
tests/data/front/image0.rgb as in gen_gr00t_gate.py: the scene resized and a
centre crop of it, or noise. Prompts are vla.cpp's client's VLA-Adapter chat
template (eval/client/vla_cpp_client.py, VLA_ADAPTER_PROMPT_TPL) as the
VLA-Adapter/LIBERO-Object-Pro tokenizer encodes it without special tokens.
The client q01 / q99-normalizes the state into [-1, 1], so it is drawn from
U(-1, 1). VLA-Adapter has no noise; noise.f32 is zeros of the chunk's size for
./vla-oracle. ref.f32 files come from ./vla-oracle: REGEN=1
tests/run_gate_vla_adapter.sh.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 224
CHUNK, ACTION_DIM, STATE_DIM = 8, 7, 8
HEAD = [151644, 8948, 198, 2610, 525, 1207, 16948, 11, 3465, 553, 54364, 14817, 13, 1446, 525,
        264, 10950, 17847, 13, 151645, 198, 151644, 872, 198, 3838, 1917, 1265, 279, 12305, 1896,
        311]                                # system turn, "<|im_start|>user\nWhat action should the robot take to"
TAIL = [30, 151645, 198, 151644, 77091, 198]  # "?<|im_end|>\n<|im_start|>assistant\n"
TASKS = {
    "soup": [3735, 705, 279, 27790, 19174, 323, 1992, 432, 304, 279, 14024],  # pick up the alphabet soup and place it in the basket
    "cheese": [3735, 705, 279, 12644, 17163, 323, 1992, 432, 304, 279, 14024],  # ... cream cheese ...
    "milk": [3735, 705, 279, 14074, 323, 1992, 432, 304, 279, 14024],  # pick up the milk and place it in the basket
}


def prompt(task):
    return HEAD + TASKS[task] + TAIL


def resize(px, box=None):
    im = Image.fromarray(px)
    if box:
        im = im.crop(box)
    return np.asarray(im.resize((SIDE, SIDE), Image.BICUBIC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/vla_adapter_gate")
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
        "front": ([front, zoom], prompt("soup"), 0),
        "state1": ([front, zoom], prompt("soup"), 1),
        "cheese": ([front, zoom], prompt("cheese"), 2),
        "milk": ([front, zoom], prompt("milk"), 3),
        "swapviews": ([zoom, front], prompt("soup"), 4),
        "bright": (bright, prompt("cheese"), 5),
        "randimg": (rand, prompt("milk"), 6),
        "oneview": ([front], prompt("soup"), 7),
    }
    for name, (views, tokens, seed) in cases.items():
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(views):
            np.ascontiguousarray(v, dtype=np.uint8).tofile(d / f"image{i}.rgb")
        np.asarray(tokens, np.int32).tofile(d / "tokens.i32")
        np.random.default_rng(seed).uniform(-1, 1, STATE_DIM).astype(np.float32).tofile(
            d / "state.f32")
        np.zeros(CHUNK * ACTION_DIM, np.float32).tofile(d / "noise.f32")
        print(f"{name}: {len(views)} views, {len(tokens)} tokens")


if __name__ == "__main__":
    main()
