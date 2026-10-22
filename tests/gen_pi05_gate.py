#!/usr/bin/env python3
"""Write the extra pi05 gate input sets under tests/data/pi05_gate/.

    gen_pi05_gate.py [--out tests/data/pi05_gate]

Each case starts from the tests/data/pi05_2v fixture (images, tokens, state)
and changes the denoise noise and / or the images. The real-scene image is
tests/data/front/image0.rgb (512x512) resized to 224. ref.f32 files come from
./vla-oracle: REGEN=1 tests/run_gate_pi05.sh.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

FIX = Path("tests/data/pi05_2v")
SIDE = 224


def noise(seed):
    return np.random.default_rng(seed).standard_normal(50 * 32).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/pi05_gate")
    args = ap.parse_args()

    img = [np.fromfile(FIX / f"image{v}.rgb", np.uint8).reshape(SIDE, SIDE, 3) for v in range(2)]
    front = np.fromfile("tests/data/front/image0.rgb", np.uint8).reshape(512, 512, 3)
    front = np.asarray(Image.fromarray(front).resize((SIDE, SIDE), Image.BICUBIC))
    fix_noise = np.fromfile(FIX / "noise.f32", np.float32)
    bright = [np.clip(x * 1.4 + 20, 0, 255).astype(np.uint8) for x in img]
    rng = np.random.default_rng(7)
    rand = [rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8) for _ in range(2)]

    # seed1 / seed3 contain gripper steps that sit between the two gripper modes
    cases = {
        "seed1": (img[0], img[1], noise(1)),
        "seed3": (img[0], img[1], noise(3)),
        "swapviews": (img[1], img[0], fix_noise),
        "bright": (bright[0], bright[1], noise(7)),
        "front": (front, img[1], noise(8)),
        "front2": (front, front[:, ::-1], noise(9)),
        "randimg": (rand[0], rand[1], noise(10)),
    }
    for name, (a, b, n) in cases.items():
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(a).tofile(d / "image0.rgb")
        np.ascontiguousarray(b).tofile(d / "image1.rgb")
        n.tofile(d / "noise.f32")
        for f in ("state.f32", "tokens.i32"):
            (d / f).write_bytes((FIX / f).read_bytes())
        print(d)


if __name__ == "__main__":
    main()
