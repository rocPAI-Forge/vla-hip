#!/usr/bin/env python3
"""Write the VLA-JEPA gate input sets under tests/data/vlajepa_gate/.

    gen_vlajepa_gate.py [--out tests/data/vlajepa_gate]

Views are 256x256 (image_target_size), built as in gen_gr00t_gate.py from the
real scene tests/data/front/image0.rgb. Prompts are the vla.cpp client's
VLA-JEPA prompt (eval/client/vla_cpp_client.py, VLA_JEPA_PROMPT_TPL) in the
Qwen3-VL chat template, as the Qwen/Qwen3-VL-2B-Instruct tokenizer with the
28 <|action_i|> tokens and <|embodied_action|> added encodes it, with one
<|image_pad|> per view expanded to 64 tokens. "noslots" passes the template
without vision blocks so the image tokens get prepended. State is MEAN_STD
normalized in the client, so it is drawn from N(0, 1).
ref.f32 files come from ./vla-oracle: REGEN=1 tests/run_gate_vlajepa.sh.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 256
CHUNK, ACTION_DIM, STATE_DIM = 7, 7, 8
IMG_PAD, PER_VIEW = 151655, 64
VISION_START, VISION_END = 151652, 151653
HEAD = [151644, 872, 198]                 # <|im_start|>user\n
TAIL = [151645, 198, 151644, 77091, 198]  # <|im_end|>\n<|im_start|>assistant\n
# <|action_0|> x 8, <|action_1|> x 8, <|action_2|> x 8
ACTION = [151669] * 8 + [151670] * 8 + [151671] * 8
# " and produce the corresponding policy actions "
MID = [323, 8193, 279, 12159, 4842, 6168, 220]
EMBODIED = [151697] * 32 + [13]           # <|embodied_action|> x 32, "."
# "Your task is {task}. Infer the temporal dynamics from frames "
PRE = {
    # "pick up the alphabet soup and place it in the basket"
    "soup": [7771, 3383, 374, 3735, 705, 279, 27790, 19174, 323, 1992, 432, 304, 279, 14024,
             13, 62658, 279, 35915, 29195, 504, 14087, 220],
    # "put both the cream cheese box and the butter in the basket"
    "cheese": [7771, 3383, 374, 2182, 2176, 279, 12644, 17163, 3745, 323, 279, 14100, 304,
               279, 14024, 13, 62658, 279, 35915, 29195, 504, 14087, 220],
}


def prompt(task, n_views):
    ids = list(HEAD)
    for _ in range(n_views):
        ids += [VISION_START] + [IMG_PAD] * PER_VIEW + [VISION_END]
    return ids + PRE[task] + ACTION + MID + EMBODIED + TAIL


def resize(px, box=None):
    im = Image.fromarray(px)
    if box:
        im = im.crop(box)
    return np.asarray(im.resize((SIDE, SIDE), Image.BICUBIC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/vlajepa_gate")
    args = ap.parse_args()

    scene = np.fromfile("tests/data/front/image0.rgb", np.uint8).reshape(512, 512, 3)
    front = resize(scene)
    zoom = resize(scene, (102, 102, 410, 410))
    bright = [np.clip(x.astype(np.int32) * 14 // 10 + 20, 0, 255).astype(np.uint8)
              for x in (front, zoom)]
    rng = np.random.default_rng(7)
    rand = [rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8) for _ in range(2)]

    # name: (views, tokens, noise seed)
    cases = {
        "front": ([front, zoom], prompt("soup", 2), 0),
        "seed1": ([front, zoom], prompt("soup", 2), 1),
        "swapviews": ([zoom, front], prompt("soup", 2), 0),
        "bright": (bright, prompt("cheese", 2), 7),
        "flip": ([front[:, ::-1], zoom[:, ::-1]], prompt("cheese", 2), 9),
        "randimg": (rand, prompt("cheese", 2), 10),
        "oneview": ([front], prompt("soup", 1), 11),
        "noslots": ([front, zoom], prompt("soup", 0), 12),
    }
    for i, (name, (views, ids, seed)) in enumerate(cases.items()):
        d = Path(args.out) / name
        d.mkdir(parents=True, exist_ok=True)
        for v, px in enumerate(views):
            np.ascontiguousarray(px, dtype=np.uint8).tofile(d / f"image{v}.rgb")
        np.asarray(ids, dtype=np.int32).tofile(d / "tokens.i32")
        st = np.random.default_rng(100 + i).normal(0.0, 1.0, STATE_DIM).astype(np.float32)
        st.tofile(d / "state.f32")
        noise = np.random.default_rng(seed).standard_normal((CHUNK, ACTION_DIM))
        noise.astype(np.float32).tofile(d / "noise.f32")
        print(f"{d}: {len(views)} view(s), {len(ids)} tokens")


if __name__ == "__main__":
    main()
