#!/usr/bin/env python3
"""Write one SmolVLA inputs directory (see src/io.h) with fixed seeds.

    gen_inputs.py --out tests/data/front --image ../vla.cpp/assets/front.jpg \
        --text "pick up the black bowl" --seed 0
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

SIDE = 512
CHUNK = 50
MAX_ACTION = 32
REAL_STATE = 8
TOKENIZER = "HuggingFaceTB/SmolVLM2-500M-Instruct"
MAX_LEN = 48


def tokens_for(text):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    text = text if text.endswith("\n") else text + "\n"
    return tok(text, truncation=True, max_length=MAX_LEN)["input_ids"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--image", action="append", default=[], help="repeat for more views")
    ap.add_argument("--text", default="pick up the black bowl")
    ap.add_argument("--tokens", help="comma-separated ids; skips the tokenizer")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    images = args.image or [None]
    for v, path in enumerate(images):
        if path is None:
            px = rng.integers(0, 256, size=(SIDE, SIDE, 3), dtype=np.uint8)
        else:
            px = np.asarray(Image.open(path).convert("RGB").resize((SIDE, SIDE), Image.BILINEAR))
        (out / f"image{v}.rgb").write_bytes(np.ascontiguousarray(px, dtype=np.uint8).tobytes())

    ids = [int(x) for x in args.tokens.split(",")] if args.tokens else tokens_for(args.text)
    np.asarray(ids, dtype=np.int32).tofile(out / "tokens.i32")
    rng.normal(0.0, 0.3, size=REAL_STATE).astype(np.float32).tofile(out / "state.f32")
    rng.standard_normal((CHUNK, MAX_ACTION)).astype(np.float32).tofile(out / "noise.f32")
    print(f"{out}: {len(images)} view(s), {len(ids)} tokens: {ids}")


if __name__ == "__main__":
    main()
