#!/usr/bin/env python3
"""Checks python/vla_hip.py against the CLI outputs of tests/run_gate_pi05.sh.

    test_python.py --gguf pi05.gguf --outputs DIR
    test_python.py --gguf MODEL.gguf --f32-views CASE_DIR

DIR holds the gate's BF16 outputs (<case>.0.f32). Every check is bitwise:
  - Model.predict on the fixture == the CLI;
  - float32 views of u8 / 255 (vla.cpp's F32_RGB_01) == the uint8 views;
  - predict_reuse_prefix with the fixture noise == the same actions, and with
    seed1's noise == the CLI on pi05_gate/seed1 (same images and prompt);
  - after a predict on another input set, reuse follows that prefix;
  - Pi05Tokenizer reproduces vla.cpp's tests/test_prompt.cpp ids (skipped
    without sentencepiece or the PaliGemma tokenizer model).
--f32-views runs only the float32-views check, on any model and input set.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))
import vla_hip  # noqa: E402

DATA = Path("tests/data")


def load(d, side):
    n = len(list(d.glob("image*.rgb")))
    imgs = [np.fromfile(d / f"image{v}.rgb", np.uint8).reshape(side, side, 3) for v in range(n)]
    return imgs, np.fromfile(d / "tokens.i32", np.int32), np.fromfile(d / "noise.f32", np.float32)


def check_f32_views(m, d, check):
    imgs, tok, noise = load(d, m.image_side)
    st = d / "state.f32"
    state = np.fromfile(st, np.float32) if st.exists() else None
    a = m.predict(imgs, tok, noise, state=state)
    b = m.predict([im.astype(np.float32) / np.float32(255) for im in imgs], tok, noise, state=state)
    check(f"float32 views == uint8 views ({d})", np.array_equal(a, b))


def cli(outputs, name, model):
    a = np.fromfile(Path(outputs) / f"{name}.0.f32", np.float32)
    return a.reshape(model.chunk, model.max_action_dim)[:, :model.action_dim]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--outputs")
    ap.add_argument("--f32-views", type=Path)
    args = ap.parse_args()
    if not args.outputs and not args.f32_views:
        ap.error("pass --outputs or --f32-views")

    fails = 0

    def check(label, ok):
        nonlocal fails
        print(f"[python] {label} -> {'PASS' if ok else 'FAIL'}")
        fails += not ok

    if args.f32_views:
        with vla_hip.Model(args.gguf, max_views=2) as m:
            check_f32_views(m, args.f32_views, check)
        return 1 if fails else 0

    with vla_hip.Model(args.gguf, max_views=2) as m:
        fix, seed1, front = DATA / "pi05_2v", DATA / "pi05_gate/seed1", DATA / "pi05_gate/front"
        imgs, tok, noise = load(fix, m.image_side)
        s_imgs, s_tok, s_noise = load(seed1, m.image_side)
        same_obs = all(np.array_equal(a, b) for a, b in zip(imgs, s_imgs)) and np.array_equal(tok, s_tok)

        a = m.predict(imgs, tok, noise)
        check("predict == CLI (pi05_2v)", np.array_equal(a, cli(args.outputs, "pi05_2v", m)))
        check_f32_views(m, fix, check)
        m.predict(imgs, tok, noise)  # the reuse checks below need this prefix
        check("reuse, same noise == predict", np.array_equal(m.predict_reuse_prefix(noise), a))
        check("reuse, seed1 noise == CLI (pi05_gate/seed1)",
              same_obs and np.array_equal(m.predict_reuse_prefix(s_noise), cli(args.outputs, "seed1", m)))

        f_imgs, f_tok, f_noise = load(front, m.image_side)
        m.predict(f_imgs, f_tok, noise)
        check("reuse after another predict == CLI (pi05_gate/front)",
              np.array_equal(m.predict_reuse_prefix(f_noise), cli(args.outputs, "front", m)))

    try:
        import sentencepiece  # noqa: F401
        have_spm = vla_hip.DEFAULT_SPM.exists()
    except ImportError:
        have_spm = False
    if have_spm:
        # vla.cpp tests/test_prompt.cpp
        q01 = [-0.5, -0.3, 0.0, 1.0, -1.0, 0.2, -0.04, 0.0]
        q99 = [0.5, 0.3, 1.2, 3.0, 1.0, 0.2, 0.04, 0.01]
        state = [0.1, -0.9, 0.6, 3.5, -1.0, 0.2, 0.0390625, 0.00499]
        t = vla_hip.Pi05Tokenizer(vla_hip.DEFAULT_SPM, q01, q99)
        ids = t.encode("  Pick up the black_bowl and place it on the plate  ", state)
        check("Pi05Tokenizer == vla.cpp test_prompt ids", np.array_equal(ids, tok))
    else:
        print("[python] Pi05Tokenizer check skipped (no sentencepiece or "
              f"{vla_hip.DEFAULT_SPM})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
