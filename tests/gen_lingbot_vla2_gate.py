#!/usr/bin/env python3
"""LingBot-VLA-V2 gate input sets from tools/lingbot_vla2_reference.py output.

`lingbot_vla2_reference.py gen-many OUT ...` runs the upstream PyTorch policy
(bf16, CPU) and writes OUT/setNN/ with the padded prompt, the raw RoboTwin
state, the noise and the reference actions. This copies each set into
tests/data/lingbot_vla2_gate/<name>/ in the layout run_gate_lingbot_vla2.sh
and `vla-hip --inputs` read: image0..2.rgb, tokens.i32 (the prompt without
its padding), state.f32 (the 14 raw joints), noise.f32 (50 x 55), ref.f32
(the 50 x 14 decoded chunk), ref_norm.f32 (the 50 x 55 normalised chunk) and,
after `lingbot_vla2_reference.py rerun-f32`, ref32.f32 (the chunk with the
action expert in fp32: the policy's own bf16 noise floor) and, after
`noise-draw`, refn1.f32 (the chunk from another initial noise).

    python3 tests/gen_lingbot_vla2_gate.py outputs/lingbot-vla2/gate
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="gen-many output directory (setNN/ subdirectories)")
    ap.add_argument("--out", type=Path, default=ROOT / "tests/data/lingbot_vla2_gate")
    a = ap.parse_args()

    sets = sorted(p for p in a.src.iterdir() if p.is_dir() and (p / "ref_actions.f32").exists())
    if not sets:
        raise SystemExit(f"no reference sets under {a.src}")
    for s in sets:
        d = a.out / s.name
        d.mkdir(parents=True, exist_ok=True)
        for v in range(3):
            shutil.copyfile(s / f"image{v}.rgb", d / f"image{v}.rgb")
        tokens = np.fromfile(s / "tokens.i32", np.int32)
        mask = np.fromfile(s / "lang_mask.u8", np.uint8).astype(bool)
        tokens[mask].astype(np.int32).tofile(d / "tokens.i32")
        np.fromfile(s / "state_raw.f32", np.float32).tofile(d / "state.f32")
        shutil.copyfile(s / "noise.f32", d / "noise.f32")
        shutil.copyfile(s / "ref_actions.f32", d / "ref.f32")
        shutil.copyfile(s / "ref_norm.f32", d / "ref_norm.f32")
        shutil.copyfile(s / "instruction.txt", d / "instruction.txt")
        if (s / "ref32_actions.f32").exists():
            shutil.copyfile(s / "ref32_actions.f32", d / "ref32.f32")
        if (s / "refn1_actions.f32").exists():
            shutil.copyfile(s / "refn1_actions.f32", d / "refn1.f32")
        print(f"{d}: {int(mask.sum())} prompt tokens")


if __name__ == "__main__":
    main()
