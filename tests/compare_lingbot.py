#!/usr/bin/env python3
"""Scores lingbot-hip's answers on an exported session against the reference.

  tests/compare_lingbot.py DIR [--act-cos 0.9999] [--act-max 3e-2]

Per predict request: the action chunk [7, 4, 4] (cosine, max|delta|; the
gripper channel by sign) and the denoised latents [48, 4, 8, 16] (cosine,
max|delta|, reported only). Exit 1 when an action misses the bar.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--act-cos", type=float, default=0.9999)
    ap.add_argument("--act-max", type=float, default=3e-2)
    args = ap.parse_args()
    ok = True
    n = 0
    for line in (args.dir / "manifest.txt").read_text().splitlines():
        kind, name, *_ = line.split()
        if kind != "predict":
            continue
        d = args.dir / name
        ea = np.fromfile(d / "exp_act.f32", "<f4").reshape(7, 4, 4)
        oa = np.fromfile(d / "out_act.f32", "<f4").reshape(7, 4, 4)
        el = np.fromfile(d / "exp_lat.f32", "<f4")
        ol = np.fromfile(d / "out_lat.f32", "<f4")
        arm_c, arm_m = cos(oa[:6], ea[:6]), float(np.abs(oa[:6] - ea[:6]).max())
        grip = bool(np.all(np.sign(oa[6]) == np.sign(ea[6])))
        good = arm_c >= args.act_cos and arm_m <= args.act_max and grip
        ok &= good
        n += 1
        print(f"{name}: action cos {arm_c:.6f} max|d| {arm_m:.2e} gripper {'ok' if grip else 'FLIP'}"
              f" | latent cos {cos(ol, el):.6f} max|d| {np.abs(ol - el).max():.2e}"
              f"  {'PASS' if good else 'FAIL'}")
    print(f"{args.dir}: {n} predicts, {'PASS' if ok and n else 'FAIL'}")
    sys.exit(0 if ok and n else 1)


if __name__ == "__main__":
    main()
