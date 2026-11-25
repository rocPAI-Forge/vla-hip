#!/usr/bin/env python3
"""Scores lingbot-hip's answers on an exported session against the reference.

  tests/compare_lingbot.py DIR [--ratio 0.333]

Per predict request, on the arm channels (0-5) of the [7, 4, 4] chunk: the L2
distance from the reference must be at most RATIO times the distance a
different noise draw lands at (out_act_alt.f32, lingbot-hip --variant alt), or
at most what a one-ulp change of one noise element moves the engine's own
actions by (out_act_ulp.f32, --variant ulp: such a request sits where any
rounding-level change lands that far); the gripper (channel 6) must keep the
reference's sign.
Cosine and max|delta| of the actions and the denoised latents are reported.
The engine's distance to the reference comes from GEMM accumulation order
(hipBLAS against the CPU's oneDNN) amplified over 72 forward passes, the
noise draw's from the sampling itself. Exit 1 when a request misses.
"""
import argparse
import sys
from pathlib import Path

import numpy as np


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def l2(a, b):
    return float(np.linalg.norm((a - b).astype(np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ratio", type=float, default=1 / 3)
    args = ap.parse_args()
    ok, n, worst = True, 0, 0.0
    for line in (args.dir / "manifest.txt").read_text().splitlines():
        kind, name, *_ = line.split()
        if kind != "predict":
            continue
        d = args.dir / name
        ea = np.fromfile(d / "exp_act.f32", "<f4").reshape(7, 4, 4)
        oa = np.fromfile(d / "out_act.f32", "<f4").reshape(7, 4, 4)
        el = np.fromfile(d / "exp_lat.f32", "<f4")
        ol = np.fromfile(d / "out_lat.f32", "<f4")
        alt = d / "out_act_alt.f32"
        if not alt.exists():
            sys.exit(f"{alt} missing: run lingbot-hip --variant alt on {args.dir}")
        ulp = d / "out_act_ulp.f32"
        if not ulp.exists():
            sys.exit(f"{ulp} missing: run lingbot-hip --variant ulp on {args.dir}")
        na = np.fromfile(alt, "<f4").reshape(7, 4, 4)
        ua = np.fromfile(ulp, "<f4").reshape(7, 4, 4)
        dref, dulp = l2(oa[:6], ea[:6]), l2(ua[:6], oa[:6])
        r = dref / max(l2(na[:6], ea[:6]), 1e-12)
        grip = bool(np.all(np.sign(oa[6]) == np.sign(ea[6])))
        good = (r <= args.ratio or dref <= dulp) and grip
        ok &= good
        worst = max(worst, r if dref > dulp else 0.0)
        n += 1
        print(f"{name}: arm L2 {dref:.3e} = {r:.4f} x noise draw ({l2(na[:6], ea[:6]):.3e}),"
              f" one-ulp move {dulp:.3e}"
              f" | cos {cos(oa[:6], ea[:6]):.6f} max|d| {np.abs(oa[:6] - ea[:6]).max():.2e}"
              f" gripper {'ok' if grip else 'FLIP'} | latent cos {cos(ol, el):.6f}"
              f"  {'PASS' if good else 'FAIL'}")
    print(f"{args.dir}: {n} predicts, worst {worst:.4f} x noise draw beyond the one-ulp move"
          f" (bar {args.ratio:.3f}),"
          f" {'PASS' if ok and n else 'FAIL'}")
    sys.exit(0 if ok and n else 1)


if __name__ == "__main__":
    main()
