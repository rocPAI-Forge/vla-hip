#!/usr/bin/env python3
"""Compare two action files (f32 [chunk, max_action_dim]).

    compare.py ref.f32 got.f32 [--real 7] [--cos 0.9999] [--max-delta 3e-2]
               [--gripper-dim 6 [--gripper-tau 0.8] [--gripper-center 0]
                [--max-ambiguous 5]]

Exits non-zero when the gate fails. Only the first --real columns carry values.

--gripper-dim names a binary gripper column (open ~+0.9 / closed ~-0.99). A
step whose gripper value sits between the two modes on either side
(|value - center| < --gripper-tau) can land on either mode from rounding
alone, so such steps are left out of every check; at most --max-ambiguous of
them may occur. On the other steps the gripper must be on the reference's side
of --gripper-center (0: the sign; VLA-JEPA's client snaps at 0.5), the
remaining columns must stay within --max-delta, and the cosine over all real
columns must reach --cos.
"""

import argparse
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("got")
    ap.add_argument("--real", type=int, default=7)
    ap.add_argument("--cols", type=int, default=32)
    ap.add_argument("--cos", type=float, default=0.9999)
    ap.add_argument("--max-delta", type=float, default=3e-2)
    ap.add_argument("--gripper-dim", type=int, default=-1)
    ap.add_argument("--gripper-tau", type=float, default=0.8)
    ap.add_argument("--gripper-center", type=float, default=0.0)
    ap.add_argument("--max-ambiguous", type=int, default=5)
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    ref = np.fromfile(args.ref, dtype=np.float32).reshape(-1, args.cols)[:, : args.real]
    got = np.fromfile(args.got, dtype=np.float32).reshape(-1, args.cols)[:, : args.real]
    if ref.shape != got.shape:
        print(f"shape mismatch {ref.shape} vs {got.shape}")
        return 1
    ref, got = ref.astype(np.float64), got.astype(np.float64)
    finite = bool(np.isfinite(got).all())

    g = args.gripper_dim
    extra = ""
    if g >= 0:
        rg, og = ref[:, g] - args.gripper_center, got[:, g] - args.gripper_center
        amb = (np.abs(rg) < args.gripper_tau) | (np.abs(og) < args.gripper_tau)
        rows = ~amb
        flips = int((np.sign(rg[rows]) != np.sign(og[rows])).sum())
        value_cols = [j for j in range(args.real) if j != g]
        extra = f"ambiguous_steps={int(amb.sum())} gripper_flips={flips} "
    else:
        amb = np.zeros(len(ref), dtype=bool)
        rows = ~amb
        flips = 0
        value_cols = list(range(args.real))

    r, o = ref[rows], got[rows]
    a, b = r.ravel(), o.ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)) if a.size else 0.0
    delta = np.abs(r[:, value_cols] - o[:, value_cols])
    md = float(delta.max()) if delta.size else 0.0
    mean = float(delta.mean()) if delta.size else 0.0
    rel = md / (float(np.abs(r[:, value_cols]).max()) + 1e-30) if delta.size else 0.0
    per_dim = np.abs(r - o).max(axis=0) if r.size else np.zeros(args.real)
    ok = (finite and rows.any() and cos >= args.cos and md <= args.max_delta and flips == 0
          and int(amb.sum()) <= args.max_ambiguous)
    tag = f"[{args.label}] " if args.label else ""
    print(f"{tag}cos={cos:.7f} max|d|={md:.3e} mean|d|={mean:.3e} rel_max={rel:.3e} {extra}"
          f"per_dim_max={np.array2string(per_dim, precision=4, separator=',')} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
