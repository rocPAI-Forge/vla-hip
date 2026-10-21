#!/usr/bin/env python3
"""Compare two SmolVLA action files (f32 [chunk, max_action_dim]).

    compare.py ref.f32 got.f32 [--real 7] [--cos 0.9999] [--max-delta 3e-2]

Exits non-zero when the gate fails. Only the first --real columns carry values.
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
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    ref = np.fromfile(args.ref, dtype=np.float32).reshape(-1, args.cols)[:, : args.real]
    got = np.fromfile(args.got, dtype=np.float32).reshape(-1, args.cols)[:, : args.real]
    if ref.shape != got.shape:
        print(f"shape mismatch {ref.shape} vs {got.shape}")
        return 1
    a, b = ref.ravel().astype(np.float64), got.ravel().astype(np.float64)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    delta = np.abs(a - b)
    md = float(delta.max())
    mean = float(delta.mean())
    rel = md / (float(np.abs(a).max()) + 1e-30)
    per_dim = np.abs(ref - got).max(axis=0)
    ok = cos >= args.cos and md <= args.max_delta and np.isfinite(b).all()
    tag = f"[{args.label}] " if args.label else ""
    print(f"{tag}cos={cos:.7f} max|d|={md:.3e} mean|d|={mean:.3e} rel_max={rel:.3e} "
          f"per_dim_max={np.array2string(per_dim, precision=4, separator=',')} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
