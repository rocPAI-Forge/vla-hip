#!/usr/bin/env python3
"""XR0 gate input sets from recorded LIBERO closed-loop requests.

python/xr0_libero.py --record DIR saves requests as DIR/req_NNNN.npz (images,
tokens, padded state, the closed loop's initial noise). This picks requests and
writes tests/data/xr0_gate/<name>/ in the layout run_gate_xr0.sh and
`vla-hip --inputs` read (image0.rgb, image1.rgb, tokens.i32, state.f32,
noise.f32), with ref.f32 from Embodied.cpp's CPU engine (`make xr0-oracle`;
the shim is bit-identical to its xr0-parity tool).

    .cache/libero/.venv/bin/python tests/gen_xr0_gate.py \\
        spatial_a=outputs/libero/xr0_rec_libero_spatial/req_0007.npz \\
        object_a=outputs/libero/xr0_rec_libero_object/req_0012.npz ...
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default="/home/amd/HF-MODELS/xr0/xr0.gguf")
    ap.add_argument("--lib", help="libxr0_oracle.so (default: next to the repo or XR0_ORACLE_LIB)")
    ap.add_argument("--out", type=Path, default=ROOT / "tests/data/xr0_gate")
    ap.add_argument("sets", nargs="+", metavar="NAME=REQUEST.npz")
    a = ap.parse_args()

    import xr0_oracle

    model = xr0_oracle.Xr0Oracle(a.gguf, lib=a.lib)
    for spec in a.sets:
        name, _, path = spec.partition("=")
        z = np.load(path)
        images, tokens, state, noise = list(z["images"]), z["tokens"].astype(np.int32), z["state"], z["noise"]
        ref = np.asarray(model.predict(images, tokens, noise, state), np.float32)
        d = a.out / name
        d.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(images):
            np.ascontiguousarray(im, np.uint8).tofile(d / f"image{i}.rgb")
        tokens.tofile(d / "tokens.i32")
        np.asarray(state, np.float32).tofile(d / "state.f32")
        np.asarray(noise, np.float32).reshape(-1).tofile(d / "noise.f32")
        ref.reshape(-1).tofile(d / "ref.f32")
        print(f"{d}: {tokens.size} tokens, {len(images)} views, |ref| max {np.abs(ref[:, :7]).max():.3f}")
    model.close()


if __name__ == "__main__":
    main()
