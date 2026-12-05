#!/usr/bin/env python3
"""Action distances between engines on recorded LIBERO requests: the noise-floor
check for a change that moves the numerics.

Record real closed-loop observations once, with the server's ``--record``
(``SERVER_ARGS="--record outputs/rec_smolvla" ARCH=smolvla ... bench/libero.sh``),
then run each engine on them with the same noise and compare:

    PY=.venv/bin/python
    $PY bench/noise_floor.py run --gguf G --requests DIR --out cpu.npz \\
        --oracle ../vla.cpp/build-cpu/libvla.so
    VLA_HIP_LIB=/tmp/before/libvla_hip.so $PY bench/noise_floor.py run --gguf G \\
        --requests DIR --out old.npz
    $PY bench/noise_floor.py run --gguf G --requests DIR --out new.npz
    $PY bench/noise_floor.py cmp cpu.npz old.npz new.npz

Xiaomi-Robotics-0 has no vla.cpp model. Its requests are the npz files that
python/xr0_libero.py ``--record`` writes, and the reference is Embodied.cpp's CPU
engine (``make xr0-oracle``): ``run --xr0-oracle libxr0_oracle.so`` in place of
``--oracle``. ``cmp`` also prints how far two noise draws of the reference sit
from each other.

X-VLA likewise: python/xvla_libero.py ``--record`` npz files, ``run
--xvla-oracle libxvla_oracle.so`` (``make xvla-oracle``), and ``cmp --arm 0-8
--gripper 9 --gripper-center 0.5 --replay 30`` (position and rotation 6D; the
client closes the gripper above 0.5 and replays the whole chunk).

Xiaomi-Robotics-1 has neither: its requests are the npz files of
python/xr1_server.py ``--record`` (images, tokens, state, noise, instruction)
and the reference is the checkpoint's PyTorch model on the CPU (python/xr1_oracle.py):
``run --xr1-ref HF_DIR [--ref-dtype f32|bf16]``, in a python with torch and
transformers 4.57.1; ``cmp --replay 10 --gripper 6`` as for XR0.

``run`` predicts every request with ``--seeds`` noise draws (generator seeds
1000, 1001, ...: the same noise for every engine) and saves the action chunks.
``cmp`` prints, over the arm dims of every chunk, the mean / worst max|delta|
and the mean 1 - cos of old vs the reference, new vs the reference and new vs
old, and the gripper's flips against the reference over the replayed steps
(across ``--gripper-center``: 0 is the sign; VLA-JEPA's client snaps at 0.5).
A new summation order is noise when new sits about as far from the
reference as old does, and as far from old as from the reference; on SmolVLA,
k-order WMMA lanes doubled 1 - cos (1.9e-5 -> 3.8e-5) and were dropped
(docs/smolvla.md).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))


def run(a):
    files = sorted(Path(a.requests).glob("req_*.bin")) + sorted(Path(a.requests).glob("req_*.npz"))
    if not files:
        sys.exit(f"no req_*.bin or req_*.npz in {a.requests}")
    S = None
    if a.oracle or any(f.suffix == ".bin" for f in files):  # vla.cpp's protocol and engine (needs zmq)
        import vla_hip_server as S
    pb = S.load_pb(a.proto or S.DEFAULT_PROTO) if any(f.suffix == ".bin" for f in files) else None
    if a.xr1_ref:
        import xr1_oracle

        model = xr1_oracle.Xr1Reference(a.xr1_ref, a.ref_dtype)
    elif a.xvla_oracle:
        import xvla_oracle

        model = xvla_oracle.XvlaOracle(a.gguf, lib=a.xvla_oracle)
    elif a.xr0_oracle:
        import xr0_oracle

        model = xr0_oracle.Xr0Oracle(a.gguf, lib=a.xr0_oracle)
    elif a.oracle:
        model = S.OracleModel(a.oracle, a.gguf, a.max_views)
    else:
        import vla_hip

        model = vla_hip.Model(a.gguf, max_views=a.max_views)
    out = {}
    for f in files:
        if f.suffix == ".npz":
            z = np.load(f)
            views, tokens, state = list(z["images"]), z["tokens"].astype(np.int32), z["state"]
            if hasattr(model, "begin"):
                model.begin(z)
        else:
            req = pb.PredictRequest()
            req.ParseFromString(f.read_bytes())
            views = [S.decode_image(pb, im, None) for im in req.images]
            tokens = np.asarray(req.lang_tokens, np.int32)
            state = np.asarray(req.state, np.float32) if len(req.state) else None
        for s in range(a.seeds):
            noise = model.new_noise(np.random.default_rng(1000 + s))
            out[f"{f.stem}_s{s}"] = np.asarray(model.predict(views, tokens, noise=noise, state=state))
    np.savez(a.out, **out)
    print(f"{len(out)} chunks ({len(files)} requests x {a.seeds} noise draws) -> {a.out}")


def cmp(a):
    ref, old, new = (np.load(p) for p in (a.ref, a.old, a.new))
    keys = [k for k in ref.files if k in old.files and k in new.files]
    if not keys:
        sys.exit("no chunk in common")
    lo, hi = (int(x) for x in a.arm.split("-"))

    def dist(x, y):
        x, y = x[:, lo:hi + 1].ravel().astype(np.float64), y[:, lo:hi + 1].ravel().astype(np.float64)
        return np.abs(x - y).max(), 1 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y))

    print(f"{len(keys)} chunks, arm dims {lo}-{hi}: max|delta| mean / worst, mean 1 - cos")
    for label, x, y in (("old vs ref", old, ref), ("new vs ref", new, ref), ("new vs old", new, old)):
        d = np.array([dist(x[k], y[k]) for k in keys])
        print(f"  {label:10s}  {d[:, 0].mean():.2e} / {d[:, 0].max():.2e}   {d[:, 1].mean():.1e}")
    pairs = [(k, k[:-1] + "1") for k in keys if k.endswith("_s0") and k[:-1] + "1" in ref.files]
    if pairs:
        d = np.array([dist(ref[k0], ref[k1]) for k0, k1 in pairs])
        print(f"  ref noise draw s0 vs s1 ({len(pairs)} requests)  {d[:, 0].mean():.2e} / {d[:, 0].max():.2e}"
              f"   {d[:, 1].mean():.1e}")
    g, r, c0 = a.gripper, a.replay, a.gripper_center
    for label, x in (("old", old), ("new", new)):
        flips = sum(int(np.sum(np.sign(x[k][:r, g] - c0) != np.sign(ref[k][:r, g] - c0)))
                    for k in keys)
        print(f"  gripper (dim {g}) flips across {c0:g} vs ref in the first {r} steps, {label}: {flips}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="predict every recorded request")
    r.add_argument("--gguf")
    r.add_argument("--requests", required=True, metavar="DIR")
    r.add_argument("--out", required=True, metavar="NPZ")
    r.add_argument("--oracle", metavar="LIBVLA", help="vla.cpp's libvla.so (CPU) instead of vla-hip")
    r.add_argument("--xr0-oracle", metavar="LIB", help="libxr0_oracle.so (Embodied.cpp's CPU engine, XR0)")
    r.add_argument("--xvla-oracle", metavar="LIB", help="libxvla_oracle.so (Embodied.cpp's CPU engine, X-VLA)")
    r.add_argument("--xr1-ref", metavar="HF_DIR", help="XR1's PyTorch model on the CPU (its HF checkpoint directory)")
    r.add_argument("--ref-dtype", default="f32", choices=["f32", "bf16"], help="--xr1-ref precision")
    r.add_argument("--seeds", type=int, default=3, help="noise draws per request")
    r.add_argument("--max-views", type=int, default=2)
    r.add_argument("--proto", help="vla.cpp's vla.proto (default: ../vla.cpp/src/serving)")
    c = sub.add_parser("cmp", help="compare two engines against a reference")
    c.add_argument("ref")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--arm", default="0-5", help="arm dims, first-last")
    c.add_argument("--gripper", type=int, default=6)
    c.add_argument("--gripper-center", type=float, default=0.0,
                   help="the gripper's decision boundary (VLA-JEPA: 0.5)")
    c.add_argument("--replay", type=int, default=10,
                   help="steps executed per chunk (GR00T: 16, VLA-JEPA: 7)")
    a = ap.parse_args()
    run(a) if a.cmd == "run" else cmp(a)


if __name__ == "__main__":
    main()
