#!/usr/bin/env python3
"""Recorded LingBot-VA reference session (python/lingbot_reference.py's npz files)
-> raw files for the GPU engine (src/lingbot.c, lingbot-hip --session).

  python/lingbot_export.py REF_DIR T5_DIR OUT_DIR [UPSTREAM_DIR]

OUT_DIR/norm_stat.f32: q01[30] then q99[30] (f32) from va_libero_cfg.norm_stat
of the upstream checkout (UPSTREAM_DIR, default /home/amd/Repo/lingbot-va).
OUT_DIR/manifest.txt, one line per request in order:
  text <cond.u16> <uncond.u16>          UMT5 embeddings [512, 4096], bf16 bit patterns
  predict <dir> <frame_st_id>           dir/noise_lat.f32 [48,4,8,16], dir/noise_act.f32 [30,4,4],
                                        dir/init.f32 [48,1,8,16] when frame_st_id == 0,
                                        expected: dir/exp_act.f32 [7,4,4], dir/exp_lat.f32 [48,4,8,16]
                                        dir/noise_{lat,act}_alt.f32: another (seeded) draw, the
                                        gate's noise floor (lingbot-hip --variant alt);
                                        dir/noise_{lat,act}_ulp.f32: the recorded draw with one
                                        element one bf16 ulp up (--variant ulp), its sensitivity
  cache <dir> <latent frames F>         dir/latent.f32 [48,F,8,16], dir/state.f32 [7,4,4]
Everything is little-endian; the engine writes its own answers next to the
expected ones as dir/out_act.f32 and dir/out_lat.f32 (lingbot-hip).
"""
import ast
import os
import re
import sys
from pathlib import Path

import numpy as np

UPSTREAM = Path(os.environ.get("LINGBOT_VA_DIR", "/home/amd/Repo/lingbot-va"))


def _ev(n):
    """Literal lists joined with + and * (the config writes [..7 values..] + [0.] * 23)."""
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
        return _ev(n.left) + _ev(n.right)
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mult):
        return _ev(n.left) * _ev(n.right)
    return ast.literal_eval(n)


def norm_stat(upstream: Path) -> np.ndarray:
    """q01[30] then q99[30] as f32; the LIBERO config's literal, read without importing it."""
    tree = ast.parse((upstream / "wan_va/configs/va_libero_cfg.py").read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Attribute)
                and node.targets[0].attr == "norm_stat"):
            d = {ast.literal_eval(k): _ev(v) for k, v in zip(node.value.keys, node.value.values)}
            q01 = np.asarray(d["q01"], dtype=np.float32)
            q99 = np.asarray(d["q99"], dtype=np.float32)
            assert q01.shape == q99.shape == (30,), (q01.shape, q99.shape)
            return np.concatenate([q01, q99]).astype("<f4")
    raise SystemExit("no norm_stat in va_libero_cfg.py")


def t5_file(d: Path, p: str) -> Path:
    return d / ((re.sub(r"[^A-Za-z0-9]+", "_", p).strip("_") or "_negative_") + ".npy")


def bf16_bits(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    assert np.all((u & 0xFFFF) == 0), "not bf16-exact"
    return (u >> 16).astype("<u2")


def bf16_round(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32)


def alt_noise(seed: int, shape) -> bytes:
    return bf16_round(np.random.default_rng(seed).standard_normal(shape)).astype("<f4").tobytes()


def main():
    ref, t5, out = (Path(a) for a in sys.argv[1:4])
    upstream = Path(sys.argv[4]) if len(sys.argv) > 4 else UPSTREAM
    out.mkdir(parents=True, exist_ok=True)
    (out / "norm_stat.f32").write_bytes(norm_stat(upstream).tobytes())
    files = sorted(ref.glob("req_*.npz"))
    lines = []
    prompt = None
    text_written = False
    for f in files:
        z = np.load(f)
        if prompt is None:
            prompt = str(z["prompt"])
            cond = bf16_bits(np.load(t5_file(t5, prompt)))
            uncond = bf16_bits(np.load(t5_file(t5, "")))
            cond.tofile(out / "text_cond.u16")
            uncond.tofile(out / "text_uncond.u16")
            lines.append("text text_cond.u16 text_uncond.u16")
        assert str(z["prompt"]) == prompt, "one session, one prompt"
        d = out / f.stem
        d.mkdir(exist_ok=True)
        if str(z["kind"]) == "predict":
            st = int(z["frame_st_id"])
            (d / "noise_lat.f32").write_bytes(np.ascontiguousarray(z["latent_noise"][0], "<f4").tobytes())
            (d / "noise_act.f32").write_bytes(np.ascontiguousarray(z["action_noise"][0, :, :, :, 0], "<f4").tobytes())
            if st == 0:
                (d / "init.f32").write_bytes(np.ascontiguousarray(z["latent"], "<f4").tobytes())
            (d / "exp_act.f32").write_bytes(np.ascontiguousarray(z["out"], "<f4").tobytes())
            (d / "exp_lat.f32").write_bytes(np.ascontiguousarray(z["video"][0], "<f4").tobytes())
            rid = int(f.stem.split("_")[1])
            (d / "noise_lat_alt.f32").write_bytes(alt_noise(1000 + 2 * rid, (48, 4, 8, 16)))
            (d / "noise_act_alt.f32").write_bytes(alt_noise(1001 + 2 * rid, (30, 4, 4)))
            ulp = np.ascontiguousarray(z["latent_noise"][0], "<f4").copy()
            ulp.view(np.uint32).reshape(-1)[1000] += 0x10000
            (d / "noise_lat_ulp.f32").write_bytes(ulp.tobytes())
            (d / "noise_act_ulp.f32").write_bytes((d / "noise_act.f32").read_bytes())
            lines.append(f"predict {d.name} {st}")
        else:
            F = z["latent"].shape[1]
            (d / "latent.f32").write_bytes(np.ascontiguousarray(z["latent"], "<f4").tobytes())
            (d / "state.f32").write_bytes(np.ascontiguousarray(z["state"], "<f4").tobytes())
            lines.append(f"cache {d.name} {F}")
    (out / "manifest.txt").write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(lines) - 1} requests, prompt {prompt!r}")


if __name__ == "__main__":
    main()
