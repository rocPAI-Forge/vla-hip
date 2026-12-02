#!/usr/bin/env python3
"""Gate of the GPU UMT5-XXL against transformers' (python/lingbot_reference.py t5): the
embeddings of the LIBERO-10 prompts and of "" in outputs/lingbot/t5, same tokens.

Scores each prompt's real rows (the rest is zeros on both sides): cosine of the flattened
embeddings, the smallest per-token cosine, max |delta| over max |reference| (UMT5 has a few
huge channels, so the scale is the reference's), and that the padding is exactly zero.
Pass: cosine >= 0.985 on every prompt and the padding exactly zero. bf16 UMT5 is noisy on
tokens whose hidden state is one huge channel (their output rows are small and every other
channel's rounding shows): a few tokens fall to a per-token cosine of 0.8 while the prompt's
is 0.99+. For scale, Embodied.cpp's CPU UMT5 is at 0.99938 against that reference (docs/lingbot-va.md).
What matters is the actions, which tests/run_gate_lingbot_t5.sh scores.

With --sessions SRC DST it instead copies the recorded gate sessions SRC/t* to DST with their
text files replaced by this encoder's embeddings of the same prompts (found by matching the
recorded embeddings to outputs/lingbot/t5's), which tests/run_gate_lingbot_t5.sh runs through
lingbot-hip and scores against the reference's actions: the embeddings only matter by what
they do to the actions.

Run with a python that has transformers (the LIBERO venv):
  python tests/gate_lingbot_t5.py [--prompts N]
  python tests/gate_lingbot_t5.py --sessions outputs/lingbot/gate /tmp/gate_t5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from lingbot_t5 import LingbotT5, prompt_clean  # noqa: E402

MODELS = Path("/home/amd/HF-MODELS/lingbot-va")


def t5_file(d: Path, p: str) -> Path:
    import re
    return d / ((re.sub(r"[^A-Za-z0-9]+", "_", p).strip("_") or "_negative_") + ".npy")


def bits_to_f32(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def bits_of(a: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def make_sessions(enc: LingbotT5, t5: Path, src: Path, dst: Path) -> int:
    import shutil
    known = {bits_of(np.load(f)).tobytes(): f.stem for f in t5.glob("*.npy")}
    dst.mkdir(parents=True, exist_ok=True)
    for t in sorted(src.glob("t*")):
        if not (t / "manifest.txt").exists():
            continue
        name = known.get((t / "text_cond.u16").read_bytes())
        if name is None:
            print(f"{t.name}: its text matches none of {t5}")
            return 1
        cond, neg = enc.encode_bits([name.replace("_", " "), ""])
        d = dst / t.name
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(t, d)
        cond.tofile(d / "text_cond.u16")
        neg.tofile(d / "text_uncond.u16")
        print(f"{t.name}: {name.replace('_', ' ')}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t5", default=str(ROOT / "outputs/lingbot/t5"))
    ap.add_argument("--gguf", default=str(MODELS / "lingbot_va_text_encoder_bf16.gguf"))
    ap.add_argument("--prompts", type=int, default=10)
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--sessions", nargs=2, metavar=("SRC", "DST"))
    a = ap.parse_args()
    enc = LingbotT5(a.gguf, str(MODELS / "tokenizer"))
    if a.sessions:
        return make_sessions(enc, Path(a.t5), Path(a.sessions[0]), Path(a.sessions[1]))
    # the prompts are the file names of the reference's embeddings (LIBERO-10 language is lower-case
    # words, one underscore per space)
    names = sorted(f.stem for f in Path(a.t5).glob("*.npy") if f.stem != "_negative_")
    prompts = [""] + [n.replace("_", " ") for n in names][: a.prompts]
    ok = True
    t0 = time.time()
    got = enc.encode_bits(prompts)
    dt = time.time() - t0
    print(f"encoded {len(prompts)} prompts in {dt:.2f} s")
    for p, g in zip(prompts, got):
        f = t5_file(Path(a.t5), p)
        if not f.exists():
            print(f"{f.name}: no reference")
            ok = False
            continue
        ref = np.load(f).astype(np.float32)
        n = len(enc.tokens(p))
        x = bits_to_f32(g)
        pad = float(np.abs(x[n:]).max()) if n < 512 else 0.0
        r, y = ref[:n], x[:n]
        cos = float((r * y).sum() / (np.linalg.norm(r) * np.linalg.norm(y) + 1e-30))
        tc = (r * y).sum(1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(y, axis=1) + 1e-30)
        md = float(np.abs(r - y).max() / np.abs(r).max())
        good = cos >= 0.985 and pad == 0.0
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {n:3d} tokens cos {cos:.5f} min-token {tc.min():.5f} "
              f"max|d|/max|ref| {md:.4f} pad {pad:g}  {prompt_clean(p) or '(empty)'}")
        if not good or a.verbose:
            w = int(tc.argmin())
            print(f"     worst token {w}: cos {tc[w]:.4f} |ref| {np.linalg.norm(r[w]):.1f} "
                  f"|got| {np.linalg.norm(y[w]):.1f}; |ref| per token "
                  + " ".join(f"{v:.0f}" for v in np.linalg.norm(r, axis=1)))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
