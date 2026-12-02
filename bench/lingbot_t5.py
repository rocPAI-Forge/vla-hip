#!/usr/bin/env python3
"""Latency of LingBot-VA's GPU UMT5-XXL (src/lingbot_t5.c): one call encoding a LIBERO-10 prompt
and the empty CFG prompt together, warm (the GGUF in the page cache), median / min of N calls.
Run on a quiet GPU with a python that has transformers (the LIBERO venv):

  python bench/lingbot_t5.py [-n 7]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
from lingbot_t5 import LingbotT5  # noqa: E402

M = Path("/home/amd/HF-MODELS/lingbot-va")
ap = argparse.ArgumentParser()
ap.add_argument("-n", type=int, default=7)
ap.add_argument("--prompt", default="put both the alphabet soup and the cream cheese box in the basket")
a = ap.parse_args()
enc = LingbotT5(str(M / "lingbot_va_text_encoder_bf16.gguf"), str(M / "tokenizer"))
t0 = time.perf_counter()
enc.encode_bits([a.prompt, ""])
print(f"first call (cold or warm file) {time.perf_counter() - t0:.2f} s")
ts = []
for _ in range(a.n):
    t0 = time.perf_counter()
    enc.encode_bits([a.prompt, ""])
    ts.append(time.perf_counter() - t0)
print(f"lingbot_t5_ms median={statistics.median(ts) * 1e3:.0f} min={min(ts) * 1e3:.0f} "
      f"max={max(ts) * 1e3:.0f} n={a.n}")
