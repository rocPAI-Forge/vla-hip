#!/usr/bin/env python3
"""ctypes binding of LingBot-VA's UMT5-XXL text encoder on the GPU (src/lingbot_t5.c).

    from lingbot_t5 import LingbotT5
    t5 = LingbotT5("/home/amd/HF-MODELS/lingbot-va/lingbot_va_text_encoder_bf16.gguf",
                   "/home/amd/HF-MODELS/lingbot-va/tokenizer")
    cond, neg = t5.encode_bits(["put both moka pots on the stove", ""])   # uint16 [512, 4096] each

The prompts are cleaned and tokenised the way VA_Server._get_t5_prompt_embeds does (diffusers'
prompt_clean, the T5 tokenizer with its end token, at most 512 tokens); the embeddings come
back zero past the tokens, as bf16 bits (what lingbot_reset takes). The library is
liblingbot_hip.so. The encoder's weights are streamed from the GGUF on every call, so
encode the episode's prompt and the empty prompt together and cache what comes back.
"""
from __future__ import annotations

import ctypes
import html
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NSEQ, LEN, DIM = 4, 512, 4096


def prompt_clean(text: str) -> str:
    """diffusers.pipelines.wan.pipeline_wan.prompt_clean."""
    try:
        import ftfy
        text = ftfy.fix_text(text)
    except ImportError:  # the identity on plain ASCII
        pass
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


class LingbotT5:
    def __init__(self, gguf: str, tokenizer: str, lib: str | None = None):
        path = lib or os.environ.get("LINGBOT_HIP_LIB") or str(ROOT / "liblingbot_hip.so")
        self.lib = ctypes.CDLL(path)
        L = self.lib
        L.lingbot_t5_open.restype = ctypes.c_void_p
        L.lingbot_t5_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p)]
        L.lingbot_t5_close.argtypes = [ctypes.c_void_p]
        L.lingbot_t5_encode.restype = ctypes.c_int
        L.lingbot_t5_encode.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
            ctypes.c_void_p,
        ]
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        err = ctypes.c_char_p()
        self.h = L.lingbot_t5_open(gguf.encode(), ctypes.byref(err))
        if not self.h:
            raise RuntimeError(f"lingbot_t5_open: {err.value.decode() if err.value else 'failed'}")

    def close(self):
        if self.h:
            self.lib.lingbot_t5_close(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def tokens(self, prompt: str) -> list[int]:
        return self.tok(prompt_clean(prompt), max_length=LEN, truncation=True,
                        add_special_tokens=True)["input_ids"]

    def encode_bits(self, prompts: list[str]) -> list[np.ndarray]:
        """bf16 bits uint16 [512, 4096] per prompt (zeros past its tokens)."""
        res = []
        for i in range(0, len(prompts), NSEQ):
            ids = [self.tokens(p) for p in prompts[i:i + NSEQ]]
            flat = np.ascontiguousarray(np.concatenate(ids), dtype=np.int32)
            lens = (ctypes.c_int * len(ids))(*[len(x) for x in ids])
            out = np.empty((len(ids), LEN, DIM), dtype=np.uint16)
            rc = self.lib.lingbot_t5_encode(self.h, flat.ctypes.data, lens, len(ids),
                                            out.ctypes.data)
            if rc != 0:
                raise RuntimeError("lingbot_t5_encode failed")
            res.extend(out[j] for j in range(len(ids)))
        return res
