#!/usr/bin/env python3
"""Roofline model for VLA graphs on the local GPU.

Reads model dimensions from GGUF metadata, builds the per-op FLOP / byte list
(GEMMs and attention; elementwise ops are counted only as launch cost), and
prints the compute / bandwidth floor of every op against measured hardware
ceilings (hw_probe --json). Optionally times each unique GEMM shape with
tests/test_kernels --bench-shape and reports achieved TFLOP/s and % of roof.

  python3 bench/roofline/roofline.py MODEL.gguf [--views 2] [--lang N]
      [--hw bench/roofline/gfx1151.json] [--measure tests/test_kernels]
      [--e2e-ms 219] [--kernels 4000] [--svg out.svg]

Adding a model: write build_<arch>(meta, args) returning a list of Op and
register it in BUILDERS.
"""
import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.realpath(__file__))


# --------------------------------------------------------------------------- GGUF

def gguf_meta(path):
    """Key/value metadata of a GGUF file (arrays longer than 16 are elided)."""
    fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
    with open(path, 'rb') as f:
        if f.read(4) != b'GGUF':
            sys.exit(f'{path}: not a GGUF file')
        f.read(4)
        _, nkv = struct.unpack('<QQ', f.read(16))

        def rstr():
            n, = struct.unpack('<Q', f.read(8))
            return f.read(n).decode('utf8', 'replace')

        def rval(t):
            if t in fmt:
                return struct.unpack('<' + fmt[t], f.read(struct.calcsize(fmt[t])))[0]
            if t == 8:
                return rstr()
            if t == 9:
                at, = struct.unpack('<I', f.read(4))
                n, = struct.unpack('<Q', f.read(8))
                v = [rval(at) for _ in range(n)]
                return v if n <= 16 else None
            sys.exit(f'gguf: unknown type {t}')

        out = {}
        for _ in range(nkv):
            k = rstr()
            t, = struct.unpack('<I', f.read(4))
            out[k] = rval(t)
        return out


# --------------------------------------------------------------------------- ops

@dataclass
class Op:
    phase: str
    name: str
    count: int          # executions per inference
    flops: float        # per execution
    bytes: float        # minimum DRAM/MALL traffic per execution
    shape: tuple = ()   # (T, N, K) for GEMMs
    weight_bytes: float = 0.0
    fp32: bool = False  # f32 FMA instead of WMMA

    @property
    def ai(self):
        return self.flops / self.bytes if self.bytes else float('inf')


def gemm(phase, name, count, T, N, K, wbytes=2, xbytes=2, ybytes=4, fp32=False):
    """Y[T][N] = X[T][K] . W[N][K]^T. Bytes = W + X + Y once (ideal reuse)."""
    w = N * K * wbytes
    return Op(phase, name, count, 2.0 * T * N * K, w + T * K * xbytes + T * N * ybytes,
              (T, N, K), w, fp32)


def attn(phase, name, count, Tq, S, D, Hq, Hkv, qbytes=4, kvbytes=4, obytes=2, fp32=False):
    """softmax(Q K^T) V over S keys; Q/K/V/O read or written once."""
    return Op(phase, name, count, 4.0 * Tq * S * D * Hq,
              Tq * Hq * D * (qbytes + obytes) + 2 * S * Hkv * D * kvbytes, fp32=fp32)


def build_pi05(m, a):
    g = lambda k, d=None: m.get('pi05.' + k, d)
    H, I, L = g('hidden'), g('intermediate'), g('n_layers')
    hq, hkv, hd = g('n_q_heads'), g('n_kv_heads'), g('head_dim')
    eh, ei = g('expert_h'), g('expert_inter')
    ch, steps = g('chunk_size'), a.steps or g('num_steps')
    vh, vl, vheads = g('vit_hidden'), g('vit_layers'), g('vit_heads')
    vi = g('vit_inter', 4304)
    side, patch = g('image_size'), g('patch_size')
    P = (side // patch) ** 2
    V, lang = a.views, a.lang or 50
    T = V * P + lang
    S = T + ch
    vt = V * P
    qkv = (hq + 2 * hkv) * hd
    ops = [
        gemm('vision', 'patch_embed', 1, vt, vh, 3 * patch * patch),
        gemm('vision', 'vit_qkv', vl, vt, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V),
        gemm('vision', 'vit_o', vl, vt, vh, vh),
        gemm('vision', 'vit_fc1', vl, vt, vi, vh),
        gemm('vision', 'vit_fc2', vl, vt, vh, vi),
        gemm('vision', 'mm_proj', 1, vt, H, vh),
        gemm('prefix', 'lm_qkv', L, T, qkv, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        # fused GeGLU epilogue: T x I bf16 out = 1 byte per gate/up column
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H, ybytes=1),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('denoise', 'ex_qkv', L * steps, ch, qkv, eh),
        attn('denoise', 'ex_attn', L * steps, ch, S, hd, hq, hkv),
        gemm('denoise', 'ex_o', L * steps, ch, eh, hq * hd),
        gemm('denoise', 'ex_gate_up', L * steps, ch, 2 * ei, eh),
        gemm('denoise', 'ex_down', L * steps, ch, eh, ei),
    ]
    return ops, f'pi05 views={V} lang={lang} T={T} chunk={ch} steps={steps}'


def build_smolvla(m, a):
    g = lambda k, d=None: m.get('smolvla.' + k, d)
    H, I, L = g('hidden'), g('intermediate'), g('n_layers')
    hq, hkv, hd = g('n_q_heads'), g('n_kv_heads'), g('head_dim')
    eh, ei = g('expert_h'), g('expert_inter')
    ch, steps = g('chunk_size'), a.steps or g('num_steps')
    vh, vl, vheads, vi = g('vit_hidden'), g('vit_layers'), g('vit_heads'), g('vit_inter')
    side, patch, shuf = g('image_size'), g('patch_size'), g('vit_pixel_shuffle')
    every = g('self_attn_every_n_layers', 2)
    P = (side // patch) ** 2
    ntok = g('n_img_tokens')
    V, lang = a.views, a.lang or g('tokenizer_max_length', 48)
    T = V * ntok + lang + 1
    vt = V * P
    kv = hkv * hd
    n_self = sum(1 for i in range(L) if every and i % every == 0)
    n_cross = L - n_self
    ops = [
        gemm('vision', 'patch_embed', 1, vt, vh, 3 * patch * patch),
        gemm('vision', 'vit_qkv', vl, vt, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V),
        gemm('vision', 'vit_o', vl, vt, vh, vh),
        gemm('vision', 'vit_fc1', vl, vt, vi, vh),
        gemm('vision', 'vit_fc2', vl, vt, vh, vi),
        gemm('vision', 'connector', 1, V * ntok, H, vh * shuf * shuf),
        gemm('prefix', 'lm_qkv', L, T, hq * hd + 2 * kv, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('denoise', 'ex_q', L * steps, ch, hq * hd, eh),
        gemm('denoise', 'ex_kv_self', n_self * steps, ch, 2 * kv, eh),
        gemm('denoise', 'ex_kv_cross', n_cross * steps, T, 2 * kv, kv),
        attn('denoise', 'ex_attn_self', n_self * steps, ch, T + ch, hd, hq, hkv),
        attn('denoise', 'ex_attn_cross', n_cross * steps, ch, T, hd, hq, hkv),
        gemm('denoise', 'ex_o', L * steps, ch, eh, hq * hd),
        gemm('denoise', 'ex_gate_up', L * steps, ch, 2 * ei, eh),
        gemm('denoise', 'ex_down', L * steps, ch, eh, ei),
    ]
    return ops, f'smolvla views={V} lang={lang} T={T} chunk={ch} steps={steps}'


def build_gr00t_n1_7(m, a):
    """GR00T N1.7 as vla.cpp runs it: Qwen3-VL tower + deepstack mergers, 16 LM
    layers, 4 VL self-attention layers, then 32 AlternateVLDiT layers per flow
    step. adaLN modulation and the cross-attention K/V are computed once per
    inference (as vla.cpp does), not per step."""
    g = lambda k, d=None: m.get('gr00t_n1_7.' + k, d)
    vh, vl, vheads, vi = g('vit_hidden'), g('vit_layers'), g('vit_heads'), g('vit_inter')
    patch, side, merge = g('patch_size'), g('image_target_size'), g('spatial_merge_size')
    pflat, vmerged, ntok = g('vit_patch_flat'), g('vit_merged_dim'), g('n_img_tokens_per_view')
    H, L, I = g('lm_hidden'), g('lm_layers_used'), g('lm_inter')
    hq, hkv, hd = g('lm_q_heads'), g('lm_kv_heads'), g('lm_head_dim')
    sl, sh, shd, sff = g('vlsa_layers'), g('vlsa_heads'), g('vlsa_head_dim'), g('vlsa_ff_inner')
    dh, dl, dheads, dhd = g('dit_hidden'), g('dit_layers'), g('dit_heads'), g('dit_head_dim')
    every2 = 2 * g('attend_text_every_n_blocks', 2)
    ah, ad, emb = g('action_horizon'), g('action_dim'), g('input_embedding_dim')
    steps = a.steps or g('num_inference_timesteps')
    P = (side // patch) ** 2
    V, lang = a.views, a.lang or 20          # lang: chat template + task text (148 tokens with 2 views)
    vt, nimg = V * P, V * ntok
    T = nimg + lang
    Td = 1 + ah                              # state token + action tokens
    cross = [i for i in range(dl) if i % 2 == 0]
    n_txt = sum(1 for i in cross if i % every2 == 0)
    n_img = len(cross) - n_txt
    n_self = dl - len(cross)
    f32w = dict(wbytes=4)                    # embodiment MLPs are converted to f32 at load
    ops = [
        gemm('vision', 'patch_embed', 1, vt, vh, pflat),
        gemm('vision', 'vit_qkv', vl, vt, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V),
        gemm('vision', 'vit_o', vl, vt, vh, vh),
        gemm('vision', 'vit_fc1', vl, vt, vi, vh),
        gemm('vision', 'vit_fc2', vl, vt, vh, vi),
        gemm('vision', 'merger_fc1', 4, nimg, vmerged, vmerged),
        gemm('vision', 'merger_fc2', 4, nimg, H, vmerged),
        gemm('prefix', 'lm_qkv', L, T, (hq + 2 * hkv) * hd, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('prefix', 'vlsa_qkv', sl, T, 3 * sh * shd, H),
        attn('prefix', 'vlsa_attn', sl, T, T, shd, sh, sh),
        gemm('prefix', 'vlsa_o', sl, T, H, sh * shd),
        gemm('prefix', 'vlsa_ff0', sl, T, sff, H),
        gemm('prefix', 'vlsa_ff2', sl, T, H, sff),
        gemm('prefix', 'dit_kv_txt', n_txt, lang, 2 * dh, H),
        gemm('prefix', 'dit_kv_img', n_img, nimg, 2 * dh, H),
        gemm('denoise', 'act_enc_w1', steps, ah, emb, ad, **f32w),
        gemm('denoise', 'act_enc_w2', steps, ah, emb, 2 * emb, **f32w),
        gemm('denoise', 'act_enc_w3', steps, ah, emb, emb, **f32w),
        gemm('denoise', 'dit_q_cross', len(cross) * steps, Td, dh, dh),
        attn('denoise', 'dit_attn_txt', n_txt * steps, Td, lang, dhd, dheads, dheads),
        attn('denoise', 'dit_attn_img', n_img * steps, Td, nimg, dhd, dheads, dheads),
        gemm('denoise', 'dit_qkv_self', n_self * steps, Td, 3 * dh, dh),
        attn('denoise', 'dit_attn_self', n_self * steps, Td, Td, dhd, dheads, dheads),
        gemm('denoise', 'dit_o', dl * steps, Td, dh, dh),
        gemm('denoise', 'dit_ff0', dl * steps, Td, 4 * dh, dh),
        gemm('denoise', 'dit_ff2', dl * steps, Td, dh, 4 * dh),
        gemm('denoise', 'proj_out2', steps, Td, 1024, dh),
        gemm('denoise', 'act_dec_l1', steps, ah, 1024, 1024, **f32w),
        gemm('denoise', 'act_dec_l2', steps, ah, ad, 1024, **f32w),
    ]
    return ops, f'gr00t_n1_7 views={V} lang={lang} T={T} horizon={ah} steps={steps}'


def build_vla_jepa(m, a):
    """VLA-JEPA as vla.cpp runs it: GR00T N1.7's Qwen3-VL tower and mergers, all
    28 LM layers, then 16 DiT-B layers per flow step over the state token, 32
    future tokens and the action horizon. Even layers cross-attend to the LM's
    last hidden states at the 32 <|embodied_action|> tokens, whose K/V are
    computed once per inference."""
    g = lambda k, d=None: m.get('vla_jepa.' + k, d)
    vh, vl, vheads, vi = g('vit_hidden'), g('vit_layers'), g('vit_heads'), g('vit_inter')
    patch, side, merge = g('patch_size'), g('image_target_size'), g('spatial_merge_size')
    pflat, vmerged = g('vit_patch_flat'), g('vit_merged_dim')
    H, L, I = g('lm_hidden'), g('lm_layers'), g('lm_inter')
    hq, hkv, hd = g('lm_q_heads'), g('lm_kv_heads'), g('lm_head_dim')
    dh, dl, dheads, dhd = g('dit_hidden'), g('dit_layers'), g('dit_heads'), g('dit_head_dim')
    ah, ad, nf = g('action_horizon'), g('action_dim'), g('num_future_tokens')
    cross_dim, out_dim = g('cross_dim'), g('output_dim')
    steps = a.steps or g('num_inference_timesteps')
    P = (side // patch) ** 2
    V, lang = a.views, a.lang or 98          # lang: everything but the image tokens (226 tokens with 2 views)
    vt, nimg = V * P, V * P // (merge * merge)
    T = nimg + lang
    Td = 1 + nf + ah                         # state token + future tokens + action tokens
    n_cross = (dl + 1) // 2
    n_self = dl - n_cross
    f32w = dict(wbytes=4)                    # the encoders and decoder are converted to f32 at load
    ops = [
        gemm('vision', 'patch_embed', 1, vt, vh, pflat),
        gemm('vision', 'vit_qkv', vl, vt, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V),
        gemm('vision', 'vit_o', vl, vt, vh, vh),
        gemm('vision', 'vit_fc1', vl, vt, vi, vh),
        gemm('vision', 'vit_fc2', vl, vt, vh, vi),
        gemm('vision', 'merger_fc1', 4, nimg, vmerged, vmerged),
        gemm('vision', 'merger_fc2', 4, nimg, H, vmerged),
        gemm('prefix', 'lm_qkv', L, T, (hq + 2 * hkv) * hd, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('prefix', 'dit_kv_cond', n_cross, nf, 2 * dh, cross_dim),
        gemm('denoise', 'act_enc_l1', steps, ah, dh, ad, **f32w),
        gemm('denoise', 'act_enc_l2', steps, ah, dh, 2 * dh, **f32w),
        gemm('denoise', 'act_enc_l3', steps, ah, dh, dh, **f32w),
        gemm('denoise', 'dit_q_cross', n_cross * steps, Td, dh, dh),
        attn('denoise', 'dit_attn_cross', n_cross * steps, Td, nf, dhd, dheads, dheads),
        gemm('denoise', 'dit_qkv_self', n_self * steps, Td, 3 * dh, dh),
        attn('denoise', 'dit_attn_self', n_self * steps, Td, Td, dhd, dheads, dheads),
        gemm('denoise', 'dit_o', dl * steps, Td, dh, dh),
        gemm('denoise', 'dit_ff0', dl * steps, Td, 4 * dh, dh),
        gemm('denoise', 'dit_ff2', dl * steps, Td, dh, 4 * dh),
        gemm('denoise', 'proj_out2', steps, Td, out_dim, dh),
        gemm('denoise', 'act_dec_l1', steps, ah, out_dim, out_dim, **f32w),
        gemm('denoise', 'act_dec_l2', steps, ah, ad, out_dim, **f32w),
    ]
    return ops, f'vla_jepa views={V} lang={lang} T={T} horizon={ah} future={nf} steps={steps}'


def build_turbovla(m, a):
    """TurboVLA as vla-hip runs it: DINOv3 ViT-B/16 per view on the BF16 WMMA
    GEMMs (vision), the six fusion layers and their text enhancers in f32
    ("prefix"), the ACT decoder in f32 ("denoise"). BERT runs only when the
    instruction changes and is left out."""
    g = lambda k, d=None: m.get('turbovla.' + k, d)
    vd, vl, vh = g('vit_dim'), g('vit_layers'), g('vit_heads')
    side, patch, nreg = g('image_size'), g('patch_size'), g('num_register_tokens')
    H, fl, fh, fhd = g('hidden'), g('num_fusion_layers'), g('fusion_heads'), g('fusion_head_dim')
    eh, dl, dh, hz = g('text_enhancer_heads'), g('num_action_decoder_layers'), g('action_heads'), \
        g('action_horizon')
    lt, ns = g('max_text_length'), g('num_state_tokens')
    V = a.views
    P = (side // patch) ** 2
    T = 1 + nreg + P
    vt, vs = V * T, V * P
    FD, M = fh * fhd, V * P + lt + ns
    f = dict(wbytes=4, xbytes=4, fp32=True)
    ops = [
        gemm('vision', 'patch_embed', 1, vs, vd, 3 * patch * patch, **f),
        gemm('vision', 'vit_qkv', vl, vt, 3 * vd, vd),
        attn('vision', 'vit_attn', vl, T, T, vd // vh, vh * V, vh * V, fp32=True),
        gemm('vision', 'vit_o', vl, vt, vd, vd),
        gemm('vision', 'vit_fc1', vl, vt, 4 * vd, vd),
        gemm('vision', 'vit_fc2', vl, vt, vd, 4 * vd),
        gemm('vision', 'proj_fc1', 1, vs, 1024, vd, **f),
        gemm('vision', 'proj_skip', 1, vs, H, vd, **f),
        gemm('vision', 'proj_fc2', 1, vs, H, 1024, **f),
        gemm('prefix', 'fus_v', fl, vs, 2 * FD, H, **f),
        gemm('prefix', 'fus_l', fl, lt, 2 * FD, H, **f),
        attn('prefix', 'fus_attn_v', fl, vs, lt, fhd, fh, fh, fp32=True),
        attn('prefix', 'fus_attn_l', fl, lt, vs, fhd, fh, fh, fp32=True),
        gemm('prefix', 'fus_out_v', fl, vs, H, FD, **f),
        gemm('prefix', 'fus_out_l', fl, lt, H, FD, **f),
        gemm('prefix', 'enh_qkv', fl, lt, 3 * H, H, **f),
        attn('prefix', 'enh_attn', fl, lt, lt, H // eh, eh, eh, fp32=True),
        gemm('prefix', 'enh_o', fl, lt, H, H, **f),
        gemm('prefix', 'enh_fc1', fl, lt, 4 * H, H, **f),
        gemm('prefix', 'enh_fc2', fl, lt, H, 4 * H, **f),
        gemm('denoise', 'dec_self_qkv', dl, hz, 3 * H, H, **f),
        gemm('denoise', 'dec_cross_q', dl, hz, H, H, **f),
        gemm('denoise', 'dec_cross_kv', dl, M, 2 * H, H, **f),
        attn('denoise', 'dec_attn_cross', dl, hz, M, H // dh, dh, dh, fp32=True),
        gemm('denoise', 'dec_o', 2 * dl, hz, H, H, **f),
        gemm('denoise', 'dec_fc1', dl, hz, 8 * H, H, **f),
        gemm('denoise', 'dec_fc2', dl, hz, H, 8 * H, **f),
    ]
    return ops, f'turbovla views={V} vit_tokens={T} fused_tokens={M} horizon={hz}'


def build_vla_adapter(m, a):
    """VLA-Adapter as vla-hip runs it: DINOv2 and SigLIP per view and the
    projector (vision), Qwen2.5-0.5B over BOS, vision, prompt, 64 action
    queries and the stop token ("prefix"), 24 Bridge-Attention blocks over the
    8-step chunk ("denoise"; one pass, no flow steps)."""
    g = lambda k, d=None: m.get('vla_adapter.' + k, d)
    dh, dl, dhe, di = g('vit.dino.hidden'), g('vit.dino.layers'), g('vit.dino.heads'), g('vit.dino.inter')
    sh, sl, she, si = g('vit.sig.hidden'), g('vit.sig.layers'), g('vit.sig.heads'), g('vit.sig.inter')
    side, patch, np_ = g('vit.image_size'), g('vit.patch_size'), g('vit.n_patches')
    vdim, pm = g('vit.vdim'), g('vit.proj_mid')
    H, L, hq, hkv, hd, I = g('lm.hidden'), g('lm.layers'), g('lm.q_heads'), g('lm.kv_heads'), \
        g('lm.head_dim'), g('lm.inter')
    ch, ntok, nb, hh = g('action.chunk'), g('action.num_tokens'), g('action.head_blocks'), g('action.head_heads')
    V, lang = a.views, a.lang or 48
    pd = 3 * patch * patch
    Td, Ts = np_ + 5, np_
    vs = V * np_
    T = 1 + vs + (lang - 1) + ntok + 1
    nk = ch + ntok + 1 + vs
    f = dict(wbytes=4, xbytes=4, fp32=True)
    ops = [
        gemm('vision', 'dino_patch', 1, vs, dh, pd, **f),
        gemm('vision', 'dino_qkv', dl, V * Td, 3 * dh, dh),
        attn('vision', 'dino_attn', dl, Td, Td, dh // dhe, dhe * V, dhe * V, fp32=True),
        gemm('vision', 'dino_o', dl, V * Td, dh, dh),
        gemm('vision', 'dino_fc1', dl, V * Td, di, dh),
        gemm('vision', 'dino_fc2', dl, V * Td, dh, di),
        gemm('vision', 'sig_patch', 1, vs, sh, pd, **f),
        gemm('vision', 'sig_qkv', sl, V * Ts, 3 * sh, sh),
        attn('vision', 'sig_attn', sl, Ts, Ts, sh // she, she * V, she * V),
        gemm('vision', 'sig_o', sl, V * Ts, sh, sh),
        gemm('vision', 'sig_fc1', sl, V * Ts, (si + 127) // 128 * 128, sh),
        gemm('vision', 'sig_fc2', sl, V * Ts, sh, (si + 127) // 128 * 128),
        gemm('vision', 'proj_fc1', 1, vs, pm, vdim),
        gemm('vision', 'proj_fc2', 1, vs, H, pm),
        gemm('vision', 'proj_fc3', 1, vs, H, H),
        gemm('prefix', 'lm_qkv', L, T, (hq + 2 * hkv) * hd, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv, fp32=True),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('denoise', 'head_hx', nb, ch, 3 * H, H),
        gemm('denoise', 'head_adapter', nb, ntok + 1, 2 * H, H),
        gemm('denoise', 'head_task', nb, vs, 2 * H, H),
        attn('denoise', 'head_attn', nb, ch, nk, H // hh, hh, hh, fp32=True),
        gemm('denoise', 'head_o', nb, ch, H, H),
        gemm('denoise', 'head_ffn', nb, ch, H, H),
    ]
    return ops, f'vla_adapter views={V} lang={lang} T={T} chunk={ch} keys={nk}'


def build_xr0(m, a, arch='xr0'):
    """Xiaomi-Robotics-0 as vla-hip runs it: Qwen3-VL tower (24 layers, the
    dimensions are fixed in src/xr0.c), 36 LM layers, then a 16-layer DiT over
    [sink, state, actions] for 5 Euler steps. DiT attention is f32 over the
    saved LM K/V plus the 32 queries. int8 (VLA_HIP_EXPERT_I8) shrinks the DiT
    GEMM weights only; this list is the BF16 path. XR1 (arch xr1) is the same
    list with a 36-layer DiT, 60-wide state and actions, and an output head
    of 1024 -> 1024 -> 60 where XR0's is 32 -> 32."""
    g = lambda k, d=None: m.get(arch + '.' + k, d)
    vh, vl, vheads, vi = 1024, 24, 16, 4096
    patch, temporal, merge, side = 16, 2, 2, 256
    H = g('vlm.hidden', 2560)
    L, I = g('vlm.n_layers', 36), g('vlm.intermediate', 9728)
    hq, hkv, hd = g('vlm.n_q_heads', 32), g('vlm.n_kv_heads', 8), g('vlm.head_dim', 128)
    Dh, dl = g('dit.hidden', 1024), g('dit.n_layers', 16)
    dheads, dhd = g('dit.n_heads', 8), g('dit.head_dim', 128)
    ah, ad = g('action_length', 30), g('action_dim', 32)
    sd = g('state_dim', 32)
    steps = a.steps or g('num_steps', 5)
    ff = 4096
    mid = Dh if arch == 'xr1' else ad
    P = (side // patch) ** 2
    ntok = P // (merge * merge)
    V = a.views
    nimg = V * ntok
    lang = a.lang or (58 if arch == 'xr1' else 20)
    T = nimg + lang
    Q = ah + 2
    Sk = T + Q
    qkv = (hq + 2 * hkv) * hd
    merged = vh * merge * merge
    pflat = 3 * temporal * patch * patch
    f32a = dict(fp32=True)
    ops = [
        gemm('vision', 'patch_embed', 1, V * P, vh, pflat),
        gemm('vision', 'vit_qkv', vl, V * P, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V, **f32a),
        gemm('vision', 'vit_o', vl, V * P, vh, vh),
        gemm('vision', 'vit_fc1', vl, V * P, vi, vh),
        gemm('vision', 'vit_fc2', vl, V * P, vh, vi),
        gemm('vision', 'merger_fc1', 4, nimg, merged, merged),
        gemm('vision', 'merger_fc2', 4, nimg, H, merged),
        gemm('prefix', 'lm_qkv', L, T, qkv, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv, **f32a),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('denoise', 'state_proj', 1, 1, Dh, sd),
        gemm('denoise', 'state_proj2', 1, 1, Dh, Dh),
        gemm('denoise', 'action_in', steps, ah, Dh, ad),
        gemm('denoise', 'action_in2', steps, ah, Dh, Dh),
        gemm('denoise', 'dit_qkv', dl * steps, Q, 3 * Dh, Dh),
        attn('denoise', 'dit_attn', dl * steps, Q, Sk, dhd, dheads, dheads,
             qbytes=4, kvbytes=4, obytes=4, **f32a),
        gemm('denoise', 'dit_o', dl * steps, Q, Dh, Dh),
        gemm('denoise', 'dit_gate_up', dl * steps, Q, 2 * ff, Dh),
        gemm('denoise', 'dit_down', dl * steps, Q, Dh, ff),
        gemm('denoise', 'action_out', steps, ah, mid, Dh),
        gemm('denoise', 'action_out2', steps, ah, ad, mid),
    ]
    return ops, f'{arch} views={V} lang={lang} T={T} queries={Q} steps={steps}'


def build_lingbot_va(m, a):
    """LingBot-VA as vla-hip runs it (src/lingbot.c, steady state with the KV cache
    full): a 30-block DiT, dim 3072 (24 heads of 128), FFN 14336, one block = six
    3072x3072 GEMMs (q k v o and the cross-attention's q o), self-attention over the 2160
    cache slots, cross-attention over the 512 text tokens, FFN up and down. The video
    pass is 21 steps (20 + the cache pad) of 128 tokens, both CFG batch elements (256
    rows); the action pass is 51 steps of 16 tokens (the conditional element only, 16
    rows; the pad step's second element is not counted). 'prefix' is the cache update:
    4 frames (512 tokens, 1024 rows) and the chunk's actions (32 rows). The cross keys
    and values come from the prompt once per episode and are not counted. --steps
    replaces the video step count."""
    D, FF, L, H, hd = 3072, 14336, 30, 24, 128
    cap, txt = 2160, 512
    vsteps = a.steps or 21
    asteps = 51
    ops = []

    def block(phase, name, count, rows, tq, batch):
        ops.extend([
            gemm(phase, name + '_qkvo', count * L * 6, rows, D, D),
            attn(phase, name + '_self', count * L * batch, tq, cap, hd, H, H, qbytes=2, kvbytes=2),
            attn(phase, name + '_cross', count * L * batch, tq, txt, hd, H, H, qbytes=2, kvbytes=2),
            gemm(phase, name + '_ffn_up', count * L, rows, FF, D, ybytes=2),
            gemm(phase, name + '_ffn_down', count * L, rows, D, FF, ybytes=2),
        ])

    block('prefix', 'cache_video', 1, 1024, 512, 2)
    block('prefix', 'cache_action', 1, 32, 16, 2)
    block('denoise', 'video', vsteps, 256, 128, 2)
    block('denoise', 'action', asteps, 16, 16, 1)
    return ops, f'lingbot_va cache={cap} video_steps={vsteps} action_steps={asteps}'


def build_lingbot_vla2(m, a):
    """LingBot-VLA-V2 as vla-hip runs it (src/lingbot_vla2.c): the Qwen3-VL tower
    (as XR0's) on 256 px views, 36 LM layers over [vision_start, 64 image tokens,
    vision_end] per view, the prompt and 16 query rows, then per flow step a
    36-layer Qwen2 expert (hidden 768, 32 q / 8 kv heads of 128) over the 51
    suffix rows [state, 50 actions] attending the saved LM K/V. Its MoE runs dense:
    one gate|up GEMM over all 32 routed experts (2 x 32 x 512 rows) and one down
    GEMM over their concatenated 16384 columns, the routing weight applied in the
    SiLU-multiply (51 rows x top 4 select nearly every expert anyway), plus the
    shared expert (704). adaRMS scales and the time half of time_mlp_in are baked
    per step at load. This list is the BF16 path."""
    g = lambda k, d=None: m.get('lingbot_vla_v2.' + k, d)
    vh, vl, vheads, vi = 1024, 24, 16, 4096
    patch, temporal, merge, side = 16, 2, 2, g('action.image_side', 256)
    H = g('vlm.hidden', 2560)
    L, I = g('vlm.n_layers', 36), g('vlm.intermediate', 9728)
    hq, hkv, hd = g('vlm.n_q_heads', 32), g('vlm.n_kv_heads', 8), g('vlm.head_dim', 128)
    eh, el = g('expert.hidden', 768), g('expert.n_layers', 36)
    eq, ekv, ehd = g('expert.n_q_heads', 32), g('expert.n_kv_heads', 8), g('expert.head_dim', 128)
    E, ei, si = g('expert.moe_experts', 32), g('expert.moe_intermediate', 512), g('expert.moe_shared_intermediate', 704)
    ch, ad = g('action.chunk', 50), g('action.max_dim', 55)
    nq = 2 * g('action.num_query_tokens', 8)
    steps = a.steps or g('action.num_steps', 10)
    P = (side // patch) ** 2
    ntok = P // (merge * merge)
    V = a.views
    nimg = V * ntok
    lang = a.lang or 12
    T = V * (ntok + 2) + lang + nq
    Q = ch + 1
    merged = vh * merge * merge
    pflat = 3 * temporal * patch * patch
    f32a = dict(fp32=True)
    n = el * steps
    ops = [
        gemm('vision', 'patch_embed', 1, V * P, vh, pflat),
        gemm('vision', 'vit_qkv', vl, V * P, 3 * vh, vh),
        attn('vision', 'vit_attn', vl, P, P, vh // vheads, vheads * V, vheads * V, **f32a),
        gemm('vision', 'vit_o', vl, V * P, vh, vh),
        gemm('vision', 'vit_fc1', vl, V * P, vi, vh),
        gemm('vision', 'vit_fc2', vl, V * P, vh, vi),
        gemm('vision', 'merger_fc1', 4, nimg, merged, merged),
        gemm('vision', 'merger_fc2', 4, nimg, H, merged),
        gemm('prefix', 'lm_qkv', L, T, (hq + 2 * hkv) * hd, H),
        attn('prefix', 'lm_attn', L, T, T, hd, hq, hkv, **f32a),
        gemm('prefix', 'lm_o', L, T, H, hq * hd),
        gemm('prefix', 'lm_gate_up', L, T, 2 * I, H),
        gemm('prefix', 'lm_down', L, T, H, I),
        gemm('denoise', 'state_proj', 1, 1, eh, ad),
        gemm('denoise', 'action_in', steps, ch, eh, ad),
        gemm('denoise', 'time_mlp_in', steps, ch, eh, eh),
        gemm('denoise', 'time_mlp_out', steps, ch, eh, eh),
        gemm('denoise', 'ex_qkv', n, Q, (eq + 2 * ekv) * ehd, eh),
        attn('denoise', 'ex_attn', n, Q, T + Q, ehd, eq, ekv, **f32a),
        gemm('denoise', 'ex_o', n, Q, eh, eq * ehd),
        gemm('denoise', 'ex_router', n, Q, E, eh),
        gemm('denoise', 'moe_gate_up', n, Q, 2 * E * ei, eh),
        gemm('denoise', 'moe_down', n, Q, eh, E * ei),
        gemm('denoise', 'shared_gu', n, Q, 2 * si, eh),
        gemm('denoise', 'shared_down', n, Q, eh, si),
        gemm('denoise', 'action_out', steps, ch, ad, eh),
    ]
    return ops, f'lingbot_vla_v2 views={V} lang={lang} T={T} suffix={Q} steps={steps}'


def build_xvla(m, a):
    """X-VLA as vla-hip runs it (src/xvla.c): DaViT on 224 px views (per stage a
    strided conv as im2col + GEMM, then pairs of a window-attention block over
    12 x 12 windows padded to whole windows, and a channel-attention block over
    32-channel groups, each with an FFN of 4 C), the image projection
    2048 -> 1024 on [mean | 49 patches] per view, the 12-layer BART encoder over
    [view 0's 50 tokens; 50 prompt ids], the context projections, then per flow
    step a 24-block transformer (hidden 1024, 16 heads of 64, FFN 4096) over 30
    action + 100 encoder + 100 aux + 32 prompt rows, the domain's action linears
    in f32. This list is the BF16 path."""
    g = lambda k, d=None: m.get('xvla.' + k, d)
    side, win = g('image_size', 224), g('window_size', 12)
    V = a.views
    H, depth, F = g('hidden', 1024), g('depth', 24), g('act_ffn', 4096)
    heads = g('heads', 16)
    dm, el, eh, ef = g('d_model', 1024), g('enc_layers', 12), g('enc_heads', 16), g('enc_ffn', 4096)
    A, D, Dp, Dt = g('num_actions', 30), g('dim_action', 20), g('dim_proprio', 20), g('dim_time', 32)
    steps = a.steps or g('denoise_steps', 10)
    text = g('text_len', 50)
    f32a = dict(fp32=True)
    ops = []
    hw, cin = side, 3
    defaults = [(1, 256, 7, 4, 3), (1, 512, 3, 2, 1), (9, 1024, 3, 2, 1), (1, 2048, 3, 2, 1)]
    for s, (dd, dc, dk, dst, dp) in enumerate(defaults):
        dep, C = g(f'davit_depth_{s}', dd), g(f'davit_dim_{s}', dc)
        k, st, pd = g(f'davit_patch_{s}', dk), g(f'davit_stride_{s}', dst), g(f'davit_padding_{s}', dp)
        hw = (hw + 2 * pd - k) // st + 1
        L, nwx = hw * hw, (hw + win - 1) // win
        lpad = nwx * nwx * win * win
        kp = (k * k * cin + 63) // 64 * 64
        hds = C // 32
        ops += [
            gemm('vision', f's{s}_conv', 1, V * L, C, kp),
            gemm('vision', f's{s}_win_qkv', dep, V * lpad, 3 * C, C),
            attn('vision', f's{s}_win_attn', dep, win * win, win * win, 32, hds * V * nwx * nwx,
                 hds * V * nwx * nwx, **f32a),
            gemm('vision', f's{s}_win_proj', dep, V * lpad, C, C),
            gemm('vision', f's{s}_ch_qkv', dep, V * L, 3 * C, C),
            attn('vision', f's{s}_ch_attn', dep, 32, 32, L, hds * V, hds * V, **f32a),
            gemm('vision', f's{s}_ch_proj', dep, V * L, C, C),
            gemm('vision', f's{s}_fc1', 2 * dep, V * L, 4 * C, C),
            gemm('vision', f's{s}_fc2', 2 * dep, V * L, C, 4 * C),
        ]
        cin = C
    T = (hw * hw + 1)
    P = T + text
    n = depth * steps
    S = A + P + 2 * T + g('soft_prompts', 32)
    ops += [
        gemm('vision', 'img_proj', 1, V * T, g('projection_dim', 1024), cin),
        gemm('prefix', 'enc_qkv', el, P, 3 * dm, dm),
        attn('prefix', 'enc_attn', el, P, P, dm // eh, eh, eh, **f32a),
        gemm('prefix', 'enc_o', el, P, dm, dm),
        gemm('prefix', 'enc_fc1', el, P, ef, dm),
        gemm('prefix', 'enc_fc2', el, P, dm, ef),
        gemm('prefix', 'vlm_proj', 1, P, H, dm),
        gemm('prefix', 'aux_proj', 1, T * max(V - 1, 0), H, dm),
        gemm('denoise', 'action_enc', steps, A, H, D + Dp + Dt, wbytes=4, xbytes=4, **f32a),
        gemm('denoise', 'blk_qkv', n, S, 3 * H, H),
        attn('denoise', 'blk_attn', n, S, S, H // heads, heads, heads, **f32a),
        gemm('denoise', 'blk_proj', n, S, H, H),
        gemm('denoise', 'blk_fc1', n, S, F, H, ybytes=2),
        gemm('denoise', 'blk_fc2', n, S, H, F),
        gemm('denoise', 'action_dec', steps, A, D, H, wbytes=4, xbytes=4, **f32a),
    ]
    return ops, f'xvla views={V} encoder rows={P} seq={S} steps={steps}'


BUILDERS = {'pi05': build_pi05, 'smolvla': build_smolvla, 'gr00t_n1_7': build_gr00t_n1_7,
            'vla_jepa': build_vla_jepa, 'turbovla': build_turbovla, 'vla_adapter': build_vla_adapter,
            'xr0': build_xr0, 'xr1': lambda m, a: build_xr0(m, a, 'xr1'),
            'lingbot_va': build_lingbot_va, 'lingbot_vla_v2': build_lingbot_vla2,
            'xvla': build_xvla}


# --------------------------------------------------------------------------- model

def roof_time(op, hw):
    """Lower bound in seconds: compute at WMMA peak vs bytes at DRAM read
    bandwidth (per-op weights are streamed once per execution; the denoise
    expert's 600 MB per step does not fit the 32 MB MALL)."""
    peak = hw['fma_f32' if op.fp32 else 'wmma_bf16_f32acc'] * 1e12
    bw = hw['read_bw_1GB'] * 1e9
    return max(op.flops / peak, op.bytes / bw)


def measure(binary, shape, pad):
    """Small-T shapes run the packed (weight-streaming, cache-cold) path the
    engine uses for denoise; the rest run the tiled path."""
    T, N, K = shape
    env = dict(os.environ)
    if pad:
        env['BENCH_PADX'] = env['BENCH_PADW'] = str(pad)
    mode = '--bench-packed' if T <= 64 else '--bench-shape'
    try:
        out = subprocess.run([binary, mode, str(T), str(N), str(K)], env=env,
                             capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    mt = re.search(r'([\d.]+)\s*us', out)
    t = float(mt.group(1)) * 1e-6 if mt else 0.0
    return t if t > 1e-6 else None


def svg_plot(path, hw, points, title):
    """Log-log roofline: DRAM / MALL / L2 bandwidth slopes, WMMA and FP32 roofs."""
    W, Hh, ml, mb, mt, mr = 760, 480, 70, 50, 30, 20
    x0, x1, y0, y1 = -1, 4, -2, 2.2          # log10 FLOP/B, log10 TFLOP/s
    X = lambda ai: ml + (math.log10(ai) - x0) / (x1 - x0) * (W - ml - mr)
    Y = lambda tf: Hh - mb - (math.log10(tf) - y0) / (y1 - y0) * (Hh - mb - mt)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Hh}" '
         f'font-family="sans-serif" font-size="11">',
         f'<rect width="{W}" height="{Hh}" fill="white"/>',
         f'<text x="{W / 2}" y="18" text-anchor="middle" font-size="13">{title}</text>']
    for e in range(x0, x1 + 1):
        s.append(f'<line x1="{X(10 ** e)}" y1="{mt}" x2="{X(10 ** e)}" y2="{Hh - mb}" stroke="#eee"/>')
        s.append(f'<text x="{X(10 ** e)}" y="{Hh - mb + 15}" text-anchor="middle">1e{e}</text>')
    for e in range(y0, math.floor(y1) + 1):
        s.append(f'<line x1="{ml}" y1="{Y(10 ** e)}" x2="{W - mr}" y2="{Y(10 ** e)}" stroke="#eee"/>')
        s.append(f'<text x="{ml - 6}" y="{Y(10 ** e) + 4}" text-anchor="end">{10 ** e:g}</text>')
    s.append(f'<text x="{W / 2}" y="{Hh - 12}" text-anchor="middle">arithmetic intensity (FLOP/byte)</text>')
    s.append(f'<text x="16" y="{Hh / 2}" transform="rotate(-90 16 {Hh / 2})" '
             f'text-anchor="middle">TFLOP/s</text>')
    peak = hw['wmma_bf16_f32acc']
    roofs = [('DRAM', hw['read_bw_1GB'] / 1e3, '#c33'), ('MALL', hw['read_bw_16MB'] / 1e3, '#e90'),
             ('L2', hw['read_bw_1MB'] / 1e3, '#999')]
    for name, tbps, col in roofs:
        ai_r = peak / tbps
        a_lo = 10 ** x0
        s.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.5" points="'
                 f'{X(a_lo)},{Y(max(a_lo * tbps, 10 ** y0))} {X(ai_r)},{Y(peak)}"/>')
        a_t = a_lo * 1.6
        s.append(f'<text x="{X(a_t)}" y="{Y(a_t * tbps) - 6}" fill="{col}">'
                 f'{name} {tbps * 1e3:.0f} GB/s</text>')
    s.append(f'<line x1="{X(peak / (hw["read_bw_1MB"] / 1e3))}" y1="{Y(peak)}" x2="{W - mr}" '
             f'y2="{Y(peak)}" stroke="#36c" stroke-width="1.5"/>')
    s.append(f'<text x="{X(peak / (hw["read_bw_1MB"] / 1e3)) + 4}" y="{Y(peak) - 5}" fill="#36c">'
             f'WMMA BF16 {peak:.1f} TFLOP/s</text>')
    f32 = hw['fma_f32']
    s.append(f'<line x1="{X(f32 / (hw["read_bw_1MB"] / 1e3))}" y1="{Y(f32)}" x2="{W - mr}" '
             f'y2="{Y(f32)}" stroke="#36c" stroke-dasharray="4 3"/>')
    s.append(f'<text x="{X(f32 / (hw["read_bw_1MB"] / 1e3)) + 4}" y="{Y(f32) - 5}" fill="#36c">'
             f'FP32 FMA {f32:.1f}</text>')
    cols = {'vision': '#2a2', 'prefix': '#36c', 'denoise': '#c33'}
    # one label column per phase, to the right of that phase's points
    for phase, c in cols.items():
        grp = sorted((p for p in points if p[1] == phase and p[3] > 0), key=lambda p: -p[3])
        if not grp:
            continue
        if phase == 'vision':
            lx = min(X(p[2]) for p in grp) - 150
            ly0 = Y(grp[-1][3]) + 40
        else:
            lx = max(X(p[2]) for p in grp) + 60
            ly0 = Y(grp[0][3]) + 40
        for i, (name, _, ai, tf) in enumerate(grp):
            ly = ly0 + i * 12
            s.append(f'<circle cx="{X(ai)}" cy="{Y(tf)}" r="4" fill="{c}" fill-opacity="0.7"/>')
            s.append(f'<line x1="{X(ai) + 4}" y1="{Y(tf)}" x2="{lx - 2}" y2="{ly - 4}" '
                     f'stroke="{c}" stroke-width="0.4"/>')
            s.append(f'<text x="{lx}" y="{ly}" fill="{c}" font-size="10">{name} {tf:.1f}</text>')
    for i, (phase, c) in enumerate(cols.items()):
        s.append(f'<circle cx="{W - mr - 90}" cy="{Hh - mb - 60 + i * 16}" r="4" fill="{c}"/>')
        s.append(f'<text x="{W - mr - 80}" y="{Hh - mb - 56 + i * 16}">{phase}</text>')
    s.append('</svg>')
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w') as f:
        f.write('\n'.join(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('gguf')
    ap.add_argument('--views', type=int, default=2)
    ap.add_argument('--lang', type=int, default=0, help='language tokens (default: model value)')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--hw', default=os.path.join(HERE, 'gfx1151.json'))
    ap.add_argument('--measure', metavar='TEST_KERNELS', help='time GEMM shapes with --bench-shape')
    ap.add_argument('--pad', type=int, default=64, help='row pad used for measured prefix GEMMs')
    ap.add_argument('--e2e-ms', type=float, default=0, help='measured end-to-end latency')
    ap.add_argument('--kernels', type=int, default=0, help='kernel launches per inference')
    ap.add_argument('--svg')
    a = ap.parse_args()

    hw = json.load(open(a.hw))
    meta = gguf_meta(a.gguf)
    arch = meta.get('general.architecture') or next(
        (k.split('.')[0] for k in meta if k.endswith('.architecture')), None)
    arch = meta.get(f'{arch}.architecture', arch)
    if arch not in BUILDERS:
        sys.exit(f'no roofline builder for architecture {arch!r}; add build_{arch}()')
    ops, desc = BUILDERS[arch](meta, a)

    peak, bw = hw['wmma_bf16_f32acc'], hw['read_bw_1GB']
    print(f'# {desc}')
    print(f'# ceilings: WMMA BF16 {peak:.1f} TFLOP/s, DRAM {bw:.0f} GB/s, MALL {hw["read_bw_16MB"]:.0f} GB/s, '
          f'ridge {peak * 1e3 / bw:.0f} FLOP/B, launch {hw["launch_graph"]:.2f} us')
    hdr = f'{"phase":8} {"op":14} {"n":>5} {"T x N x K":>20} {"GFLOP":>8} {"MB":>8} {"AI":>6} ' \
          f'{"bound":>5} {"floor ms":>9}'
    if a.measure:
        hdr += f' {"meas ms":>8} {"TFLOP/s":>8} {"%roof":>6}'
    print(hdr)
    tot = {}
    meas_tot = {}
    points = []
    cache = {}
    for op in ops:
        t = roof_time(op, hw) * op.count
        op_peak = hw['fma_f32'] if op.fp32 else peak
        bound = 'mem' if op.ai < op_peak * 1e3 / bw else 'comp'
        shp = 'x'.join(map(str, op.shape)) if op.shape else ''
        line = (f'{op.phase:8} {op.name:14} {op.count:5d} {shp:>20} {op.flops * op.count / 1e9:8.1f} '
                f'{op.bytes * op.count / 1e6:8.1f} {op.ai:6.0f} {bound:>5} {t * 1e3:9.2f}')
        tot[op.phase] = tot.get(op.phase, 0) + t
        if a.measure and op.shape:
            pad = a.pad if op.phase == 'prefix' else 0
            key = (op.shape, pad)
            if key not in cache:
                cache[key] = measure(a.measure, op.shape, pad)
            mt = cache[key]
            if mt:
                tf = op.flops / mt / 1e12
                line += f' {mt * op.count * 1e3:8.2f} {tf:8.1f} {100 * roof_time(op, hw) / mt:5.0f}%'
                meas_tot[op.phase] = meas_tot.get(op.phase, 0) + mt * op.count
                points.append((op.name, op.phase, op.ai, tf))
        elif not op.shape:
            points.append((op.name, op.phase, op.ai, 0))
        print(line)
    print()
    floor = sum(tot.values())
    for ph, t in tot.items():
        extra = f'   measured GEMMs {meas_tot[ph] * 1e3:7.2f} ms' if ph in meas_tot else ''
        print(f'floor {ph:8} {t * 1e3:8.2f} ms{extra}')
    launch = a.kernels * hw['launch_graph'] * 1e-6
    print(f'floor total    {floor * 1e3:8.2f} ms  ({1 / floor:.1f} Hz)')
    if a.kernels:
        print(f'launch floor   {launch * 1e3:8.2f} ms  ({a.kernels} kernels x {hw["launch_graph"]:.2f} us)')
    if a.e2e_ms:
        print(f'measured e2e   {a.e2e_ms:8.2f} ms  = {100 * (floor + launch) * 1e3 / a.e2e_ms:.0f}% of roofline')
    if a.svg:
        svg_plot(a.svg, hw, points, desc)
        print(f'wrote {a.svg}')


if __name__ == '__main__':
    main()
