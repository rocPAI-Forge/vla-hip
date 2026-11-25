#!/usr/bin/env python3
"""LingBot-VA's numeric reference: the checkpoint's own PyTorch code on the CPU.

robbyant/lingbot-va's wan_va (WanTransformer3DModel with its KV cache,
VA_Server._reset / _infer / _compute_kv_cache, the streaming Wan VAE) runs
unchanged in its own precision (bf16 everywhere, as _configure_model casts
it), with the transformer's weights read from Embodied.cpp's GGUF (raw bf16,
the converter's name map) and the VAE from the upstream diffusers folder.
Embodied.cpp's own engine cannot serve here: its VAE encoder and its
runtime-KV self-attention are CUDA-only.

  t5       UMT5-XXL embeddings of the LIBERO-10 prompts and of "" (the CFG
           negative), as VA_Server._get_t5_prompt_embeds makes them, weights
           from the text-encoder GGUF. Needs transformers with torch (run it
           with Embodied.cpp's venv); writes OUT/<task>.npy [512, 4096] f32.
  vae_f32  the upstream VAE in f32 on the frames of sessions (OUT/vae_f32.npz), the
           yardstick of tests/gate_lingbot_vae.py: how far bf16 is from f32.
  session  a LIBERO-10 rollout the way evaluation/libero/client.py drives the
           server: reset, then per chunk a predict on the episode's first
           frame (the server encodes it only on chunk 0), the [7, 4, 4] chunk
           executed (the first chunk skips its frame 0), and a cache update
           with every frame seen and the chunk. Each request is written to
           OUT/req_NNN.npz:

             kind ("predict" | "cache_update"), frames [V, F, 128, 128, 3] u8,
             latent [48, F', 8, 16] (the VAE's normalised output),
             latent_noise [1, 48, 4, 8, 16], action_noise [1, 30, 4, 4, 1]
             (predict, bf16 values), out [7, 4, 4] (predict), video
             [1, 48, 4, 8, 16] (the denoised latents), state [7, 4, 4]
             (cache update), ms

The LIBERO python (bench/libero.sh's venv) with diffusers >= 0.35 on
PYTHONPATH (AutoencoderKLWan):

  PYTHONPATH=.cache/lingbot-pydeps python python/lingbot_reference.py session \
      --task 0 --chunks 3 --t5 outputs/lingbot/t5 --out outputs/lingbot/ref_t0
"""

from __future__ import annotations

import argparse
import html
import importlib.machinery
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

MODELS = Path(os.environ.get("LINGBOT_DIR", "/home/amd/HF-MODELS/lingbot-va"))
UPSTREAM = Path(os.environ.get("LINGBOT_VA_DIR", "/home/amd/Repo/lingbot-va"))
EMBODIED = Path(os.environ.get("EMBODIED_DIR", "/home/amd/Repo/Embodied.cpp"))
CAMS = ("observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb")


def converter():
    sys.path.insert(0, str(EMBODIED / "scripts"))
    import convert_lingbot_va_to_gguf as conv
    return conv


def gguf_state(path: Path, rows, shapes: dict[str, tuple]):
    """{source name: torch bf16 tensor} from a converter-written GGUF."""
    import torch
    conv = converter()
    r = conv.gguf.GGUFReader(str(path))
    by_dst = {t.name: t for t in r.tensors}
    sd = {}
    for src, dst in rows:
        t = by_dst[dst]
        assert t.tensor_type == conv.gguf.GGMLQuantizationType.BF16, dst
        a = np.asarray(t.data).view(np.uint16)
        x = torch.from_numpy(a.copy()).view(torch.bfloat16)
        sd[src] = x.reshape(shapes[src]) if src in shapes else x
    return sd


def prompt_clean(text: str) -> str:
    # diffusers.pipelines.wan.pipeline_wan.prompt_clean; ftfy.fix_text is the
    # identity on the LIBERO prompts (plain ASCII)
    text = html.unescape(html.unescape(text)).strip()
    return re.sub(r"\s+", " ", text).strip()


def libero10_prompts() -> list[str]:
    from libero.libero import benchmark
    b = benchmark.get_benchmark_dict()["libero_10"]()
    return [b.get_task(i).language for i in range(b.get_num_tasks())]


def cmd_t5(a):
    import torch
    from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel
    conv = converter()
    cfg = UMT5Config.from_pretrained(MODELS / "up" / "text_encoder")
    with torch.device("meta"):
        model = UMT5EncoderModel(cfg)
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    rows = conv._text_encoder_tensor_map(cfg.num_layers)
    sd = gguf_state(MODELS / "lingbot_va_text_encoder_bf16.gguf", rows, shapes)
    sd["encoder.embed_tokens.weight"] = sd["shared.weight"]
    model.load_state_dict(sd, assign=True, strict=True)
    model = model.to(torch.bfloat16).eval()
    tok = AutoTokenizer.from_pretrained(MODELS / "tokenizer")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = a.prompt or libero10_prompts()
    for p in [""] + prompts:
        f = t5_file(out, p)
        if f.exists():
            continue
        t0 = time.time()
        ti = tok([prompt_clean(p)], padding="max_length", max_length=512, truncation=True,
                 add_special_tokens=True, return_attention_mask=True, return_tensors="pt")
        with torch.no_grad():
            e = model(ti.input_ids, ti.attention_mask).last_hidden_state.to(torch.bfloat16)[0]
        n = int(ti.attention_mask.sum())
        e = torch.cat([e[:n], e.new_zeros(512 - n, e.shape[1])])
        np.save(f, e.float().numpy())
        print(f"{f.name}: {n} tokens, {time.time() - t0:.1f} s", flush=True)


def t5_file(d: Path, p: str) -> Path:
    return d / ((re.sub(r"[^A-Za-z0-9]+", "_", p).strip("_") or "_negative_") + ".npy")


def upstream_server(t5_dir: Path, prompt: str, threads: int):
    """VA_Server for the libero config, built without CUDA, distributed or the
    text encoder; its _reset/_infer/_compute_kv_cache are the upstream code."""
    import torch
    torch.set_num_threads(threads)
    import diffusers.utils  # noqa: F401  probes for flash_attn before the stubs exist
    for m in ("flash_attn_interface", "flash_attn"):
        mod = types.ModuleType(m)
        mod.__spec__ = importlib.machinery.ModuleSpec(m, None)
        mod.flash_attn_func = None
        sys.modules.setdefault(m, mod)
    # the server's only use of diffusers' pipelines (whose import needs a
    # transformers of diffusers' vintage); the prompt is encoded by cmd_t5
    pw = types.ModuleType("diffusers.pipelines.wan.pipeline_wan")
    pw.prompt_clean = prompt_clean
    sys.modules.setdefault(pw.__name__, pw)
    fs = types.ModuleType("distributed.fsdp")  # FSDP2 sharding, unused on one device
    fs.shard_model = None
    sys.modules.setdefault(fs.__name__, fs)
    sys.path.insert(0, str(UPSTREAM / "wan_va"))
    import wan_va_server as S
    from configs import VA_CONFIGS
    from modules.model import WanTransformer3DModel
    from modules.utils import WanVAEStreamingWrapper, load_vae

    S.save_async = lambda *a, **k: None
    cfg = VA_CONFIGS["libero"]
    srv = object.__new__(S.VA_Server)
    srv.cache_name = "pos"
    srv.job_config = cfg
    srv.save_root = str(Path(os.environ.get("TMPDIR", "/tmp")) / "lingbot_ref")
    srv.dtype = cfg.param_dtype
    srv.device = torch.device("cpu")
    srv.enable_offload = False
    srv.scheduler = S.FlowMatchScheduler(shift=cfg.snr_shift, sigma_min=0.0, extra_one_step=True)
    srv.action_scheduler = S.FlowMatchScheduler(shift=cfg.action_snr_shift, sigma_min=0.0,
                                                extra_one_step=True)
    srv.scheduler.set_timesteps(1000, training=True)
    srv.action_scheduler.set_timesteps(1000, training=True)
    srv.vae = load_vae(str(MODELS / "up" / "vae"), torch_dtype=srv.dtype, torch_device="cpu")
    srv.streaming_vae = WanVAEStreamingWrapper(srv.vae)

    import json
    tcfg = json.loads((MODELS / "up" / "transformer" / "config.json").read_text())
    import inspect
    names = inspect.signature(WanTransformer3DModel.__init__).parameters
    kw = {k: v for k, v in tcfg.items() if k in names}
    kw["attn_mode"] = "torch"
    with torch.device("meta"):
        model = WanTransformer3DModel(**kw)
    model.rope.f_freqs_base, model.rope.h_freqs_base, model.rope.w_freqs_base = \
        model.rope._precompute_freqs_base()
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    rows = converter()._transformer_tensor_map(kw["num_layers"])
    sd = gguf_state(MODELS / "lingbot_va_transformer_bf16.gguf", rows, shapes)
    # the checkpoint's legacy conv patch_embedding has no module (from_pretrained drops it)
    sd = {k: v for k, v in sd.items() if k in shapes}
    model.load_state_dict(sd, assign=True, strict=True)
    srv.transformer = model.to(srv.dtype).eval().requires_grad_(False)
    srv.env_type = cfg.env_type
    srv.streaming_vae_half = None

    pe = torch.from_numpy(np.load(t5_file(t5_dir, prompt)))[None].to(srv.dtype)
    ne = torch.from_numpy(np.load(t5_file(t5_dir, "")))[None].to(srv.dtype)
    srv.encode_prompt = lambda **k: (pe, ne)

    enc = srv._encode_obs
    srv.last_latent = None

    def encode_obs(obs):
        lat = enc(obs)
        srv.last_latent = lat
        return lat
    srv._encode_obs = encode_obs
    return srv, S


class FixedNoise:
    """torch.randn for _infer's two draws (latents, then actions)."""

    def __init__(self, torch, draws):
        self.torch, self.draws, self.orig = torch, list(draws), torch.randn

    def __enter__(self):
        def randn(*shape, **kw):
            t = self.draws.pop(0)
            assert tuple(t.shape) == tuple(shape), (t.shape, shape)
            return t.to(kw.get("dtype", t.dtype)).clone()
        self.torch.randn = randn

    def __exit__(self, *exc):
        self.torch.randn = self.orig
        assert not self.draws


def extract_obs(obs):
    return {CAMS[0]: np.ascontiguousarray(obs["agentview_image"][::-1]),
            CAMS[1]: np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])}


def frames_np(seq) -> np.ndarray:
    return np.stack([np.stack([o[k] for o in seq]) for k in CAMS])


def cmd_session(a):
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    b = benchmark.get_benchmark_dict()[a.suite]()
    prompt = b.get_task(a.task).language
    env = OffScreenRenderEnv(bddl_file_name=b.get_task_bddl_file_path(a.task),
                             camera_heights=128, camera_widths=128)
    env.seed(a.seed)
    init_states = b.get_task_init_states(a.task)
    env.reset()
    env.set_init_state(init_states[a.episode % init_states.shape[0]])
    for _ in range(5):
        obs, _, _, _ = env.step([0.0] * 7)
    first_obs = extract_obs(obs)

    srv, S = upstream_server(Path(a.t5), prompt, a.threads)
    srv.infer(dict(reset=True, prompt=prompt))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"{a.suite} task {a.task} episode {a.episode}: {prompt!r}", flush=True)

    g = torch.Generator().manual_seed(a.noise_seed)
    rid, first, done = 0, True, False
    for c in range(a.chunks):
        ln = torch.randn(1, 48, 4, 8, 16, generator=g, dtype=torch.bfloat16)
        an = torch.randn(1, 30, 4, 4, 1, generator=g, dtype=torch.bfloat16)
        st = srv.frame_st_id
        t0 = time.time()
        with torch.no_grad(), FixedNoise(torch, [ln, an]):
            action, video = srv._infer(dict(obs=first_obs), frame_st_id=st)
        ms = (time.time() - t0) * 1e3
        lat = srv.last_latent if st == 0 else None
        np.savez_compressed(out / f"req_{rid:03d}.npz", kind="predict", frame_st_id=st,
                            frames=frames_np([first_obs]) if st == 0 else np.zeros(0, np.uint8),
                            latent=lat[0].float().numpy() if lat is not None else np.zeros(0),
                            latent_noise=ln.float().numpy(), action_noise=an.float().numpy(),
                            out=np.asarray(action, np.float32), video=video.float().numpy(),
                            ms=ms, prompt=prompt)
        print(f"chunk {c}: predict {ms / 1e3:.1f} s", flush=True)
        rid += 1

        key = []
        for i in range(1 if first else 0, action.shape[1]):
            for j in range(action.shape[2]):
                obs, _, done, _ = env.step(action[:, i, j])
                if done:
                    break
                key.append(extract_obs(obs))
            if done:
                break
        first = False
        if done:
            print(f"episode done (success) after chunk {c}", flush=True)
            break
        st = srv.frame_st_id
        t0 = time.time()
        srv.last_latent = None
        srv.infer(dict(obs=key, compute_kv_cache=True, imagine=False, state=action))
        ms = (time.time() - t0) * 1e3
        np.savez_compressed(out / f"req_{rid:03d}.npz", kind="cache_update", frame_st_id=st,
                            frames=frames_np(key), latent=srv.last_latent[0].float().numpy(),
                            state=np.asarray(action, np.float32), ms=ms, prompt=prompt)
        print(f"chunk {c}: cache update of {len(key)} frames {ms / 1e3:.1f} s", flush=True)
        rid += 1
    env.close()


def cmd_probe(a):
    """The first transformer call of a recorded first-chunk predict (video step 0, CFG
    batch of 2, cache write undone), with every block's output and block 0's attn1 /
    attn2 / ffn outputs: OUT.npz for lingbot-hip's LINGBOT_DUMP layer comparison."""
    import torch
    z = np.load(a.req)
    assert str(z["kind"]) == "predict" and int(z["frame_st_id"]) == 0, a.req
    prompt = str(z["prompt"])
    srv, S = upstream_server(Path(a.t5), prompt, a.threads)
    srv._reset(prompt=prompt)
    cfg = srv.job_config
    srv.scheduler.set_timesteps(cfg.num_inference_steps)
    t = srv.scheduler.timesteps[0]
    lat = torch.from_numpy(z["latent_noise"]).to(srv.dtype)
    cond = torch.from_numpy(z["latent"])[None].to(srv.dtype)
    inp = srv._prepare_latent_input(lat, None, t, t, cond[:, :, 0:1], None, frame_st_id=0)
    rec = {}
    tr = srv.transformer
    hooks = [b.register_forward_hook(lambda m, i, o, n=n: rec.__setitem__(f"blk{n:02d}", o.float().numpy()))
             for n, b in enumerate(tr.blocks)]
    for name in ("attn1", "attn2", "ffn"):
        hooks.append(getattr(tr.blocks[0], name).register_forward_hook(
            lambda m, i, o, n=name: rec.__setitem__(f"b0_{n}", o.float().numpy())))
    at = tr.blocks[0].attn1

    def keep(name, use_input=False):
        def f(m, i, o):
            rec[name] = (i[0] if use_input else o).float().numpy()
        return f
    hooks += [at.to_q.register_forward_hook(keep("b0_n1", True)),
              at.to_q.register_forward_hook(keep("b0_q")),
              at.to_k.register_forward_hook(keep("b0_k")),
              at.to_v.register_forward_hook(keep("b0_v")),
              at.norm_q.register_forward_hook(keep("b0_qn")),
              at.norm_k.register_forward_hook(keep("b0_kn")),
              at.to_out[0].register_forward_hook(keep("b0_ao", True))]
    hooks.append(tr.patch_embedding_mlp.register_forward_hook(
        lambda m, i, o: rec.__setitem__("embed", o.float().numpy())))
    with torch.no_grad():
        out = tr(srv._repeat_input_for_cfg(inp["latent_res_lst"]), update_cache=0,
                 cache_name=srv.cache_name, action_mode=False)
    for h in hooks:
        h.remove()
    rec["out"] = out.float().numpy()
    np.savez(a.out, t=float(t), **rec)
    print(f"{a.out}: t {float(t):.3f}, {len(rec)} tensors", flush=True)


def cmd_replay(a):
    """A recorded first-chunk predict again (same noise and initial latent, the VAE skipped),
    e.g. with another thread count: the reference's own run-to-run floor. Writes OUT.npz
    with out [7, 4, 4] and video [1, 48, 4, 8, 16]."""
    import torch
    z = np.load(a.req)
    assert str(z["kind"]) == "predict" and int(z["frame_st_id"]) == 0, a.req
    prompt = str(z["prompt"])
    srv, S = upstream_server(Path(a.t5), prompt, a.threads)
    srv._reset(prompt=prompt)
    init = torch.from_numpy(z["latent"])[None].to(srv.dtype)
    srv._encode_obs = lambda obs: init
    draws = [torch.from_numpy(z["latent_noise"]).to(srv.dtype),
             torch.from_numpy(z["action_noise"]).to(srv.dtype)]
    t0 = time.time()
    with FixedNoise(torch, draws):
        act, lat = srv._infer(dict(obs=None), frame_st_id=0)
    np.savez(a.out, out=np.asarray(act, np.float32), video=lat.float().numpy())
    print(f"{a.out}: {a.threads} threads, {time.time() - t0:.1f} s", flush=True)


def cmd_vae_f32(a):
    """The upstream streaming VAE encoder in f32 on the sessions' frames: the yardstick for
    the VAE's bf16 rounding (how far the reference's own bf16 latents sit from f32). Each
    session (OUT of cmd_session) is one episode: a fresh stream, every request with frames
    encoded in order, as VA_Server._encode_obs. Writes OUT/vae_f32.npz keyed "<dir>/<req>"."""
    import torch
    import diffusers.utils  # noqa: F401  probes for flash_attn before the stubs exist
    for m in ("flash_attn_interface", "flash_attn"):
        mod = types.ModuleType(m)
        mod.__spec__ = importlib.machinery.ModuleSpec(m, None)
        mod.flash_attn_func = None
        sys.modules.setdefault(m, mod)
    sys.path.insert(0, str(UPSTREAM / "wan_va"))
    from modules.utils import WanVAEStreamingWrapper, load_vae
    torch.set_num_threads(a.threads)
    vae = load_vae(str(MODELS / "up" / "vae"), torch_dtype=torch.float32, torch_device="cpu")
    sw = WanVAEStreamingWrapper(vae)
    mean = torch.tensor(vae.config.latents_mean)
    inv_std = 1.0 / torch.tensor(vae.config.latents_std)
    out = {}
    for d in a.sessions:
        d = Path(d)
        sw.clear_cache()
        for f in sorted(d.glob("req_*.npz")):
            z = np.load(f)
            if z["frames"].size == 0:
                continue
            with torch.no_grad():
                x = torch.from_numpy(z["frames"]).float().permute(0, 4, 1, 2, 3)
                x = x / 255.0 * 2.0 - 1.0
                mu, _ = torch.chunk(sw.encode_chunk(x), 2, dim=1)
                mu = ((mu.float() - mean.view(1, -1, 1, 1, 1)) * inv_std.view(1, -1, 1, 1, 1))
                lat = torch.cat(mu.split(1, dim=0), dim=-1)[0].numpy()
            out[f"{d.name}/{f.name}"] = lat
            print(f"{d.name}/{f.name}: {lat.shape[1]} latent frames", flush=True)
    np.savez(Path(a.out) / "vae_f32.npz", **out)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("t5")
    t.add_argument("--prompt", action="append")
    t.add_argument("--out", required=True)
    s = sub.add_parser("session")
    s.add_argument("--suite", default="libero_10")
    s.add_argument("--task", type=int, default=0)
    s.add_argument("--episode", type=int, default=0)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--noise-seed", type=int, default=0)
    s.add_argument("--chunks", type=int, default=3)
    s.add_argument("--threads", type=int, default=16)
    s.add_argument("--t5", required=True)
    s.add_argument("--out", required=True)
    p = sub.add_parser("probe")
    p.add_argument("--req", required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--t5", required=True)
    p.add_argument("--out", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--req", required=True)
    r.add_argument("--threads", type=int, default=16)
    r.add_argument("--t5", required=True)
    r.add_argument("--out", required=True)
    v = sub.add_parser("vae_f32")
    v.add_argument("sessions", nargs="+")
    v.add_argument("--threads", type=int, default=16)
    v.add_argument("--out", required=True)
    a = ap.parse_args()
    {"t5": cmd_t5, "session": cmd_session, "probe": cmd_probe, "replay": cmd_replay,
     "vae_f32": cmd_vae_f32}[a.cmd](a)


if __name__ == "__main__":
    main()
