#!/usr/bin/env python3
"""LingBot-VLA-V2's own PyTorch model on CPU, as the numeric reference.

vla.cpp and Embodied.cpp have no LingBot-VLA-V2 engine, so the oracle is the
upstream code (Robbyant/lingbot-vla-v2, Apache-2.0) run as deployed:

  - the RoboTwin training config (configs/vla/robotwin/robotwin.yaml) builds
    the model config, as deploy/lingbot_vla_v2_policy.py's load_vla does;
  - the weights are loaded shard by shard into a bf16 model, the precision
    the deployment server runs (``.to(torch.bfloat16)``), so the 25 GB fp32
    checkpoint never sits in RAM twice;
  - the observation goes through the server's own ``_prepare_model_input``
    (resize, Qwen image processor, normalisation, prompt template) and the
    denoising loop is FlowMatchingV2.sample_actions with an explicit noise
    tensor (the server draws it on the GPU);
  - the output is unapplied by the feature transform exactly as the server
    does, so ref_actions is what a robot would receive.

CPU deviations from the GPU deployment, all numerically equivalent:
  - attention_implementation 'eager' (the server's own choice) and
    vit_attn_implementation 'sdpa' (flash-attn is GPU-only);
  - the routed experts run as a plain-torch sum over the selected experts
    (the fused group-GEMM kernel is GPU-only); the checkpoint layout is kept;
  - the import-time group-GEMM / triton modules are stubbed (they are only
    used by the fused MoE path);
  - the flash-attention dispatch check is bypassed while the model is built
    (upstream's hard-coded flash_attention_2 config; the eager path is used).

An input set is a directory:

  image0.rgb .. image2.rgb   256 x 256 x 3 uint8: cam_high, cam_left_wrist,
                             cam_right_wrist, as the model consumes them
  instruction.txt            the task text (the prompt, chat-templated)
  state_raw.f32              14 joint values (arm 6+1, arm 6+1: the RoboTwin
                             joint vector the client sends)
  state.f32                  55 floats: the normalised, zero-padded state
  noise.f32                  50 x 55 floats: the initial x of the Euler loop
  tokens.i32                 prompt ids (padded to tokenizer_max_length)
  lang_mask.u8               prompt mask, 1 where a token is real
  image_grid_thw.i32         n x 3: the Qwen grid of each view
  ref_norm.f32               50 x 55: the normalised action chunk (model space)
  ref_actions.f32            50 x 14: unapplied (robot space) actions

Run with the venv holding torch 2.8 + transformers 4.57.1 (.cache/xr1/ref-venv,
plus the LingBot dependencies: einops, pydantic, psutil, msgpack, torchdata,
datasets 3.6.0, lerobot).

  gen SET_DIR [--images A B C] [--instruction TEXT] [--seed N]
      build one input set (from images or synthetic ones) and write the
      reference outputs
  gen-many OUT --images-dir DIR [--n 8]
      the gate's input sets, one model load (see cmd_gen_many)
  run SET_DIR
      re-run the reference on an existing set (for the bitwise and timing checks)
  rerun-f32 SET_DIR...
      ref32_*: the action expert in fp32, the reference's own bf16 noise floor
  noise-draw SET_DIR...
      refn1_actions.f32: the same inputs with another initial noise
  time SET_DIR [--reps 3] [--threads N]
      latency of sample_actions in bf16 (the ledger's CPU column)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import yaml

UPSTREAM = Path(os.environ.get(
    "LINGBOT_VLA2_SRC", "/home/amd/Repo/vla-hip.c/.cache/lingbot-vla2-src"))
CKPT = Path(os.environ.get("LINGBOT_VLA2_CKPT", "/home/amd/HF-MODELS/lingbot-vla-v2"))
QWEN = Path(os.environ.get("LINGBOT_QWEN3VL", "/home/amd/HF-MODELS/qwen3-vl-4b-instruct"))
TRAIN_CFG = "configs/vla/robotwin/robotwin.yaml"
ROBOT_CFG = "configs/robot_configs/robotwin.yaml"
NORM_STATS = "assets/norm_stats/robotwin.json"
CAMERAS = ["observation.images.cam_high", "observation.images.cam_left_wrist",
           "observation.images.cam_right_wrist"]
SIDE = 256
JOINTS = 14
CHUNK = 50


def _stub(name: str, **attrs) -> None:
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    sys.modules[name] = m


def install_cpu_shims() -> None:
    """Import-time stubs for the GPU-only ops (see the module docstring)."""
    def _gpu_only(*_a, **_k):
        raise RuntimeError("fused MoE (group GEMM) is GPU-only; use moe_implementation=eager")
    _stub("lingbotvla.ops", __path__=[])
    _stub("lingbotvla.ops.robby_moe", robby_moe_forward=None)
    _stub("lingbotvla.ops.triton_moe_loss", triton_sequence_wise_balance_loss=None)
    _stub("lingbotvla.ops.fused_moe", fused_moe_forward=_gpu_only)


def _cpu_fused_experts(self, module, num_experts, routing_weights, selected_experts, hidden_states):
    """Routed experts on CPU: sum_k w[t,k] * down_e(silu(gate_e x) * up_e x), e = sel[t,k].

    Same contract as lingbotvla.ops.fused_moe.fused_moe_forward (GPU group GEMM):
    the products are computed in the model dtype, the weighted sum in fp32.
    """
    import torch.nn.functional as F
    out = torch.zeros(hidden_states.shape, dtype=torch.float32, device=hidden_states.device)
    for e in range(num_experts):
        tok, slot = (selected_experts == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        x = hidden_states[tok]
        h = F.silu(x @ self.gate_proj[e].t()) * (x @ self.up_proj[e].t())
        y = h @ self.down_proj[e].t()
        w = routing_weights[tok, slot].float().unsqueeze(-1)
        out.index_add_(0, tok, y.float() * w)
    return out.to(hidden_states.dtype)


def load_policy(dtype: torch.dtype):
    """Build the server the way deploy/lingbot_vla_v2_policy.py does, on CPU."""
    sys.path.insert(0, str(UPSTREAM))
    install_cpu_shims()
    os.environ.setdefault("QWEN3VL_PATH", str(QWEN))
    from lingbotvla.models.vla.lingbot_vla.configuration_lingbot_vla import LingbotVLAV2Config
    from lingbotvla.models.vla.lingbot_vla.qwen3vl_in_vla import apply_lingbot_qwen3_vl_patch
    from lingbotvla.data.vla_data.utils import FeatureTransform
    from lingbotvla.models import build_processor
    from transformers import AutoConfig
    from safetensors import safe_open
    import deploy.lingbot_vla_v2_policy as dep

    train = yaml.safe_load((UPSTREAM / TRAIN_CFG).read_text())
    model_cfg = dict(train["model"])
    model_cfg.update(train["train"])
    config = LingbotVLAV2Config(**model_cfg)
    for k, v in model_cfg.items():
        if not hasattr(config, k):
            setattr(config, k, v)
    config.attention_implementation = "eager"
    config.vit_attn_implementation = "sdpa"
    # the checkpoint stores the routed experts as fused [E, I, H] tensors, so the
    # model is built with the fused layout; only the forward is replaced on CPU
    config.moe_implementation = "fused"
    config._moe_implementation = "fused"
    config.tokenizer_path = str(QWEN)
    config.use_cache = True

    apply_lingbot_qwen3_vl_patch()
    from lingbotvla.models.vla.lingbot_vla import qwen2_action_expert as qae
    qae.Qwen2FusedExperts.forward = _cpu_fused_experts
    server = object.__new__(dep.LingbotVLAv2Server)
    server.config = config
    server.use_bf16 = dtype == torch.bfloat16
    qwen_cfg = AutoConfig.from_pretrained(str(QWEN))
    server.merge_qwen_config(qwen_cfg)
    config = server.config

    processor = build_processor(str(QWEN))
    # Upstream hard-codes flash_attention_2 on the Qwen text and expert configs
    # (QwenvlWithExpertV2Model.__init__). Those HF attention modules are never
    # called: the joint attention is upstream's eager path. Let construction
    # pass the dispatch check without flash-attn, then restore it.
    import transformers.modeling_utils as hf_mu
    orig_check = hf_mu.PreTrainedModel._check_and_adjust_attn_implementation

    def _check_no_fa2(self, attn_implementation, *a, **k):
        if attn_implementation == "flash_attention_2":
            attn_implementation = "sdpa"
        return orig_check(self, attn_implementation, *a, **k)

    hf_mu.PreTrainedModel._check_and_adjust_attn_implementation = _check_no_fa2
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        vla = dep.LingBotVlaV2InferencePolicy(config, eval=True)
    finally:
        torch.set_default_dtype(old)
        hf_mu.PreTrainedModel._check_and_adjust_attn_implementation = orig_check

    keys_seen = set()
    for shard in sorted(CKPT.glob("*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        keys_seen |= set(sd)
        result = vla.load_state_dict(sd, strict=False)
        assert not result.unexpected_keys, result.unexpected_keys[:5]
        del sd
    own = {k for k, _ in vla.named_parameters()} | {k for k, _ in vla.named_buffers()}
    # non-persistent buffers (MoE routing counters) are not stored in the checkpoint
    for mod_name, mod in vla.named_modules():
        for b in getattr(mod, "_non_persistent_buffers_set", ()):
            own.discard(f"{mod_name}.{b}" if mod_name else b)
    missing = sorted(k for k in own if k not in keys_seen)
    # training-only heads are in the checkpoint but never used by sample_actions
    missing = [k for k in missing if "align_head" not in k]
    assert not missing, f"missing checkpoint keys: {missing[:5]}"
    vla = vla.to(dtype).eval()
    vla.model._use_compile_predict_velocity = False
    vla.model._compiled_predict_velocity = None

    server.vla = vla
    server.config = config
    # the training loader reads these as literal strings ("{'arm.position': 14}")
    for key in ("joints", "norm_type"):
        train["data"][key] = [str(x) if isinstance(x, dict) else x for x in train["data"][key]]
    server.data_config = types.SimpleNamespace(**train["data"])
    server.robot_norm_path = str(UPSTREAM / NORM_STATS)
    server.feature_transform = FeatureTransform(
        str(UPSTREAM / ROBOT_CFG), server.data_config, config, processor,
        chunk_size=config.chunk_size, norm_stats_path=server.robot_norm_path)
    vla.feature_transform = server.feature_transform
    server.vla = vla
    server.processor = processor
    server.action_key = server.feature_transform.org_features["actions"]
    return server


def read_images(paths: list[str] | None, seed: int) -> np.ndarray:
    from PIL import Image
    if paths:
        out = []
        for p in paths:
            im = Image.open(p).convert("RGB").resize((SIDE, SIDE), Image.BILINEAR)
            out.append(np.asarray(im, dtype=np.uint8))
        return np.stack(out)
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(3, SIDE, SIDE, 3), dtype=np.uint8)


# RoboTwin raw joint vector: arm L 0..5, gripper L 6, arm R 7..12, gripper R 13
# (configs/robot_configs/robotwin.yaml). The norm stats are per model key:
# arm = raw [0..5, 7..12] (12 dims), effector = raw [6, 13] (2 dims).
_RAW_TO_ARM = [i for i in range(14) if i not in (6, 13)]
_RAW_TO_EFF = [6, 13]


def random_state(server, seed: int) -> np.ndarray:
    """A raw joint vector inside the q01..q99 bounds of the norm stats."""
    import json
    ns = json.loads(Path(server.robot_norm_path).read_text())["norm_stats"]
    arm = ns["observation.state.arm.position"]
    eff = ns["observation.state.effector.position"]
    lo = np.zeros(JOINTS, dtype=np.float32)
    hi = np.zeros(JOINTS, dtype=np.float32)
    lo[_RAW_TO_ARM] = np.asarray(arm["q01"], dtype=np.float32)
    hi[_RAW_TO_ARM] = np.asarray(arm["q99"], dtype=np.float32)
    lo[_RAW_TO_EFF] = np.asarray(eff["q01"], dtype=np.float32)
    hi[_RAW_TO_EFF] = np.asarray(eff["q99"], dtype=np.float32)
    rng = np.random.default_rng(seed + 1000)
    return (lo + (hi - lo) * rng.random(JOINTS, dtype=np.float32)).astype(np.float32)


def write(path: Path, arr) -> None:
    np.asarray(arr).tofile(path)


def predict(server, set_dir: Path, instruction: str, state_raw: np.ndarray,
            images: np.ndarray, noise: np.ndarray, suffix_dtype=None) -> dict:
    vla = server.vla
    observation = {
        CAMERAS[0]: torch.from_numpy(images[0].copy()),
        CAMERAS[1]: torch.from_numpy(images[1].copy()),
        CAMERAS[2]: torch.from_numpy(images[2].copy()),
        "observation.state": torch.from_numpy(state_raw.copy()),
        "task": instruction,
    }
    obs = server._prepare_model_input(observation)
    dtype = torch.bfloat16 if server.use_bf16 else torch.float32
    images_t = obs["images"].to(dtype=dtype).unsqueeze(0)
    img_masks = obs["img_masks"].unsqueeze(0)
    lang_tokens = obs["lang_tokens"].unsqueeze(0)
    lang_masks = obs["lang_masks"].unsqueeze(0)
    # the flow (state, noise, t, Euler) runs in the state's dtype
    sdt = suffix_dtype or dtype
    state = obs["state"].unsqueeze(0).to(dtype=sdt)
    grid = obs["image_grid_thw"]
    noise_t = torch.from_numpy(noise.reshape(1, CHUNK, -1).copy()).to(dtype=sdt)

    t0 = time.time()
    with torch.inference_mode():
        x = vla.model.sample_actions(
            images_t, img_masks, lang_tokens, lang_masks, state,
            noise=noise_t, image_grid_thw=grid)
    dt = time.time() - t0

    norm = x.squeeze(0).float().cpu()
    # the server's _unapply_batched_actions, for one sample
    single = dict(obs)
    single["actions"] = norm
    if server.use_bf16 and "state" in single:
        single["state"] = single["state"].to(dtype=torch.float32)
    data = server.feature_transform.unapply(single)
    act = data[server.action_key[0]]
    act = act.float().cpu().numpy() if isinstance(act, torch.Tensor) else np.asarray(act, np.float32)
    return {
        "norm": norm.numpy(),
        "actions": act,
        "tokens": lang_tokens.squeeze(0).numpy().astype(np.int32),
        "lang_mask": lang_masks.squeeze(0).numpy().astype(np.uint8),
        "state": state.squeeze(0).float().numpy(),
        "grid": grid.numpy().astype(np.int32),
        "seconds": dt,
    }


TASKS = [
    "Place the bottle on the table.",
    "Stack the red block on top of the green block.",
    "Open the drawer.",
    "Hand over the cup from the left arm to the right arm.",
    "Pick up the bowl and put it on the plate.",
    "Press the button.",
    "Move the toy into the box.",
    "Shake the bottle with both hands.",
]


def write_set(server, set_dir: Path, images: np.ndarray, instruction: str, seed: int) -> None:
    set_dir.mkdir(parents=True, exist_ok=True)
    state_raw = random_state(server, seed)
    rng = np.random.default_rng(seed + 7)
    noise = rng.standard_normal((CHUNK, server.config.max_action_dim)).astype(np.float32)
    for i in range(3):
        write(set_dir / f"image{i}.rgb", images[i])
    (set_dir / "instruction.txt").write_text(instruction)
    write(set_dir / "state_raw.f32", state_raw.astype(np.float32))
    write(set_dir / "noise.f32", noise)
    out = predict(server, set_dir, instruction, state_raw, images, noise)
    write(set_dir / "state.f32", out["state"])
    write(set_dir / "tokens.i32", out["tokens"])
    write(set_dir / "lang_mask.u8", out["lang_mask"])
    write(set_dir / "image_grid_thw.i32", out["grid"])
    write(set_dir / "ref_norm.f32", out["norm"])
    write(set_dir / "ref_actions.f32", out["actions"])
    print(f"{set_dir}: tokens {int(out['lang_mask'].sum())}/{out['tokens'].size}, "
          f"grid {out['grid'].tolist()}, predict {out['seconds']:.2f} s", flush=True)


def cmd_gen(args) -> None:
    server = load_policy(torch.bfloat16)
    images = read_images(args.images, args.seed)
    write_set(server, Path(args.set_dir), images, args.instruction, args.seed)


def cmd_gen_many(args) -> None:
    """The gate's input sets: real photos (3 views per set, a sliding window
    over the pool), a state inside the q01..q99 bounds, a RoboTwin task text,
    and a seeded initial noise, all from one model load."""
    server = load_policy(torch.bfloat16)
    pool = sorted(Path(args.images_dir).glob("img*.jpg"))
    assert len(pool) >= 3, f"no photos in {args.images_dir}"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for k in range(args.n):
        paths = [str(pool[(k + j) % len(pool)]) for j in range(3)]
        images = read_images(paths, k)
        write_set(server, out / f"set{k:02d}", images, TASKS[k % len(TASKS)], k)
    (out / "manifest.txt").write_text(
        "\n".join(f"set{k:02d} {TASKS[k % len(TASKS)]}" for k in range(args.n)) + "\n")


def cmd_run(args) -> None:
    server = load_policy(torch.bfloat16)
    set_dir = Path(args.set_dir)
    images = np.stack([np.fromfile(set_dir / f"image{i}.rgb", np.uint8).reshape(SIDE, SIDE, 3)
                       for i in range(3)])
    state_raw = np.fromfile(set_dir / "state_raw.f32", np.float32)
    noise = np.fromfile(set_dir / "noise.f32", np.float32).reshape(CHUNK, -1)
    instruction = (set_dir / "instruction.txt").read_text()
    out = predict(server, set_dir, instruction, state_raw, images, noise)
    print(f"predict {out['seconds']:.2f} s")
    write(set_dir / "ref_norm.f32", out["norm"])
    write(set_dir / "ref_actions.f32", out["actions"])


def expert_to_f32(server) -> None:
    """The action expert and the action heads in fp32 (the VLM and vision stay
    bf16): a higher-precision suffix to measure how far bf16 rounding alone
    moves the actions."""
    fm = server.vla.model
    fm.qwenvl_with_expert.qwen_expert.float()
    for name in ("state_proj", "action_in_proj", "action_out_proj", "action_time_mlp_in",
                 "action_time_mlp_out"):
        getattr(fm, name).float()


def cmd_rerun_f32(args) -> None:
    """ref32_norm.f32 / ref32_actions.f32 next to each set's bf16 reference."""
    server = load_policy(torch.bfloat16)
    expert_to_f32(server)
    for d in args.set_dirs:
        set_dir = Path(d)
        images = np.stack([np.fromfile(set_dir / f"image{i}.rgb", np.uint8).reshape(SIDE, SIDE, 3)
                           for i in range(3)])
        state_raw = np.fromfile(set_dir / "state_raw.f32", np.float32)
        noise = np.fromfile(set_dir / "noise.f32", np.float32).reshape(CHUNK, -1)
        instruction = (set_dir / "instruction.txt").read_text()
        out = predict(server, set_dir, instruction, state_raw, images, noise,
                      suffix_dtype=torch.float32)
        write(set_dir / "ref32_norm.f32", out["norm"])
        write(set_dir / "ref32_actions.f32", out["actions"])
        print(f"{set_dir}: fp32 expert, predict {out['seconds']:.2f} s", flush=True)


def _read_set(set_dir: Path):
    images = np.stack([np.fromfile(set_dir / f"image{i}.rgb", np.uint8).reshape(SIDE, SIDE, 3)
                       for i in range(3)])
    state_raw = np.fromfile(set_dir / "state_raw.f32", np.float32)
    noise = np.fromfile(set_dir / "noise.f32", np.float32).reshape(CHUNK, -1)
    return images, state_raw, noise, (set_dir / "instruction.txt").read_text()


def cmd_time(args) -> None:
    """sample_actions alone (the processor excluded), bf16 as deployed: one
    warmup, then the median of --reps calls."""
    server = load_policy(torch.bfloat16)
    set_dir = Path(args.set_dir)
    images, state_raw, noise, instruction = _read_set(set_dir)
    predict(server, set_dir, instruction, state_raw, images, noise)
    secs = sorted(predict(server, set_dir, instruction, state_raw, images, noise)["seconds"]
                  for _ in range(args.reps))
    print(f"{set_dir}: bf16 sample_actions, {torch.get_num_threads()} threads, "
          f"median {1e3 * secs[len(secs) // 2]:.1f} ms of {[round(1e3 * s, 1) for s in secs]}")


def cmd_noise_draw(args) -> None:
    """refn1_actions.f32: the bf16 reference on the same inputs with another
    initial noise (seeded 1000 + set index), how far a noise draw moves the
    actions."""
    server = load_policy(torch.bfloat16)
    for k, d in enumerate(args.set_dirs):
        set_dir = Path(d)
        images, state_raw, noise, instruction = _read_set(set_dir)
        noise1 = np.random.default_rng(1000 + k).standard_normal(noise.shape).astype(np.float32)
        out = predict(server, set_dir, instruction, state_raw, images, noise1)
        write(set_dir / "refn1_actions.f32", out["actions"])
        print(f"{set_dir}: noise draw 1, predict {out['seconds']:.2f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("set_dir")
    g.add_argument("--images", nargs=3, default=None)
    g.add_argument("--instruction", default="Place the bottle on the table.")
    g.add_argument("--seed", type=int, default=0)
    g.set_defaults(fn=cmd_gen)
    gm = sub.add_parser("gen-many")
    gm.add_argument("out")
    gm.add_argument("--images-dir", required=True)
    gm.add_argument("--n", type=int, default=8)
    gm.set_defaults(fn=cmd_gen_many)
    r = sub.add_parser("run")
    r.add_argument("set_dir")
    r.set_defaults(fn=cmd_run)
    rf = sub.add_parser("rerun-f32")
    rf.add_argument("set_dirs", nargs="+")
    rf.set_defaults(fn=cmd_rerun_f32)
    tm = sub.add_parser("time")
    tm.add_argument("set_dir")
    tm.add_argument("--reps", type=int, default=3)
    tm.add_argument("--threads", type=int, default=0)
    tm.set_defaults(fn=cmd_time)
    nd = sub.add_parser("noise-draw")
    nd.add_argument("set_dirs", nargs="+")
    nd.set_defaults(fn=cmd_noise_draw)
    args = ap.parse_args()
    torch.set_num_threads(getattr(args, "threads", 0) or os.cpu_count() or 1)
    args.fn(args)


if __name__ == "__main__":
    main()
