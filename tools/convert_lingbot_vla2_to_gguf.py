#!/usr/bin/env python3
"""Convert a LingBot-VLA-V2 checkpoint to the GGUF pair vla-hip loads.

Its structure follows Embodied.cpp's scripts/convert_xr0_to_gguf.py (Apache
License 2.0, https://github.com/SEU-PAISys/Embodied.cpp), modified; see NOTICE.

Neither vla.cpp nor Embodied.cpp has LingBot-VLA-V2 (Embodied.cpp's converter
covers LingBot-VA only), so this follows tools/convert_xr1_to_gguf.py: a text
GGUF under arch ``lingbot_vla_v2`` with our own keys, plus the vision tower as
llama.cpp's own mmproj, driven through a temporary "HF view" of the checkpoint.

  lingbot-vla2-mmproj.gguf  Qwen3-VL vision tower (llama.cpp's Qwen3VLVisionModel)
  lingbot-vla2.gguf         VLM text backbone, MoE action expert, action heads,
                            dual-query tokens and norm statistics, ``lingbot_vla_v2.*``
                            keys and ``vlm.*`` / ``expert.*`` / ``action.*`` /
                            ``query.*`` tensors, loaded by src/lingbot_vla2.c

What the checkpoint holds (upstream modeling_lingbot_vla_v2.py, RoboTwin config):

  - the expert and the VLM share one attention: every layer's q/k/v come from
    the two streams, RoPE is the VLM's interleaved m-RoPE (theta 5e6) for both;
  - the expert is 36 layers, width 768, 32 q / 8 kv heads of 128, with an
    adaRMS norm (gamma / beta from the time embedding) at the input and at the
    post-attention norm, and a sigmoid-routed MoE in every layer (32 experts,
    top 4, expert width 512, shared expert 704, routed scale 4.0). The routed
    experts are stored fused: ``experts.gate_proj [E, I, H]``;
  - the query tokens (8 each) are means over groups of 32 rows of four learned
    tables, with two shared projections (current and future).

Training-only parts are left out: the depth / DINO alignment heads
(``*_align_head``), and the teacher checkpoints in depth/ and dino_video/.

Precision: every float weight is BF16 as the deployed server holds it
(``.to(torch.bfloat16)``), norms, biases and the router bias are F32 (exact
widening of the same BF16 values). The router and the action heads stay BF16.

Usage (a python with torch, safetensors, gguf and llama.cpp's converter deps):

  python tools/convert_lingbot_vla2_to_gguf.py \\
      --checkpoint /home/amd/HF-MODELS/lingbot-vla-v2 \\
      --tokenizer /home/amd/HF-MODELS/qwen3-vl-4b-instruct \\
      --upstream /home/amd/Repo/vla-hip.c/.cache/lingbot-vla2-src \\
      --output outputs/lingbot-vla2/lingbot-vla2.gguf \\
      --mmproj outputs/lingbot-vla2/lingbot-vla2-mmproj.gguf
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

import gguf

ARCH = "lingbot_vla_v2"
MODEL = "model"
VLM = f"{MODEL}.qwenvl_with_expert.qwenvl.model.language_model"
VIS = f"{MODEL}.qwenvl_with_expert.qwenvl.model.visual"
EXP = f"{MODEL}.qwenvl_with_expert.qwen_expert.model"
VIS_RENAMED = "model.visual."
JOINT_SLOTS = {"arm": 14, "end": 14, "effector": 2}
STATE_DIM = 55
ACTION_DIM = 55
CHUNK = 50


def _bf16(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).cpu().numpy()


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float32).contiguous().cpu().numpy()


class Checkpoint:
    def __init__(self, ckpt: Path):
        self.ckpt = ckpt
        self.map = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        self.open: dict[str, object] = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.map[name]
        if f not in self.open:
            self.open[f] = safe_open(str(self.ckpt / f), framework="pt", device="cpu")
        return self.open[f].get_tensor(name)

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self.get(name).shape)


def add(w: gguf.GGUFWriter, name: str, arr: np.ndarray, kind: str) -> None:
    if kind == "bf16":
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.BF16)
    elif kind == "f32":
        w.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
    else:
        raise ValueError(kind)


def expect(ck: Checkpoint, name: str, shape: tuple[int, ...]) -> torch.Tensor:
    got = ck.shape(name)
    if got != shape:
        raise SystemExit(f"{name}: shape {got}, expected {shape}")
    return ck.get(name)


MMPROJ_DRIVER = '''
import sys
sys.path.insert(0, {llama_cpp!r})
import convert_hf_to_gguf as ch


@ch.ModelBase.register("LingbotVlaV2Policy")
class LingbotVlaV2VisionModel(ch.Qwen3VLVisionModel):
    """Qwen3-VL vision tower inside LingBot-VLA-V2 (model.qwenvl_with_expert.qwenvl.model.visual.*)."""

    def modify_tensors(self, data_torch, name, bid):
        prefix = "model.qwenvl_with_expert.qwenvl.model.visual."
        if not name.startswith(prefix):
            return ()
        name = "model.visual." + name[len(prefix):]
        return super().modify_tensors(data_torch, name, bid)


sys.argv = [sys.argv[0]] + {argv!r}
ch.main()
'''


def build_mmproj(ckpt: Path, tokenizer: Path, out: Path, llama_cpp: Path, outtype: str) -> None:
    converter = llama_cpp / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise SystemExit(f"llama.cpp converter not found at {converter}")
    with tempfile.TemporaryDirectory(prefix="lingbot-vla2-hf-view-") as tmp:
        view = Path(tmp) / "view"
        view.mkdir()
        # the Qwen3-VL vision config of the base VLM, under the LingBot architecture name
        cfg = json.loads((tokenizer / "config.json").read_text())
        cfg["architectures"] = ["LingbotVlaV2Policy"]
        (view / "config.json").write_text(json.dumps(cfg, indent=2))
        for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
            src = ckpt / name if (ckpt / name).exists() else tokenizer / name
            if src.exists():
                (view / name).write_bytes(src.read_bytes())
        (view / "model.safetensors.index.json").write_bytes((ckpt / "model.safetensors.index.json").read_bytes())
        for fname in sorted(set(json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"].values())):
            try:
                os.link(ckpt / fname, view / fname)
            except OSError:
                import shutil
                shutil.copy2(ckpt / fname, view / fname)
        out = out.resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        argv = [str(view), "--mmproj", "--outtype", outtype, "--outfile", str(out)]
        driver = Path(tmp) / "driver.py"
        driver.write_text(MMPROJ_DRIVER.format(llama_cpp=str(llama_cpp), argv=argv))
        subprocess.run([sys.executable, str(driver)], check=True, cwd=str(llama_cpp))


def norm_stats(upstream: Path) -> dict:
    ns = json.loads((upstream / "assets/norm_stats/robotwin.json").read_text())["norm_stats"]
    return ns


def write_text(ck: Path, tokenizer: Path, upstream: Path, out: Path) -> None:
    qcfg = json.loads((tokenizer / "config.json").read_text())
    text, vis = qcfg["text_config"], qcfg["vision_config"]
    train = (upstream / "configs/vla/robotwin/robotwin.yaml").read_text()
    assert "token_num_experts: 32" in train and "token_top_k: 4" in train, "MoE settings changed"
    n_layers, H = text["num_hidden_layers"], text["hidden_size"]
    E, EH, EI, SI = 32, 768, 512, 704
    NQ, NKV, HD = 32, 8, 128
    QD = 256   # rows per learned query table (num_backbone_tokens)
    ns = norm_stats(upstream)

    assert tuple(ck.shape(f"{VLM}.embed_tokens.weight")) == (text["vocab_size"], H)
    assert ck.shape(f"{VLM}.layers.{n_layers - 1}.mlp.down_proj.weight") == (H, text["intermediate_size"])
    assert f"{EXP}.layers.{n_layers}.input_layernorm.weight" not in ck.map
    assert f"{EXP}.layers.{n_layers - 1}.mlp.gate.weight" in ck.map

    w = gguf.GGUFWriter(str(out), arch=ARCH)
    w.add_string(f"{ARCH}.architecture", ARCH)

    def u32(k, v):
        w.add_uint32(f"{ARCH}.{k}", int(v))

    def f32(k, v):
        w.add_float32(f"{ARCH}.{k}", float(v))

    def arr(k, v):
        w.add_array(f"{ARCH}.{k}", [float(x) for x in v])

    u32("vlm.hidden", H)
    u32("vlm.intermediate", text["intermediate_size"])
    u32("vlm.n_layers", n_layers)
    u32("vlm.n_q_heads", text["num_attention_heads"])
    u32("vlm.n_kv_heads", text["num_key_value_heads"])
    u32("vlm.head_dim", text["head_dim"])
    u32("vlm.vocab_size", text["vocab_size"])
    f32("vlm.rms_norm_eps", text["rms_norm_eps"])
    f32("vlm.rope_theta", text["rope_theta"])
    arr("vlm.mrope_sections", text["rope_scaling"]["mrope_section"])
    u32("vlm.image_token_id", qcfg["image_token_id"])
    u32("vlm.vision_start_token_id", qcfg["vision_start_token_id"])
    u32("vlm.vision_end_token_id", qcfg["vision_end_token_id"])
    u32("vlm.spatial_merge", vis["spatial_merge_size"])
    u32("vlm.patch_size", vis["patch_size"])
    u32("vlm.vision_out", vis["out_hidden_size"])

    # expert and action head
    u32("expert.hidden", EH)
    u32("expert.n_layers", n_layers)
    u32("expert.n_q_heads", NQ)
    u32("expert.n_kv_heads", NKV)
    u32("expert.head_dim", HD)
    f32("expert.rms_norm_eps", 1e-6)
    u32("expert.adanorm_time", 1)
    u32("expert.final_norm_adanorm", 0)
    u32("expert.moe_experts", E)
    u32("expert.moe_top_k", 4)
    u32("expert.moe_intermediate", EI)
    u32("expert.moe_shared_intermediate", SI)
    u32("expert.moe_norm_topk_prob", 1)
    u32("expert.moe_shared_gate", 0)
    f32("expert.routed_scaling_factor", 4.0)
    u32("expert.router_sigmoid", 1)
    u32("expert.moe_every_layer", 1)
    u32("action.chunk", CHUNK)
    u32("action.max_dim", ACTION_DIM)
    u32("action.max_state_dim", STATE_DIM)
    u32("action.num_steps", 10)
    u32("action.num_images", 3)
    u32("action.image_side", 256)
    u32("action.tokenizer_max_length", 72)
    u32("action.num_query_tokens", 8)
    u32("query.rows", QD)
    arr("action.joint_slots", [JOINT_SLOTS["arm"], JOINT_SLOTS["end"], JOINT_SLOTS["effector"]])
    f32("action.time_min_period", 4e-3)
    f32("action.time_max_period", 4.0)

    # norm statistics (bounds_99_woclip): q01 / q99 per model key, in the layout
    # the feature transform concatenates them (arm 12 dims, effector 2 dims)
    for key, short in (("observation.state.arm.position", "state.arm"),
                       ("observation.state.effector.position", "state.effector"),
                       ("action.arm.position", "action.arm"),
                       ("action.effector.position", "action.effector")):
        arr(f"norm.{short}.q01", ns[key]["q01"])
        arr(f"norm.{short}.q99", ns[key]["q99"])

    # VLM text backbone
    add(w, "vlm.embed.weight", _bf16(ck.get(f"{VLM}.embed_tokens.weight")), "bf16")
    for i in range(n_layers):
        p = f"{VLM}.layers.{i}"
        e = f"{EXP}.layers.{i}"
        for dst, src, kind in (
            ("attn_norm", f"{p}.input_layernorm.weight", "f32"),
            ("attn_q", f"{p}.self_attn.q_proj.weight", "bf16"),
            ("attn_k", f"{p}.self_attn.k_proj.weight", "bf16"),
            ("attn_v", f"{p}.self_attn.v_proj.weight", "bf16"),
            ("attn_o", f"{p}.self_attn.o_proj.weight", "bf16"),
            ("attn_q_norm", f"{p}.self_attn.q_norm.weight", "f32"),
            ("attn_k_norm", f"{p}.self_attn.k_norm.weight", "f32"),
            ("ffn_norm", f"{p}.post_attention_layernorm.weight", "f32"),
            ("ffn_gate", f"{p}.mlp.gate_proj.weight", "bf16"),
            ("ffn_up", f"{p}.mlp.up_proj.weight", "bf16"),
            ("ffn_down", f"{p}.mlp.down_proj.weight", "bf16"),
        ):
            t = ck.get(src)
            add(w, f"vlm.blk.{i}.{dst}.weight", _f32(t) if kind == "f32" else _bf16(t), kind)

        # expert: adaRMS norms (weight F32, gamma / beta Linear(768, 768) BF16)
        for dst, src in (("attn_norm", "input_layernorm"), ("ffn_norm", "post_attention_layernorm")):
            add(w, f"expert.blk.{i}.{dst}.weight", _f32(ck.get(f"{e}.{src}.weight")), "f32")
            for lin in ("gamma", "beta"):
                add(w, f"expert.blk.{i}.{dst}.{lin}.weight", _bf16(ck.get(f"{e}.{src}.{lin}.weight")), "bf16")
                add(w, f"expert.blk.{i}.{dst}.{lin}.bias", _f32(ck.get(f"{e}.{src}.{lin}.bias")), "f32")
        for dst, src, kind in (
            ("attn_q", "self_attn.q_proj", "bf16"), ("attn_k", "self_attn.k_proj", "bf16"),
            ("attn_v", "self_attn.v_proj", "bf16"), ("attn_o", "self_attn.o_proj", "bf16"),
        ):
            t = ck.get(f"{e}.{src}.weight")
            add(w, f"expert.blk.{i}.{dst}.weight", _bf16(t), kind)
            if f"{e}.{src}.bias" in ck.map:
                add(w, f"expert.blk.{i}.{dst}.bias", _f32(ck.get(f"{e}.{src}.bias")), "f32")
        # MoE: router (BF16 weight, F32 correction bias), fused routed experts, shared expert
        add(w, f"expert.blk.{i}.moe_gate.weight", _bf16(expect(ck, f"{e}.mlp.gate.weight", (E, EH))), "bf16")
        add(w, f"expert.blk.{i}.moe_bias", _f32(expect(ck, f"{e}.mlp.e_score_correction_bias", (E,))), "f32")
        add(w, f"expert.blk.{i}.moe_gate_proj", _bf16(expect(ck, f"{e}.mlp.experts.gate_proj", (E, EI, EH))), "bf16")
        add(w, f"expert.blk.{i}.moe_up_proj", _bf16(expect(ck, f"{e}.mlp.experts.up_proj", (E, EI, EH))), "bf16")
        add(w, f"expert.blk.{i}.moe_down_proj", _bf16(expect(ck, f"{e}.mlp.experts.down_proj", (E, EH, EI))), "bf16")
        add(w, f"expert.blk.{i}.shared_gate.weight", _bf16(expect(ck, f"{e}.mlp.shared_expert.gate_proj.weight", (SI, EH))), "bf16")
        add(w, f"expert.blk.{i}.shared_up.weight", _bf16(expect(ck, f"{e}.mlp.shared_expert.up_proj.weight", (SI, EH))), "bf16")
        add(w, f"expert.blk.{i}.shared_down.weight", _bf16(expect(ck, f"{e}.mlp.shared_expert.down_proj.weight", (EH, SI))), "bf16")
    add(w, "expert.norm.weight", _f32(expect(ck, f"{EXP}.norm.weight", (EH,))), "f32")

    # action heads
    for dst, src, shape in (
        ("state_proj", "state_proj", (EH, STATE_DIM)),
        ("action_in", "action_in_proj", (EH, ACTION_DIM)),
        ("action_out", "action_out_proj", (ACTION_DIM, EH)),
        ("time_mlp_in", "action_time_mlp_in", (EH, 2 * EH)),
        ("time_mlp_out", "action_time_mlp_out", (EH, EH)),
    ):
        add(w, f"action.{dst}.weight", _bf16(expect(ck, f"{MODEL}.{src}.weight", shape)), "bf16")
        add(w, f"action.{dst}.bias", _f32(expect(ck, f"{MODEL}.{src}.bias", (shape[0],))), "f32")

    # dual-query tokens: learned tables (256 rows, 2560 wide) and shared projections
    for dst, src in (
        ("depth", "depth_align_embs"),
        ("future_depth", "future_depth_align_embs"),
        ("future_video", "future_video_align_embs"),
        ("current_video", "current_video_align_embs"),
    ):
        add(w, f"query.{dst}", _bf16(expect(ck, f"{MODEL}.{src}", (QD, H))), "bf16")
    for dst, src in (("current_shared", "current_shared_task_proj"), ("future_shared", "future_shared_task_proj")):
        add(w, f"query.{dst}.weight", _bf16(expect(ck, f"{MODEL}.{src}.weight", (H, 2 * H))), "bf16")
        add(w, f"query.{dst}.bias", _f32(expect(ck, f"{MODEL}.{src}.bias", (H,))), "f32")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path, help="the Qwen3-VL-4B-Instruct config directory")
    ap.add_argument("--upstream", required=True, type=Path, help="the lingbot-vla-v2 source tree")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--mmproj", required=True, type=Path)
    ap.add_argument("--llama-cpp", type=Path,
                    default=Path(os.environ.get("LLAMA_CPP", "/home/amd/Repo/Embodied.cpp/third_party/llama.cpp")))
    ap.add_argument("--skip-mmproj", action="store_true")
    a = ap.parse_args()
    ck_dir = a.checkpoint.resolve()
    if not a.skip_mmproj:
        build_mmproj(ck_dir, a.tokenizer.resolve(), a.mmproj, a.llama_cpp.resolve(), "f16")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_text(Checkpoint(ck_dir), a.tokenizer.resolve(), a.upstream.resolve(), a.output)
    print("done:", a.output, a.mmproj)


if __name__ == "__main__":
    main()
