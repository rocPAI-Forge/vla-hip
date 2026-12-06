#!/usr/bin/env python3
"""Convert a Xiaomi-Robotics-1 (MiBoT) checkpoint to the GGUF pair vla-hip loads.

Derived from Embodied.cpp's scripts/convert_xr0_to_gguf.py (Apache License 2.0,
https://github.com/SEU-PAISys/Embodied.cpp) and modified; see NOTICE.

Embodied.cpp's scripts/convert_xr0_to_gguf.py writes Xiaomi-Robotics-0 and
nothing newer. This script writes the same layout for XR1, under arch ``xr1``:

  xr1-mmproj.gguf  Qwen3-VL vision tower in llama.cpp's mmproj format (the
                   converter is llama.cpp's own, driven through a temporary
                   "HF view" of the checkpoint, as Embodied.cpp's does)
  xr1.gguf         text backbone + DiT + action statistics, ``xr1.*`` keys and
                   ``vlm.*`` / ``dit.*`` tensors, loaded by src/xr0.c

What differs from XR0 (compare modeling_mibot.py of the two repos):

  - the DiT is 36 layers and reads the K/V of LM layers 0..35 (kv_start 0);
  - DecoderLayer has no middle / final norm: ``xr1.dit.post_norms`` is 0;
  - the state / action width is 60 and the chunk length comes from the
    shape of the action statistics (10 x 60), not from the config;
  - action_output_layer is Linear(1024, 1024), GELU, Linear(1024, 60).

Action statistics: preprocessor_config.json action_config.<robot>.{mean,std},
shape (chunk, dim), all rows equal; row 0 is stored. The action mask is
``std > 1e-5`` (7 live dims for RoboCasa), decoding is ``a * std + mean``.

Usage (a python with torch, safetensors, gguf and llama.cpp's converter deps):

  python tools/convert_xr1_to_gguf.py --checkpoint Xiaomi-Robotics-1-RoboCasa \\
      --output xr1/xr1.gguf --mmproj xr1/xr1-mmproj.gguf \\
      --llama-cpp /home/amd/Repo/Embodied.cpp/third_party/llama.cpp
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

ARCH = "xr1"
VLM_PREFIX = "vlm.model.language_model"
DIT_PREFIX = "dit"


def _bf16_bytes(t: torch.Tensor) -> np.ndarray:
    return t.view(torch.uint16).contiguous().cpu().numpy()


def _f32(t: torch.Tensor) -> np.ndarray:
    return t.to(torch.float32).contiguous().cpu().numpy()


def add_tensor(w: gguf.GGUFWriter, name: str, t: torch.Tensor, dtype: str = "bf16") -> None:
    t = t.contiguous()
    if dtype == "f32":
        w.add_tensor(name, _f32(t), raw_dtype=gguf.GGMLQuantizationType.F32)
    else:
        if t.dtype != torch.bfloat16:
            t = t.to(torch.bfloat16)
        w.add_tensor(name, _bf16_bytes(t), raw_dtype=gguf.GGMLQuantizationType.BF16)


class Safetensors:
    def __init__(self, ckpt: Path):
        self.ckpt = ckpt
        self.map = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        self.open: dict[str, object] = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.map[name]
        if f not in self.open:
            self.open[f] = safe_open(str(self.ckpt / f), framework="pt", device="cpu")
        return self.open[f].get_tensor(name)


MMPROJ_DRIVER = '''
import sys
sys.path.insert(0, {llama_cpp!r})
import convert_hf_to_gguf as ch


@ch.ModelBase.register("MiBoTForActionGeneration")
class MiBoTVisionModel(ch.Qwen3VLVisionModel):
    """Qwen3-VL vision tower of Xiaomi-Robotics-1 (vlm.model.visual.*)."""

    def modify_tensors(self, data_torch, name, bid):
        if not name.startswith("vlm.model.visual."):
            return ()
        name = name.replace("vlm.model.visual.", "model.visual.", 1)
        return super().modify_tensors(data_torch, name, bid)


sys.argv = [sys.argv[0]] + {argv!r}
ch.main()
'''


def build_mmproj(ckpt: Path, out: Path, llama_cpp: Path, outtype: str) -> None:
    converter = llama_cpp / "convert_hf_to_gguf.py"
    if not converter.exists():
        raise SystemExit(f"llama.cpp converter not found at {converter}")
    cfg = json.loads((ckpt / "config.json").read_text())
    with tempfile.TemporaryDirectory(prefix="xr1-hf-view-") as tmp:
        view = Path(tmp) / "view"
        view.mkdir()
        vcfg = dict(cfg["vlm_config"])
        vcfg["architectures"] = ["MiBoTForActionGeneration"]
        vcfg["model_type"] = "qwen3_vl"
        (view / "config.json").write_text(json.dumps(vcfg, indent=2))
        for name in ("preprocessor_config.json", "processor_config.json", "model.safetensors.index.json"):
            if (ckpt / name).exists():
                (view / name).write_bytes((ckpt / name).read_bytes())
        index = json.loads((ckpt / "model.safetensors.index.json").read_text())
        for fname in sorted(set(index["weight_map"].values())):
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


def write_main(sf: Safetensors, ckpt: Path, out: Path, robot: str) -> None:
    cfg = json.loads((ckpt / "config.json").read_text())
    text, dit = cfg["vlm_config"]["text_config"], cfg["dit_config"]
    n_layers, hidden = text["num_hidden_layers"], text["hidden_size"]
    dit_hidden, dit_layers = dit["hidden_size"], dit["num_hidden_layers"]
    action_dim, state_dim = cfg["action_dim"], cfg["state_dim"]

    pre = json.loads((ckpt / "preprocessor_config.json").read_text())["action_config"]
    if robot not in pre:
        raise SystemExit(f"action_config has no {robot!r}; available: {sorted(pre)}")
    mean = np.asarray(pre[robot]["mean"], np.float32)
    std = np.asarray(pre[robot]["std"], np.float32)
    mean, std = mean.reshape(-1, action_dim), std.reshape(-1, action_dim)
    if not (np.all(mean == mean[0]) and np.all(std == std[0])):
        raise SystemExit("action statistics differ between chunk rows; the engine takes one row")
    chunk = mean.shape[0]

    assert tuple(sf.get(f"{VLM_PREFIX}.embed_tokens.weight").shape) == (text["vocab_size"], hidden)
    assert tuple(sf.get(f"{DIT_PREFIX}.layers.0.attn.qkv_proj.weight").shape) == (3 * dit_hidden, dit_hidden)
    assert f"{DIT_PREFIX}.layers.0.middle_layernorm.weight" not in sf.map, "XR0-style post norms present"
    print(f"vlm {n_layers}L hidden={hidden}; dit {dit_layers}L hidden={dit_hidden} chunk={chunk} "
          f"action_dim={action_dim} state_dim={state_dim} robot={robot}")

    w = gguf.GGUFWriter(str(out), arch=ARCH)

    def u32(k, v):
        w.add_uint32(f"{ARCH}.{k}", int(v))

    def f32(k, v):
        w.add_float32(f"{ARCH}.{k}", float(v))

    w.add_string(f"{ARCH}.architecture", ARCH)
    u32("vlm.hidden", hidden)
    u32("vlm.intermediate", text["intermediate_size"])
    u32("vlm.n_q_heads", text["num_attention_heads"])
    u32("vlm.n_kv_heads", text["num_key_value_heads"])
    u32("vlm.head_dim", text["head_dim"])
    u32("vlm.n_layers", n_layers)
    u32("vlm.vocab_size", text["vocab_size"])
    f32("vlm.rms_norm_eps", text["rms_norm_eps"])
    f32("vlm.rope_theta", text["rope_theta"])
    w.add_array(f"{ARCH}.vlm.mrope_sections", [float(x) for x in text["rope_scaling"]["mrope_section"]])
    u32("vlm.image_token_id", cfg["vlm_config"]["image_token_id"])
    u32("vlm.deepstack_start", 0)
    u32("dit.hidden", dit_hidden)
    u32("dit.n_layers", dit_layers)
    u32("dit.n_heads", dit_hidden // dit["head_dim"])
    u32("dit.n_kv_heads", dit["num_key_value_heads"])
    u32("dit.head_dim", dit["head_dim"])
    f32("dit.rms_norm_eps", 1e-6)
    f32("dit.rope_theta", text["rope_theta"])
    u32("dit.kv_start_layer", n_layers - dit_layers)
    u32("dit.post_norms", 0)
    u32("action_length", chunk)
    u32("action_dim", action_dim)
    u32("state_dim", state_dim)
    u32("num_steps", 5)
    w.add_array(f"{ARCH}.action_mean", mean[0].tolist())
    w.add_array(f"{ARCH}.action_std", std[0].tolist())

    add_tensor(w, "token_embd.weight", sf.get(f"{VLM_PREFIX}.embed_tokens.weight"))
    for i in range(n_layers):
        p = f"{VLM_PREFIX}.layers.{i}"
        for dst, src, kind in (
            ("attn_norm", "input_layernorm", "f32"), ("attn_q", "self_attn.q_proj", "bf16"),
            ("attn_k", "self_attn.k_proj", "bf16"), ("attn_v", "self_attn.v_proj", "bf16"),
            ("attn_o", "self_attn.o_proj", "bf16"), ("attn_q_norm", "self_attn.q_norm", "f32"),
            ("attn_k_norm", "self_attn.k_norm", "f32"), ("ffn_norm", "post_attention_layernorm", "f32"),
            ("ffn_gate", "mlp.gate_proj", "bf16"), ("ffn_up", "mlp.up_proj", "bf16"),
            ("ffn_down", "mlp.down_proj", "bf16"),
        ):
            add_tensor(w, f"vlm.blk.{i}.{dst}.weight", sf.get(f"{p}.{src}.weight"), kind)
    for i in range(dit_layers):
        p = f"{DIT_PREFIX}.layers.{i}"
        for dst, src, kind in (
            ("input_layernorm", "input_layernorm", "f32"), ("post_layernorm", "post_layernorm", "f32"),
            ("attn_qkv", "attn.qkv_proj", "bf16"), ("attn_q_norm", "attn.q_norm", "f32"),
            ("attn_k_norm", "attn.k_norm", "f32"), ("attn_o", "attn.o_proj", "bf16"),
            ("ffn_gate", "mlp.gate_proj", "bf16"), ("ffn_up", "mlp.up_proj", "bf16"),
            ("ffn_down", "mlp.down_proj", "bf16"),
        ):
            add_tensor(w, f"dit.blk.{i}.{dst}.weight", sf.get(f"{p}.{src}.weight"), kind)
        add_tensor(w, f"dit.blk.{i}.attn_qkv.bias", sf.get(f"{p}.attn.qkv_proj.bias"), "f32")
        add_tensor(w, f"dit.blk.{i}.adaln_table", sf.get(f"{p}.adaln_table"), "f32")
    add_tensor(w, "dit.sink.weight", sf.get("sink.weight"), "f32")
    for dst, src in (
        ("state_proj.0", "state_projector.layers.0"), ("state_proj.2", "state_projector.layers.2"),
        ("action_proj.0", "action_projector.layers.0"), ("action_proj.2", "action_projector.layers.2"),
        ("action_out.0", "action_output_layer.layers.0"), ("action_out.2", "action_output_layer.layers.2"),
        ("t_embedder.0", "t_embedder.mlp.0"), ("t_embedder.2", "t_embedder.mlp.2"),
        ("t_proj", "t_projector.layers.0"),
    ):
        add_tensor(w, f"dit.{dst}.weight", sf.get(f"{src}.weight"))
    add_tensor(w, "dit.t_proj.bias", sf.get("t_projector.layers.0.bias"), "f32")
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--mmproj", required=True, type=Path)
    ap.add_argument("--llama-cpp", type=Path,
                    default=Path(os.environ.get("LLAMA_CPP", "/home/amd/Repo/Embodied.cpp/third_party/llama.cpp")))
    ap.add_argument("--robot", default="robocasa_mg", help="action_config entry of preprocessor_config.json")
    ap.add_argument("--skip-mmproj", action="store_true")
    a = ap.parse_args()
    ckpt = a.checkpoint.resolve()
    if not a.skip_mmproj:
        build_mmproj(ckpt, a.mmproj, a.llama_cpp.resolve(), "f16")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    write_main(Safetensors(ckpt), ckpt, a.output, a.robot)
    print("done:", a.output, a.mmproj)


if __name__ == "__main__":
    main()
