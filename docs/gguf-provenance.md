# GGUF provenance

Every GGUF the project's gates, benches and servers load, where it came from,
and how a local one was made. Local paths are under `/home/amd/HF-MODELS/`.
Two kinds: files published by vrfai, used as they are, and files we converted
from an upstream checkpoint (safetensors or PyTorch) with a named converter.
Sizes are bytes; sha256 is of the local file.

Our converted GGUFs are uploaded as private model repos under `alexhegit` on
Hugging Face (section 4), and the upstream safetensors they came from were
deleted from this machine after the upload was verified (section 3).

## 1. Published by vrfai (used as published)

Not converted here. The local file is the vrfai file of the same name.

| Local file | Source | Used by |
|---|---|---|
| `smolvla/smolvla-libero.gguf` (1.13 GB) | `vrfai/smolvla-libero-gguf` | [smolvla.md](smolvla.md) |
| `pi05/pi05-libero.gguf` (12.59 GB) | `vrfai/pi05-libero-gguf`, converted by vrfai from `lerobot/pi05_libero_base` | [pi05.md](pi05.md) |
| `gr00tn1d7/gr00tn1d7-libero-{object,spatial,goal}.gguf`, `gr00tn1d7/libero_10/gr00tn1d7-libero-10.gguf` (6.29 GB each) | `vrfai/gr00tn1d7-libero-gguf`, one folder per suite | [roofline.md](roofline.md) |
| `vla-jepa/vla-jepa.gguf` (4.57 GB) | `vrfai/vla-jepa-libero` | [roofline.md](roofline.md) |
| `turbovla/turbovla-libero-f32.gguf` (0.86 GB) | `vrfai/turbovla-libero-gguf` | [turbovla.md](turbovla.md) |
| `vla-adapter/vla-adapter-libero-object.gguf` (2.78 GB) | `vrfai/vla-adapter-libero-gguf` (vrfai publishes the Object suite only) | [vla-adapter.md](vla-adapter.md) |

## 2. Converted by us from upstream checkpoints

Each row gives the upstream repo and revision, the converter with its commit,
and the output. Where the cache holds no revision, the row says so; the
checkpoint is then identified by its index file's sha256.

### LingBot-VLA-V2 (foundation)

| File | Size | sha256 |
|---|---:|---|
| `lingbot-vla2/lingbot-vla2.gguf` | 11,681,024,480 | `c07c09ddf1fa86af97765e5ac652b5948743c2b1f55385b01b73cff36726f143` |
| `lingbot-vla2/lingbot-vla2-mmproj.gguf` | 836,180,032 | `35cf6595cfdea0084eb455d45b1df25cb3187f64122fd25c7e463e9d21b0ce49` |

- Upstream: `robbyant/lingbot-vla-v2-6b`, revision `11c703bf` (from the hub
  cache metadata). Safetensors in `/home/amd/HF-MODELS/lingbot-vla-v2/`
  (6 shards, 25 GB; index sha256 prefix `5a753ec3`).
- Converter: `tools/convert_lingbot_vla2_to_gguf.py`, commit `ff05eb5`
  (branch `model/lingbot-vla2`). Our `lingbot_vla_v2.*` keys; the vision tower
  goes through llama.cpp's mmproj converter.
- Command:

  ```bash
  python tools/convert_lingbot_vla2_to_gguf.py \
      --checkpoint /home/amd/HF-MODELS/lingbot-vla-v2 \
      --tokenizer /home/amd/HF-MODELS/qwen3-vl-4b-instruct \
      --upstream /home/amd/Repo/vla-hip.c/.cache/lingbot-vla2-src \
      --output outputs/lingbot-vla2/lingbot-vla2.gguf \
      --mmproj outputs/lingbot-vla2/lingbot-vla2-mmproj.gguf
  ```

  `--upstream` is a checkout of `Robbyant/lingbot-vla-v2` (Apache-2.0), for its
  policy code. Run with `.cache/embodied-venv` (torch, safetensors, gguf).

### LingBot-VLA-V2 (RoboTwin post-trained)

| File | Size | sha256 |
|---|---:|---|
| `lingbot-vla2-robotwin/lingbot-vla2.gguf` | 11,681,024,480 | `5db98d54980812745716cc609ea765664ab71abb33e1eca7df5843f2775773cb` |
| `lingbot-vla2-robotwin/lingbot-vla2-mmproj.gguf` | 836,180,032 | `ab261d085a08cef6596ca140e1dbc72e3e706577851eb5f97c80dad311806a31` |

- Upstream: `robbyant/lingbot-vla-v2-6b-robotwin`, `checkpoints/global_step_50000/hf_ckpt`
  (revision `04518557`; index sha256 prefix `661b9d29`). Downloaded to
  `/home/amd/HF-MODELS/lingbot-vla-v2-robotwin/hf/` (6 shards, 24 GB, metadata
  `total_size` 25,503,630,044). Download log: `lingbot-vla-v2-robotwin/download.log`.
- Converter: as for the foundation, same commit `ff05eb5`.
- Command: as above, with `--checkpoint` set to the `hf_ckpt` directory and the
  output paths in `/home/amd/HF-MODELS/lingbot-vla2-robotwin/`. The conversion
  log is `lingbot-vla2-robotwin/convert.log` (2 min write).

### Xiaomi-Robotics-0 (XR0)

| File | Size | sha256 |
|---|---:|---|
| `xr0/xr0.gguf` (BF16) | 8,602,723,232 | `07dd9256c7322c621b267126c2f9e47756e28c22ac61019b46196618bab3e9aa` |
| `xr0/xr0-mmproj.gguf` (F16) | 836,180,192 | `86ff4d3ce6af978a8876ee2d22d0481612e28e616dcd74a6b8ebd38ff70aab87` |

- Upstream: `XiaomiRobotics/Xiaomi-Robotics-0-LIBERO`, revision `fc04bbdc`
  (cache metadata). Safetensors in `/home/amd/HF-MODELS/xr0/hf/` (2 shards, 9.4 GB).
- Converter: Embodied.cpp's `scripts/convert_xr0_to_gguf.py` at `156bed1`.
- Command: `--checkpoint <hf dir> --output xr0.gguf --mmproj xr0-mmproj.gguf --outtype bf16`
  (the converter's default output type is BF16; the mmproj is written as F16 by
  llama.cpp's converter through a temporary view of the checkpoint). Log:
  `xr0/convert.log`.

### Xiaomi-Robotics-1 (XR1)

| File | Size | sha256 |
|---|---:|---|
| `xr1/xr1.gguf` | 9,276,881,632 | `9ea6fc92a0a3e49aec8f68c99790b8632bc23d0cc3b3a036e8e8d4ec391eb821` |
| `xr1/xr1-mmproj.gguf` | 836,180,192 | `5e808b87aaaeb4bc2549698f65840df34baba5e2e80149665afae722bcb35771` |

- Upstream: `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa`. The revision is not in
  the cache. Safetensors in `/home/amd/HF-MODELS/xr1/hf/` (3 shards, 10 GB).
- Converter: `tools/convert_xr1_to_gguf.py` (branch `model/xvla`, commit `9b17b52`).
  It extends Embodied.cpp's XR0 converter; the reference is the checkpoint's
  own PyTorch model.
- Command:

  ```bash
  python tools/convert_xr1_to_gguf.py --checkpoint /home/amd/HF-MODELS/xr1/hf \
      --output xr1/xr1.gguf --mmproj xr1/xr1-mmproj.gguf \
      --llama-cpp /home/amd/Repo/Embodied.cpp/third_party/llama.cpp
  ```

### X-VLA (LIBERO)

| File | Size | sha256 |
|---|---:|---|
| `xvla-libero/xvla-libero.gguf` (F32) | 3,517,988,608 | `2c828fe612c76db99ebf0fe66d1baec7ffcfcea0be904721dcad415b22e8d9b3` |

- Upstream: `2toINF/X-VLA-Libero`, revision `129e7146` (cache metadata).
  Safetensors in `/home/amd/HF-MODELS/xvla-libero/model.safetensors` (3.5 GB).
- Converter: Embodied.cpp's `scripts/convert_xvla_to_gguf.py` at `156bed1`,
  `--hf-dir <checkpoint> --output xvla-libero.gguf`.

### LingBot-VA (LIBERO-Long)

| File | Size | sha256 |
|---|---:|---|
| `lingbot-va/lingbot_va_transformer_bf16.gguf` | 10,178,985,824 | `afd0734aca9ab2dbe6cff4951fa3ec2e39e777b8eccf6630f4ec1eb42d46d461` |
| `lingbot-va/lingbot_va_text_encoder_bf16.gguf` | 11,361,857,824 | `f350d9816cd3db7d1c236a5a3c78ba21d8ab62cf5bdc64f39aede89a47d1048c` |
| `lingbot-va/lingbot_va_vae_encoder_f32.gguf` | 598,568,224 | `60dd630b3775316343a730a1c1de33978e2900aeca050e69a47658da0ae5147f` |

- Upstream: `robbyant/lingbot-va`, checkpoint `lingbot-va-posttrain-libero-long`
  (no revision recorded; fetched with curl, see `lingbot-va/fetch.log`,
  `vae_fetch.log`). Its tokenizer is in `lingbot-va/tokenizer/`.
- Converter: Embodied.cpp's `scripts/convert_lingbot_va_to_gguf.py` at `156bed1`.
  The three files are raw BF16 in the source shapes (the VAE is F32). Details in
  [lingbot-va.md](lingbot-va.md#weights).

### GR00T N1.7 GEAR-SONIC

| File | Size | sha256 |
|---|---:|---|
| `gr00t-sonic/gr00t-sonic.gguf` (BF16) | 6,292,436,096 | `a5337a3c589f424454a05a901db3738703387da8a6e338e08ac43a1a0e0e7399` |

- Upstream: `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2` (BF16; no revision
  recorded). Safetensors in `/home/amd/HF-MODELS/gr00t-sonic/` (3 shards, 6.3 GB).
- Converter: vla.cpp's `scripts/convert_gr00t_n1_7_to_gguf.py` (vla.cpp
  `8b86c0c`), `--ckpt <snapshot> --out gr00t-sonic.gguf`. Details in
  [gr00t-sonic.md](gr00t-sonic.md#5-conversion-to-gguf).

### VLA-Adapter (LIBERO Spatial, Goal, Long)

| File | Size | sha256 |
|---|---:|---|
| `vla-adapter/vla-adapter-libero-spatial.gguf` | 2,779,233,664 | `293a774dd55e920ee1d3e7aa0f850dc23565e2b6beba3ef2fc99fdea9772218f` |
| `vla-adapter/vla-adapter-libero-goal.gguf` | 2,779,233,632 | `3a08d590ebfbd8120044770cb6fdee6edeac83e3cb87f840df5ec23394bd5d52` |
| `vla-adapter/vla-adapter-libero-long.gguf` | 2,779,233,696 | `979a596a0e8a26cab00cb2b2c7501d56f9abb83c88a18a91cf0c60f8b3987d53` |

- Upstream: `VLA-Adapter/LIBERO-Spatial-Pro`, `LIBERO-Goal-Pro`,
  `LIBERO-Long-Pro` (no revision recorded). Safetensors in
  `vla-adapter/LIBERO-{Spatial,Goal,Long}-Pro/model.safetensors` (2.5 GB each).
- Converter: vla.cpp's `scripts/convert_vla_adapter_to_gguf.py`, run 2026-11-18
  (see [new-models.md](new-models.md#the-other-libero-suites)).

## 3. Safetensors: deleted after upload

The upstream safetensors behind every GGUF of section 2 were deleted on
2026-12-06, after each converted GGUF's sha256 and size on the Hub matched the
local file (section 4). The `*.safetensors` files went; configs, tokenizers,
index files and the hub cache metadata stayed. To rerun a converter, download
the upstream repo at the revision of section 2 first.

| Was at | Size | Upstream (section 2) | Also read by |
|---|---:|---|---|
| `lingbot-vla-v2/` | 25 GB | `robbyant/lingbot-vla-v2-6b` `11c703bf` | the LingBot gate's PyTorch reference (`tools/lingbot_vla2_reference.py`, to regenerate `tests/data/lingbot_vla2_gate`) |
| `lingbot-vla-v2-robotwin/hf/` | 24 GB | `robbyant/lingbot-vla-v2-6b-robotwin` `04518557` | |
| `xr0/hf/` | 9.4 GB | `XiaomiRobotics/Xiaomi-Robotics-0-LIBERO` `fc04bbdc` | |
| `xr1/hf/` | 10 GB | `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa` | `tools/xr1_reference.py` (the XR1 gate's PyTorch reference) |
| `xvla-libero/model.safetensors` | 3.5 GB | `2toINF/X-VLA-Libero` `129e7146` | |
| `gr00t-sonic/model-*.safetensors` | 6.3 GB | `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2` | the Isaac-GR00T policy server of [gr00t-sonic.md](gr00t-sonic.md) (section 3 there re-downloads it with sha256 checks) |
| `vla-adapter/LIBERO-{Spatial,Goal,Long}-Pro/model.safetensors` | 7.5 GB | `VLA-Adapter/LIBERO-*-Pro` | |
| `lingbot-va/up/vae/diffusion_pytorch_model.safetensors` | 2.8 GB | `robbyant/lingbot-va` VAE | |

## 4. Converted GGUFs on Hugging Face

Private model repos under `alexhegit`, one per model; each has a model card
with the same provenance. Uploaded 2026-12-06 and checked file by file: the
Hub's LFS sha256 and size equal the values of section 2.

| Repo | Files |
|---|---|
| `alexhegit/lingbot-vla-v2-6b-gguf` | `lingbot-vla2.gguf`, `lingbot-vla2-mmproj.gguf` |
| `alexhegit/lingbot-vla-v2-6b-robotwin-gguf` | `lingbot-vla2.gguf`, `lingbot-vla2-mmproj.gguf` |
| `alexhegit/xiaomi-robotics-0-libero-gguf` | `xr0.gguf`, `xr0-mmproj.gguf` |
| `alexhegit/xiaomi-robotics-1-robocasa-gguf` | `xr1.gguf`, `xr1-mmproj.gguf` |
| `alexhegit/x-vla-libero-gguf` | `xvla-libero.gguf` |
| `alexhegit/lingbot-va-libero-long-gguf` | `lingbot_va_transformer_bf16.gguf`, `lingbot_va_text_encoder_bf16.gguf`, `lingbot_va_vae_encoder_f32.gguf` |
| `alexhegit/gr00t-n1.7-sonic-gguf` | `gr00t-sonic.gguf` |
| `alexhegit/vla-adapter-libero-pro-gguf` | `vla-adapter-libero-spatial.gguf`, `-goal.gguf`, `-long.gguf` |

The repos are private because the upstream weights' licences have not been
checked (LingBot's code is Apache-2.0; its weights' terms are not verified).
Check each before making one public.
