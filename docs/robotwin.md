# RoboTwin 2.0 on an AMD machine

Chinese: [robotwin-zh.md](robotwin-zh.md).

How RoboTwin 2.0 runs here (Strix Halo, gfx1151, ROCm, no NVIDIA driver),
what differs from upstream's CUDA setup, and the questions that come up.
The models that run in it and their results are in their own ledgers;
today that is LingBot-VLA-V2,
[lingbot-vla2.md](lingbot-vla2.md#robotwin-closed-loop).

RoboTwin assumes an NVIDIA machine in two places: the curobo motion planner
and the renderer's denoiser. Both are CUDA-only. Below, the first is replaced
by a stub, which disables motion planning. The second is replaced by
OIDN 2.5.1 on the AMD GPU (HIP), applied to the frames after the render.

## 1. Setup

RoboTwin at `13c3c47`, with one patch from this repo:

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git && cd RoboTwin
git checkout 13c3c47
git apply /path/to/vla-hip.c/tools/robotwin_curobo_stub.patch
```

The patch adds a `CuroboPlanner` stub to `envs/robot/planner.py`. `robot.py`
imports `CuroboPlanner` unconditionally, and curobo cannot be installed
without CUDA. The stub accepts the constructor and the point-cloud update.
Its `plan_grippers` is the same linear ramp as `MplibPlanner`'s. Any other
planning call raises `NotImplementedError`.

Python 3.10 environment, from RoboTwin's `script/requirements.txt` without
curobo and pytorch3d:

```bash
uv venv venv --python 3.10 && . venv/bin/activate
uv pip install -r script/requirements.txt        # sapien 3.0.0b1, mplib 0.2.1, open3d, ...
uv pip install "setuptools==69.5.1"               # sapien imports pkg_resources
uv pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install transformers==4.57.1               # for the policy's tokenizer
```

The policy runs on the GPU through vla-hip (`libvla_hip.so`, `VLA_HIP_LIB`),
not through torch, so torch stays CPU-only. RoboTwin needs torch for its own
scripts.

Assets (about 30 GB with the zips), as `script/_download_assets.sh` does:

```bash
cd assets && python _download.py         # TianxingChen/RoboTwin2.0: background_texture, embodiments, objects
unzip background_texture.zip && unzip embodiments.zip && unzip objects.zip && cd ..
python script/update_embodiment_config_path.py
```

sapien renders through the system's Vulkan driver on the Radeon.
`script/test_render.py` checks that it works.

## 2. Denoising: OIDN 2.5.1 on the AMD GPU

RoboTwin renders the cameras by ray tracing (`rt` shader) at 32 samples per
pixel and depth 8 (`envs/_base_task.py`). At that sample count the image is
noisy, and the renderer relies on Intel Open Image Denoise (OIDN) to clean it.

**Why sapien's own denoiser fails here.** sapien 3.0.0b1's `libsvulkan2.so`
calls `oidnNewCUDADevice` itself. It hands OIDN the render through
Vulkan–CUDA shared memory, using a statically linked CUDA runtime. The OIDN it
bundles (2.0.1) has CPU and CUDA devices only. Without an NVIDIA driver it
logs `CUDA Error: cudaErrorInsufficientDriver` and `Failed to initialize
denoiser`, and the frames stay raw. A newer OIDN cannot be swapped in, because
the renderer never asks for a device other than CUDA. Making the renderer
itself denoise would mean rebuilding svulkan2 with another device and memory
path. That has not been done.

**What runs instead.** OIDN 2.5.1's Linux release has a HIP device, and it
finds the Radeon 8060S (gfx1151). `python/oidn_denoise.py` drives it through
the C API. The closed-loop drivers' `--denoise hip` applies it to each camera
frame after the render, before the policy and the video see it:

```bash
curl -L -O https://github.com/RenderKit/oidn/releases/download/v2.5.1/oidn-2.5.1.x86_64.linux.tar.gz
tar xzf oidn-2.5.1.x86_64.linux.tar.gz
export OIDN_DIR=$PWD/oidn-2.5.1.x86_64.linux
export LD_LIBRARY_PATH=$OIDN_DIR/lib:/opt/rocm/lib    # the HIP plugin needs ROCm's runtime
ROBOTWIN_DIR=/path/to/RoboTwin python python/lingbot_robotwin.py --seeds 0 --video --denoise hip
```

| device | 240 x 320 frame | RMSE on a synthetic noisy image (0.138 before) |
|---|---:|---:|
| HIP (Radeon 8060S) | 2.0 ms | 0.0434 |
| CPU (Ryzen AI MAX+ 395) | 10.4 ms | 0.0434 |

`--denoise cpu` gives the same output more slowly. If the HIP device cannot
be created, `Denoiser("hip")` raises an error; it does not fall back to the CPU.

**How it differs from upstream.** The renderer's own call passes OIDN the
colour, albedo and normal buffers. This one passes only the colour image,
which is all the observation holds. The frames are therefore close to what
upstream's policy sees, not equal. For LingBot-VLA-V2 on `beat_block_hammer`
the success rate is the same on raw and denoised frames (10 of 10 each). The
distance to upstream's exact frames is not measured.

## 3. Questions

**The video is grainy. Why?** It was recorded without `--denoise`. Those
frames are the raw 32-spp ray-traced render, because sapien's built-in
denoiser needs CUDA (section 2). Rerun with `--denoise hip`.

**The log still shows `CUDA Error: cudaErrorInsufficientDriver` with
`--denoise hip`.** Those lines come from sapien's built-in denoiser, which
still tries CUDA at startup. They are harmless, and the frames are denoised
afterwards by OIDN 2.5.1 on HIP.

**Does OIDN need an NVIDIA GPU?** No. OIDN runs on the CPU, and from 2.x on
it also has GPU devices (CUDA, HIP, SYCL). Only sapien's build is tied to CUDA.

**Can sapien's renderer use the HIP OIDN directly, with albedo and normals?**
Not with the released wheel (section 2). It would need svulkan2 rebuilt
against sapien 3.0.0b1's exact version.

**Why is there no motion planning, and why does only one task run?** Curobo
is CUDA-only, so the stub replaces it. The scripted expert plans with curobo,
so it cannot run, and RoboTwin's instructions take their placeholders from
the expert's episode info. `beat_block_hammer`'s placeholders follow from the
scene itself (the arm on the block's side), so that task is wired. The others
need the expert, or another source for their placeholders.

**`missing pytorch3d` at startup?** pytorch3d is not installed, since it is
only needed for point-cloud observations. The camera and joint observations
the policies use do not need it.

**Where do the weights come from?** The LingBot-VLA-V2 RoboTwin GGUF was
converted from `robbyant/lingbot-vla-v2-6b-robotwin`
([gguf-provenance.md](gguf-provenance.md)).

## 4. Models in RoboTwin

| model | driver | tasks | result | ledger |
|---|---|---|---|---|
| LingBot-VLA-V2 (post-trained RoboTwin checkpoint) | `python/lingbot_robotwin.py` | `beat_block_hammer`, clean config | 10/10 seeds, raw and denoised frames | [lingbot-vla2.md](lingbot-vla2.md#robotwin-closed-loop) |

A smoke-level loop, not a benchmark: one task, ten seeds, the clean config,
no comparison with upstream's published success rates.
