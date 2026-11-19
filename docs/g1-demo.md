# The G1 simulation demo, set up from scratch

GR00T N1.7's GEAR-SONIC checkpoint drives a Unitree G1 in MuJoCo in real
time on one Strix Halo: vla-hip runs the model on the GPU behind NVIDIA
Isaac-GR00T's policy-server protocol, GEAR-SONIC's whole-body controller and
the robot's 1 kHz loop run on their own CPU cores. This page goes from a
fresh machine to the demo's web page. What the demo measures and why is in
[gr00t-sonic.md](gr00t-sonic.md#simulation-demo-the-g1-through-the-protocol)
(Chinese: [g1-demo-zh.md](g1-demo-zh.md)); questions asked about it, with
the answers: [g1-demo-faq.md](g1-demo-faq.md).

Two ways to show it:

- **Replay**: the page recorded on 2026-11-16, attached to the
  [v0.3.3 release](https://github.com/rocPAI-Forge/vla-hip.c/releases/tag/v0.3.3)
  (`vla-hip-g1-demo-v0.3.3.zip`). Unzip it and open `index.html` in any
  browser: no GPU, no network, nothing to install. Nothing here is needed
  for that.
- **Run it**: on a Strix Halo, with this page. The loop runs in real time
  (40 s per engine), with no picture while it runs; the videos and the page
  are drawn from its logs afterwards, about a minute later.

## What it takes

| | |
|-|-|
| machine | a Strix Halo, gfx1151 (checked on a Ryzen AI Max+ 395 with Radeon 8060S); vla-hip is built and checked for this GPU only |
| system | Linux with ROCm 7.2 (checked on Ubuntu 24.04, kernel 7.0, ROCm 7.2.1) |
| disk | 16 GB in `DEMO_HOME` (the checkpoint 5.9 GiB, its GGUF 6.3 GB, vla.cpp and its builds, the Python venv); the script wants 20 GB free |
| network | huggingface.co, github.com, media.githubusercontent.com, pypi.org and download.pytorch.org; no account or token |
| time | about 25 minutes at 10 MB/s, 30 with vla.cpp's two engines for the comparison, most of it the checkpoint's download; then 4 minutes for the demo (measured below) |

## 1. The machine

ROCm 7.2: AMD's install guide for Ubuntu
([rocm.docs.amd.com](https://rocm.docs.amd.com), "Quick start installation
guide"); then the GPU must show up as gfx1151:

```bash
rocminfo | grep gfx1151
sudo usermod -aG render,video $USER      # then log out and in: /dev/kfd and /dev/dri for your user
```

The tools and the libraries the loop renders with (MuJoCo through EGL on the
GPU), and uv for the Python venv:

```bash
sudo apt install build-essential git curl cmake libegl1 libegl-mesa0 libgl1
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 2. The code

The repository is private for now; with access:

```bash
git clone git@github.com:rocPAI-Forge/vla-hip.c.git
cd vla-hip.c
```

## 3. The setup script

```bash
bench/gr00t_sonic_demo_setup.sh ~/g1-demo                 # vla-hip only
WITH_VLACPP=1 bench/gr00t_sonic_demo_setup.sh ~/g1-demo   # also vla.cpp's CPU and ROCm engines
```

`DEMO_HOME` (here `~/g1-demo`) gets everything but the repository. The
script runs these steps in order; each prints what it found and stops with
a reason when something is missing. Run it again after a fix: what is
already there and right is kept, so a second run takes a minute or two.
`STEPS="download convert"` runs only those.

| step | what it does |
|------|--------------|
| `check` | gfx1151 in `rocminfo`, access to `/dev/kfd` and `/dev/dri`, the tools, `libEGL.so.1`, 20 GB free |
| `build` | `make HIP_ARCH=gfx1151 vla-hip libvla_hip.so` (log: `DEMO_HOME/build.log`) |
| `venv` | `DEMO_HOME/venv`, Python 3.10 with the versions the demo was recorded with (torch 2.14.1 CPU for the converter, mujoco 3.17.0, onnxruntime 1.23.2, ...) |
| `download` | the checkpoint `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, the dataset `wsagi/SONIC-VLA-BonesSeed-V2`, GEAR-SONIC's release decoder (`nvidia/GEAR-SONIC`), the G1's MJCF and 50 meshes (`NVlabs/GR00T-WholeBodyControl` 1e1ec4f), Qwen3-VL's `tokenizer.json`. `bench/gr00t_sonic_fetch.py` checks every file against the size and the sha256 (or git blob id) Hugging Face lists, and resumes a short one |
| `vlacpp` | vla.cpp at `47685d4` in `DEMO_HOME/vla.cpp`, configured (that fetches llama.cpp, whose `gguf-py` the converter imports); with `WITH_VLACPP=1` its CPU and ROCm builds too |
| `convert` | the checkpoint to `gr00t-sonic.gguf` with vla.cpp's converter, checked against the recorded sha256 |
| `smoke` | the robot camera renders on the GPU (not llvmpipe), `tests/test_gr00t_server.py` (the server's actions bit for bit the in-process path's), a 10 s closed-loop run |

It ends by writing `DEMO_HOME/demo.env`, the paths the demo reads.

## 4. The demo

```bash
. ~/g1-demo/demo.env
bench/gr00t_sonic_demo.sh
```

One 40 s run per engine (vla-hip; with `WITH_VLACPP=1` also vla.cpp's ROCm
and CPU engines behind the same server), each started on a quiet GPU: the
script waits while another process holds `/dev/kfd`. Then a clean video of
each run, the page and a zip:

```
outputs/sonic_demo/runs-web-<date>/   the runs' logs and videos
outputs/sonic_demo/web-<date>/        index.html, demo.mp4, compare_*.mp4
outputs/sonic_demo/web-<date>.zip     the page to copy elsewhere
```

Open `index.html` from disk. Run the script again for more sessions: the
page counts falls and walks over every `runs-*/` session next to it, and
they differ from run to run. To pick the engines: `ENGINES="vla-hip
vla.cpp-rocm"`. One run by hand, another instruction script:

```bash
$PY bench/gr00t_sonic_demo.py run --script "0:stand,3:kick,11:stand,15:dance" --log outputs/sonic_demo/my.npz
$PY bench/gr00t_sonic_demo.py render --clean outputs/sonic_demo/my.npz outputs/sonic_demo/my.mp4
$PY bench/gr00t_sonic_demo.py web outputs/sonic_demo/my.npz outputs/sonic_demo/my.mp4 outputs/sonic_demo/my-web
```

The checkpoint knows 8 instructions: stand, squat, do a forward lunge, walk
and turn around, kick, dance, dance the macarena, jump on one leg. Put stand
between two motions: each training episode starts from standing, and a
motion asked for in the middle of another can fell the robot.

## Troubleshooting

| what you see | why, and what to do |
|--------------|---------------------|
| `no gfx1151 GPU` | not a Strix Halo, or ROCm does not see it: `rocminfo` |
| `no access to /dev/kfd` | add your user to `render` and `video`, then log in again |
| `EGL renders on the CPU` (`llvmpipe`) | Mesa's EGL is missing or the GPU's render node is not yours: `libegl-mesa0`, `ls -l /dev/dri`, the `render` group |
| a download stops | run the script again: the fetcher resumes and checks the bytes; one that keeps failing is removed |
| `vla.cpp configure failed` | see `DEMO_HOME/vlacpp-cpu.log`; the script turns off what needs protobuf (`VLA_SPM`, `VLA_BUILD_SERVER`). The configure step downloads llama.cpp from GitHub |
| `warning: ... sha256 ..., not the recorded` | the GGUF came from another converter or torch than recorded; the smoke test still tells whether it runs |
| the demo waits (`/dev/kfd held by ...`) | another program uses the GPU; the timings would be off, so the script waits for it |
| the page's video stays black | the browser has no H.264 decoder (some Linux Firefox and Chromium builds): use Chrome or Edge |
| the video does not seek over HTTP | the server has no Range support (Python's `http.server`): open the file from disk, or use nginx or Apache |

## Measured on

The from-scratch check of this page on 2026-11-16: a fresh clone and an
empty `DEMO_HOME` on the machine the demo was recorded on (Ryzen AI Max+ 395,
Ubuntu 24.04.4, ROCm 7.2.1), downloads at about 10 MB/s. uv's package cache
was warm, so a new machine adds the wheels' download (torch's CPU wheel is
the largest) to the venv step.

| step | time |
|------|-----:|
| `check`, `build` | 1.5 min |
| `venv` | 1 min |
| `download`: the checkpoint | 10 min |
| `download`: the dataset, the decoder, the G1 model, the tokenizer | 4 min |
| `vlacpp`: clone, configure (fetches llama.cpp) | 2 min |
| `vlacpp`, `WITH_VLACPP=1`: the CPU and the ROCm builds | 1 and 4 min |
| `convert` | under 1 min; the GGUF's sha256 as recorded |
| `smoke` | 1 min: GL on radeonsi, the protocol test passes, the 10 s run 63.9 ms round trip p50 |
| `bench/gr00t_sonic_demo.sh`, three engines | 4 min: round trip p50 63.7 / 177.8 / 541.6 ms, GPU busy 32.5 / 86.0 / 0.0%, package power 49.2 / 80.9 / 63.4 W |

What the check found on the way, and the script now handles: vla.cpp's
configure needs protobuf unless `VLA_SPM` and `VLA_BUILD_SERVER` are off
(they are, as in vla.cpp's builds the demo was recorded with); a `grep -q`
at the end of a pipe failed the machine check under `pipefail`.
