# Xiaomi-Robotics-1 (3 views, 256 px, 257 tokens, 10 actions, 5 steps): 145.9 ms measured, 80.6 ms floor

Xiaomi-Robotics-1 (`XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa`, arch `xr1`) is
XR0's Qwen3-VL-4B backbone (24-layer vision tower, 36 LM layers) with a
36-layer DiT that cross-attends to the K/V of every LM layer (XR0's reads layers
20-35 of 16 DiT layers). Five Euler steps from t = 0 produce a 10-step, 60-dim
chunk, three 256 px views, 7 live action dims for RoboCasa (arm xyz, rotation,
gripper; the other 53 have std 0). The engine is XR0's, `src/xr0.c`, read from
`xr1.*` keys: a 36-layer DiT, no norms after the residuals (`xr1.dit.post_norms`
0), 60-wide state and actions zero-padded to 64 for the packed GEMMs, and an
output head 1024 -> GELU -> 1024 -> 60 where XR0's is 32 -> 32.

Neither vla.cpp nor Embodied.cpp has XR1. The weights are
`tools/convert_xr1_to_gguf.py`'s, which extends Embodied.cpp's XR0 converter
(same tensor names under `vlm.*` / `dit.*`, `xr1.*` metadata; the vision tower
goes through llama.cpp's own mmproj converter as for XR0), and the numeric
reference is the checkpoint's own PyTorch model (`tools/xr1_reference.py`,
transformers 4.57.1, eager attention) on the CPU in f32, fed the same pixels,
prompt, state and noise. `xr1.gguf` 9.28 GB plus `xr1-mmproj.gguf` 0.84 GB.

## Gate

`tests/run_gate_xr1.sh`, 8 synthetic input sets (`tests/data/xr1_gate/syn0`
to `syn7`: three 256 px views of gradients and blobs, one of four task
sentences, 257 prompt tokens in syn0, a fixed state and noise). The 7 live dims
of the 10 x 60 decoded chunk are compared by value on every row, cosine
>= 0.9999 and max|delta| <= 3e-2, in BF16 and with the DiT in int8
(`VLA_HIP_EXPERT_I8=1`); graph and eager must agree bitwise on every set. On
2026-11-22, worst case over the eight: BF16 cosine 0.9999962 and max|delta|
3.1e-3, int8 DiT 0.9999951 and 4.1e-3, graph equal to eager in all 16 runs.
`python/xr1_server.py` against `tests/test_xr1_server.py` (the HF processor,
the pickled request, the socket, `decode_action`) lands inside the same bar.

## Against the PyTorch reference

Gate set `syn0`, 3 views, 257 tokens, 10 actions, 5 steps. No other engine
runs XR1 here, so the CPU columns are the reference model itself: f32 is the
gate's reference, bf16 the evaluator's own precision, both `predict` calls of
the model only (the HF processor excluded), 16 threads, median of 3 after a
warmup, 2026-11-22 (`tools/xr1_reference.py time`). There is no ROCm column.
vla-hip's numbers are p50s of 30 HIP-graph replays from `bench/ab.sh` (median
of 3 runs, 15 s idle), session `outputs/ab/20261122-114350.log` on a clean
tree (`v0.3.4-21-g8522781`).

| engine | latency | vs vla-hip BF16 |
|--------|--------:|----------------:|
| PyTorch CPU f32 | 3089.2 ms | 21.2x |
| PyTorch CPU bf16 | 848.9 ms | 5.8x |
| vla-hip BF16 | 145.91 ms (p95 146.48) | 1.0x |
| vla-hip int8 DiT | 132.27 ms (p95 133.02) | 1.10x |

The reference is one monolithic `forward`, so there is no phase split on its
side. vla-hip's eager phase split, events at the boundaries:

| phase | BF16 | int8 DiT |
|-------|-----:|---------:|
| vision | 22.93 | 23.05 |
| LM (prefix) | 73.78 | 73.93 |
| DiT (denoise) | 48.92 | 34.93 |

int8 is the DiT GEMMs only; the LM stays BF16, so the prefix does not move.
Recorded in `docs/perf/history.csv`.

### The 256-row cliff

The first measurement of this model gave 167.3 ms: the prefix took 95.5 ms at
257 tokens against 70.5 ms at 256 (the same prompt cut by one token).
`lin_p` in `src/xr0.c` chunked the LM GEMMs at 256 rows, the largest
`vk_gemm_packed_mid` took, so 257 rows became 144 + 113, and each chunk
streamed every weight of the layer from DRAM: the LM's 8 GB twice. The
processor turns 14 of the tasks' instructions into 249 to 261 tokens, five of
them 258 or more (the pick-and-place and coffee ones), so this is the common
case, not an edge.
`vk_gemm_packed_mid` now takes up to 384 rows, as two blocks of
ceil(T / 32) fragments (144-192 rows) per column group in one grid, and
`lin_p` caps its chunks there. Prefix at 257 tokens: 96.6 -> 73.4 ms (three
128-row blocks gave 81.7: the third block streams the weights for few rows).
Outputs are bitwise those of the build before, on the 8 sets, int8 as well, and
on the same prompt cut or padded to 240, 250, 256, 262, 288, 320, 352 and 384
tokens; `tests/test_kernels` checks the new shapes against split calls.

| prompt tokens | 240 | 250 | 256 | 257 | 262 | 288 | 320 | 352 | 384 |
|---------------|----:|----:|----:|----:|----:|----:|----:|----:|----:|
| prefix, before (ms) | 66.1 | 69.8 | 70.2 | 96.6 | 106.3 | | | | |
| prefix, after (ms) | 66.2 | 68.1 | 70.5 | 73.4 |  | 77.1 | 87.2 | 99.7 | 111.1 |

## Roofline

`bench/roofline/roofline.py` on the GGUF (`--views 3 --lang 65`: 257 tokens):
floor 80.62 ms, vision 11.77, prefix 40.62, denoise 28.22. Measured, 22.93,
73.78 and 48.92 ms: 1.9x, 1.8x and 1.7x. The prefix's 1.85 TFLOP run at 25
TFLOP/s, half the 48.8 the WMMA ceiling gives; XR0's prefix at 148 rows was
1.3x its floor. The denoise reads the DiT's 1.15 GB once a step at about half
the DRAM ceiling, XR0's ratio too. A sweep of the existing GEMM switches
(`VLA_HIP_MID_CFG`, `_MID_ROT`, `_PMID_NTB`, `_BLAS`) at 257 rows moved the
prefix by less than 3%. The mid-T GEMM at 250 rows and up is the remaining
headroom, a kernel project of its own that GR00T N1.7 and VLA-JEPA would share;
it is not part of this pass.

## RoboCasa closed loop

XR1 has no LIBERO checkpoint. Its closed loop is RoboCasa v0.2 (24 kitchen
tasks, Panda-Omron, robosuite and MuJoCo), Xiaomi's checkpoint and client,
published 74.2% (README 74.5%).

`bench/xr1_robocasa.sh` runs Xiaomi's `eval_robocasa/main.py` unmodified:
the HF processor builds each request (3 views at a 0.95 centre crop, the chat
template, a 60-wide raw state), the client sends it over its length-prefixed
socket, and `python/xr1_server.py` answers on `libvla_hip.so` where Xiaomi's
`deploy/server.py` would answer on PyTorch. 24 tasks, their step caps, start
seeds 0.., the client decodes `x * std + mean` itself. Several client
processes share one server port. The request carries `seed` 42 every time, as
the published harness does, so the initial noise is one fixed draw per run:
`torch.randn` in bf16 from that seed. The reference server draws it on the
GPU's generator; this machine's torch has none, so it is the same
distribution from another sequence. `NOISE_SEED=1` adds 1 to the seed for a
second run; `I8=1` is the int8 DiT; `RECORD=DIR` saves requests for
`bench/noise_floor.py`.

The simulation needs RoboCasa v0.2's kitchen assets. The official downloader
reads `utexas.box.com`, which this machine's corporate proxy re-signs with a
certificate the system does not trust, and that is not worked around. The
archives (textures, fixtures, objaverse, generative textures; not aigen_objs,
which the default downloader does not use either) come from a third-party
Hugging Face mirror of them, `Tej3/robocasa-v02-kitchen-assets`, whose manifest
names the official box.com URLs and whose sizes agree with two other mirrors'.
SHA256 of each file matched the manifest: textures `d36bf23c...`, fixtures
`27905b49...`, objaverse `519f9895...`, generative textures `a90d8ce7...`.
`robocasa/robocasa-assets`, the first Hugging Face dataset of that name found,
holds RoboCasa 1.0's assets (objects described by a `reg_bbox` geom, where
v0.2's code reads `bottom_site` / `top_site` sites) and does not load in v0.2's
code. `bench/xr1_env_check.py` resets and steps all 24 tasks with the client's
own `create_env` / `render_obs`: 24/24 on 2026-11-22, reset 4-10 s, three 256
px frames in 9 ms, a step 12-22 ms, EGL on the same GPU.

Memory limits the run. Each client process peaks at 5-6 GB (the environment
alone 4.9 GB) and the engine's weights take 9.3 GB of the same 31 GB, so three
clients is the most this machine holds without swapping heavily.

### Results

25 episodes per task (start seeds 0-24 of the published protocol's 0-99), 24
tasks, 600 episodes a run, two noise seeds, BF16 and int8 DiT, 2 client
processes on one server, 2026-11-22 to 23. The full protocol is 2400 episodes
a run, about 9 hours here at 2 workers; four runs of it would have taken a day and a half, so a quarter
of each task's seeds was run (`EPISODES=25`; the rest is `START_SEED=25`).

| run | successes | rate |
|-----|----------:|-----:|
| vla-hip BF16, noise seed 0 | 434 / 600 | 72.3% |
| vla-hip int8 DiT, noise seed 0 | 438 / 600 | 73.0% |
| vla-hip BF16, noise seed 1 | 423 / 600 | 70.5% |
| vla-hip int8 DiT, noise seed 1 | 416 / 600 | 69.3% |
| BF16, both seeds | 857 / 1200 | 71.4% |
| int8, both seeds | 854 / 1200 | 71.2% |
| published (Xiaomi, PyTorch, 2400 episodes) | | 74.2% (README 74.5%) |

Per task, successes of 25 (BF16 s0 / s1, int8 s0 / s1):

| task | BF16 | int8 | | task | BF16 | int8 |
|------|-----:|-----:|-|------|-----:|-----:|
| CloseDoubleDoor | 24 / 24 | 25 / 24 | | PnPCounterToStove | 17 / 17 | 17 / 17 |
| CloseDrawer | 23 / 21 | 24 / 21 | | PnPMicrowaveToCounter | 8 / 11 | 10 / 9 |
| CloseSingleDoor | 25 / 25 | 25 / 25 | | PnPSinkToCounter | 18 / 14 | 18 / 15 |
| CoffeePressButton | 22 / 19 | 22 / 18 | | PnPStoveToCounter | 14 / 13 | 12 / 13 |
| CoffeeServeMug | 18 / 18 | 18 / 16 | | TurnOffMicrowave | 25 / 25 | 25 / 24 |
| CoffeeSetupMug | 8 / 9 | 10 / 8 | | TurnOffSinkFaucet | 23 / 23 | 24 / 24 |
| OpenDoubleDoor | 23 / 23 | 25 / 20 | | TurnOffStove | 6 / 6 | 3 / 6 |
| OpenDrawer | 17 / 19 | 18 / 20 | | TurnOnMicrowave | 24 / 23 | 24 / 22 |
| OpenSingleDoor | 24 / 24 | 24 / 23 | | TurnOnSinkFaucet | 24 / 22 | 25 / 24 |
| PnPCabToCounter | 16 / 13 | 16 / 13 | | TurnOnStove | 19 / 23 | 19 / 20 |
| PnPCounterToCab | 12 / 14 | 13 / 14 | | TurnSinkSpout | 25 / 23 | 23 / 23 |
| PnPCounterToMicrowave | 10 / 4 | 8 / 6 | | PnPCounterToSink | 9 / 10 | 10 / 11 |

What the table does and does not say. Two noise seeds of one engine differ by
1.8 points (BF16) and 3.7 points (int8), and a 600-episode run carries a
binomial standard error of about 1.8 points, so BF16 against int8 (0.2
points pooled) is not a measurable difference. Against the published 74.2%,
the pooled 71.3% is 2.9 points lower, 1.6 standard errors of one 600-episode
run: not distinguishable from it on this sample, and not shown to equal it
either. Three things differ from the published run besides the engine: a
quarter of its seeds, the noise sequence (the published one draws on a CUDA
generator, this machine's `torch.randn` ran on the CPU), and the asset
mirror above. The lowest tasks (TurnOffStove 24%, CoffeeSetupMug 32%,
PnPMicrowaveToCounter 32%) are the ones a quarter of the seeds weighs most
heavily; the remaining 75 seeds would settle whether the gap is sampling.
The server answered 169-200 ms a request on average under two clients and
their rendering (the engine alone: 146 ms), 438-1257 requests a run.

### Noise floor on recorded requests

`bench/noise_floor.py` on the 50 requests the first run recorded (every 370th,
real RoboCasa observations: 3 views, 249-261 prompt tokens), three noise
draws each, arm dims 0 to 5 over the 10-step chunk, against the checkpoint's
PyTorch model in f32 on the CPU on the same image, text, state and noise:

| comparison | max\|delta\| mean (worst) | mean 1 - cos |
|------------|--------------------------:|-------------:|
| vla-hip BF16 vs PyTorch f32 | 2.0e-3 (2.4e-2) | 1.3e-5 |
| vla-hip int8 vs PyTorch f32 | 2.7e-3 (3.9e-2) | 2.5e-5 |
| int8 vs BF16 | 2.0e-3 (1.6e-2) | 6.6e-6 |
| PyTorch f32, noise draw s0 vs s1 | 1.6e-1 (1.0) | 5.9e-2 |

A noise draw moves the arm actions 80 times as far as BF16 does and 59 times
as far as int8. One int8 chunk reaches 3.9e-2, over the gate's 3e-2 bar for
the synthetic sets; the mean is 2.7e-3. The gripper (dim 6) crosses 0 against
the reference in one of the 1500 steps (150 chunks of 10), for BF16 and int8
alike.
