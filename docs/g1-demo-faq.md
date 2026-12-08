# The G1 simulation demo: questions and answers

Questions asked about the GR00T N1.7 / GEAR-SONIC G1 demo
([gr00t-sonic.md](gr00t-sonic.md#simulation-demo-the-g1-through-the-protocol),
set up from scratch in [g1-demo.md](g1-demo.md)), with the answers measured
on one Strix Halo (Ryzen AI Max+ 395, Radeon 8060S). Each answer starts with
one line that can be quoted as is, then the details and where they come from.
Chinese: [g1-demo-faq-zh.md](g1-demo-faq-zh.md).

Numbers are the default configuration (BF16, 4 flow steps, the VLA asked at
5 Hz, the default script of 40 s) unless an answer says otherwise.

**Contents**

1. [What the demo is](#1-what-the-demo-is)
2. [Where it comes from](#2-where-it-comes-from)
3. [Simulation and a real G1](#3-simulation-and-a-real-g1)
4. [Reading the performance numbers](#4-reading-the-performance-numbers)
5. [The model and its precision](#5-the-model-and-its-precision)
6. [How often to call the VLA](#6-how-often-to-call-the-vla)
7. [Showing it elsewhere](#7-showing-it-elsewhere)
8. [Cameras and real2sim2real](#8-cameras-and-real2sim2real)

## 1. What the demo is

### What does the demo show?

**In short:** vla-hip runs GR00T N1.7 on the Strix Halo GPU fast enough to
drive a simulated humanoid through stand, squat, lunge and walk in real time,
through NVIDIA's own Isaac-GR00T policy-server protocol.

Three layers run at once. The VLA (GR00T N1.7 on vla-hip) looks at the
robot's camera, its body state and a text instruction and plans the next
0.8 s as 40 motion tokens. GEAR-SONIC's whole-body controller turns the
current token and the last 10 frames of body state into 29 joint targets
every 20 ms, and keeps the robot balanced. MuJoCo simulates the G1 and its
motor drives every 1 ms. For the first 2 s an elastic band holds the pelvis,
as a gantry would; after that the robot stands on its own. The VLA client
speaks Isaac-GR00T's protocol, so a client written for NVIDIA's server works
against vla-hip unchanged.

Source: [gr00t-sonic.md](gr00t-sonic.md), sections 9 and 11;
`bench/gr00t_sonic_demo.py`.

### Why three control rates (1 kHz, 50 Hz, 5 Hz), and how do they fit together?

**In short:** each rate is set by its layer: the motor drives' cycle
(1 kHz), the rate the whole-body controller was trained at (50 Hz), and the
VLA's inference time and chunk length (5 Hz).

| layer | rate | work | time per tick |
|-------|------|------|---------------|
| physics and motor PD | 1 kHz | torques from the joint targets, two 0.5 ms MuJoCo steps | about 0.1 ms |
| whole-body controller (GEAR-SONIC decoder) | 50 Hz | token + 10 frames of state to 29 joint targets | about 0.9 ms |
| VLA (GR00T N1.7 on vla-hip) | 5 Hz | camera, state, instruction to 40 motion tokens | about 61 ms (64 ms round trip) |

The layers meet in time: each token stands for 20 ms, one controller tick,
so a chunk of 40 covers 0.8 s. The controller picks the token by how long ago
the chunk's observation was taken, not from the start of the chunk. A new
chunk lands every 0.2 s, so each is used for about a quarter of its length
and the rest is slack for a late answer. The controller holds each target for
20 motor cycles. The slower the layer, the more it decides intent; the faster,
the more it decides stability, so a slow VLA makes the plan older but does
not by itself make the robot fall.

Source: [gr00t-sonic.md](gr00t-sonic.md), section 9 ("Next to the closed
loop's load"); `bench/gr00t_sonic_loop.py`.

### What is "plan age", and "plan used up"?

**In short:** plan age is how old the camera picture was that the motion the
robot is doing right now was planned from; vla-hip's is 160 ms at 5 Hz.

The client stamps each chunk with the simulation time of its observation.
Every 20 ms the controller takes token `int((t_now − t_obs) / 20 ms)`, at most
39, and logs the index. Plan age is the median index times 20 ms, so it comes
in 20 ms steps. It is about the round trip plus half the call period: 64 ms
plus about 100 ms for vla-hip at 5 Hz. "Plan used up" is the share of ticks on
the last token (index 39), when the controller can only repeat it until the
next chunk lands; 780 ms is therefore a ceiling, not a measurement.

Source: `bench/gr00t_sonic_loop.py` (the token index), `summarize` in
`bench/gr00t_sonic_demo.py`.

### Does GR00T see through the robot's camera?

**In short:** yes, one monocular camera on the pelvis, one frame per call,
together with the body state and the text instruction.

The checkpoint's G1 embodiment has one view (`ego_view`), the current frame
only. The sim renders it at 640x480, as the training videos are; the server
then applies Isaac-GR00T's preprocessing (letterbox to square, 256 px,
95% centre crop, 256x256: 64 image tokens). The state is 46 values: the 29
body joints in IsaacLab order, zeros where the dataset has zeros, and the
gravity direction. The scene is a plain grey floor and backdrop, as in the
training views. The picture does not affect balance, but it does change how
a motion is done: with any image the model has not seen, the lunge comes out
shallow far more often (section 8). vla-hip itself takes several views
(GR00T N1.7 on LIBERO uses two).

Source: [gr00t-sonic.md](gr00t-sonic.md), sections 4 and 7.

### What runs on the CPU and what on the GPU?

**In short:** the GPU runs the model inference and the robot camera's
rendering; everything else runs on the CPU, each part on its own cores.

| part | where | time |
|------|-------|------|
| GR00T N1.7 inference (vision, language prefix, DiT denoise) | GPU, HIP | about 61 ms per call |
| robot camera rendering (MuJoCo over EGL, radeonsi) | GPU, OpenGL | about 4.8 ms with the state, per call |
| server pre- and post-processing, the protocol | CPU, cores 0-7 | 1.5-2.5 ms per call |
| whole-body controller (ONNX Runtime, one thread) | CPU, core 14 | about 0.9 ms every 20 ms |
| physics and motor PD | CPU, core 15 | about 0.12 ms every 1 ms |
| the parent process (start, sampling, logs) | CPU, cores 8-13 | |

The CPU and GPU share one memory and one power budget (it is an APU): the bus
and controller running next to the inference cost it 0.5-0.8 ms. On a real
robot the rendering goes away and the GPU runs only the model.

Source: [gr00t-sonic.md](gr00t-sonic.md), section 9.

### Is it multi-threaded, with tasks pinned to cores?

**In short:** multi-process: each task is its own process, pinned to its
cores with `sched_setaffinity`, talking over shared memory and ZeroMQ.

Processes rather than threads because of Python's GIL (the 1 kHz and 50 Hz
loops must not wait for the VLA's Python work) and for isolation; the PyTorch ROCm baseline's real-robot layout has the same three processes. The robot state
goes through shared memory with a seqlock, chunks over ZeroMQ IPC
(push/pull), the protocol over ZeroMQ TCP (request/reply, msgpack). Threads
inherit the affinity, so ROCm's and ONNX Runtime's threads stay on their
process's cores. Pinning does not reserve the cores: without `isolcpus`,
`SCHED_FIFO` and PM QoS (they need root, not set here) the 1 kHz loop misses
its deadline in 24-29 of about 40,000 cycles per run.

Source: `bench/gr00t_sonic_demo.py`, `bench/gr00t_sonic_loop.py`.

### Is the video live?

**In short:** the run is real time; the video is drawn from its log a minute
later.

During the run nothing is drawn, so that the loops keep their timing. The
log holds the robot's pose at 50 Hz and each call's instruction, latency and
camera frame, plus the GPU, power and CPU samples every 50 ms. `render`
rebuilds the scene from the poses afterwards. A live view, with the audience
giving instructions, is on the list of things not done yet.

Source: [gr00t-sonic.md](gr00t-sonic.md#the-web-page-and-three-engines-in-the-same-loop).

## 2. Where it comes from

### Is this a copy of an NVIDIA real-robot demo?

**In short:** no; it combines NVIDIA's G1 controller and deployment code, a
third party's GR00T N1.7 checkpoint for the G1, an AMD-platform the PyTorch ROCm baseline, and a closed loop rebuilt here from public parts.

| part | from | NVIDIA's |
|------|------|----------|
| whole-body controller (GEAR-SONIC decoder) | `nvidia/GEAR-SONIC`, the release ONNX | yes |
| controller gains, default pose, action scale, joint orders, observation layout | `NVlabs/GR00T-WholeBodyControl` `gear_sonic_deploy` (`policy_parameters.hpp`, `g1_deploy_onnx_ref.cpp`), commit 1e1ec4f | yes, NVIDIA's G1 deployment code, used as is |
| G1 model (MJCF, 50 meshes) | the same repository | yes |
| policy-server protocol and image preprocessing | `NVIDIA/Isaac-GR00T`, commit 3df8b38 | yes |
| VLA checkpoint and its dataset | `wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2`, `wsagi/SONIC-VLA-BonesSeed-V2` | no: a fine-tune of GR00T N1.7 published by wsagi |
| the demo's design: processes, rates, cores, the EtherCAT bus emulation, latency targets | the PyTorch ROCm baseline's setup | no |
| the closed loop itself: physics, bus and motor PD, scene, observation building, band | rebuilt here at the PyTorch ROCm baseline's rates and cores; the PyTorch ROCm baseline's code is not public | no |

Nothing we have says NVIDIA ran this checkpoint with GEAR-SONIC on a real G1.
A fair description: a closed-loop demo in simulation built on NVIDIA GR00T
N1.7 and the GEAR-SONIC whole-body controller, with NVIDIA's G1 deployment
parameters and Isaac-GR00T's protocol.

Source: [gr00t-sonic.md](gr00t-sonic.md), sections 3 and 9.

### What is "the PyTorch ROCm baseline", and what does 123 ms against 64 ms compare?

**In short:** the PyTorch ROCm baseline runs the same checkpoint in PyTorch on ROCm
on the same chip; vla-hip does the same work in about half the time.

| | the PyTorch ROCm baseline (PyTorch, ROCm 7.2.4) | vla-hip |
|-|-----------------------------------:|--------:|
| BF16, 4 steps, idle GPU p50 | 123 ms | 61.4 ms engine |
| BF16, 4 steps, 5 Hz in the closed loop, p50 (p99) | 123 (124) ms | 64.6 (65.6) ms observation to action |
| int8 DiT FFN, 2 steps, idle GPU p50 | 81 ms | 38.0 ms |

The numbers are AMD platform against AMD platform on one chip, not NVIDIA's.

Source: [gr00t-sonic.md](gr00t-sonic.md), the table at the top.

## 3. Simulation and a real G1

### Which results carry over to a real G1?

**In short:** speed, resource use, numerical correctness and protocol
compatibility carry over as measured; how well the robot moves and whether
it falls are simulation results only.

Hold as measured (they do not depend on where the inputs come from):

- vla-hip's latency (61 ms engine, 64 ms round trip), its GPU share, and its
  lead over vla.cpp;
- numerical agreement with vla.cpp's CPU reference (the gate);
- Isaac-GR00T protocol compatibility;
- the controller's 0.9 ms per tick.

Hold in direction, the numbers to be measured again:

- the older the plan, the worse the control; a real camera, its exposure,
  transfer and decoding, and the bus add to the age;
- total CPU and power: MuJoCo and rendering go, camera capture and the bus
  come in;
- the 1 kHz loop's missed deadlines, harmless in simulation, need a real-time
  kernel on a robot.

Simulation only:

- the motion itself (squat depth, walking distance, smoothness): it depends
  on the physics (mass, inertia, friction, contact) and the ideal PD drives,
  with no motor dynamics, backlash or delay;
- the falls and walks: 0 falls in the engine comparison's 8 runs, but over
  the 100-odd runs of [g1-real2sim2real.md](g1-real2sim2real.md) about one in
  30-40 fell around the lunge and about one walk in five started late; a real
  robot's margins differ;
- the camera: the sim shows the grey training scene; a real camera shows a
  real room the model has not seen, and the G1 has no pelvis camera
  (section 8);
- the state: exact in simulation, from encoders and an IMU (noise, drift) on
  a robot;
- the band at the start, the hands (all zeros in the training data).

Source: [gr00t-sonic.md](gr00t-sonic.md#simulation-demo-the-g1-through-the-protocol)
(the loop's limits) and section 9.

### Can the architecture move to a real G1? What has to change?

**In short:** yes for the top two layers; the 1 kHz layer has to be replaced
with the G1's own interface, and the camera gap checked first.

| part | in the demo | on a G1 | change |
|------|-------------|---------|--------|
| vla-hip server (Isaac-GR00T protocol) | on the Strix Halo | the same, on board or over the network | none |
| VLA client | renders the sim camera, reads the sim state | reads the real camera and sensors | the data source; protocol and format stay |
| whole-body controller | ONNX on a CPU core | the same | none: gains and joint orders already come from NVIDIA's deployment code |
| 1 kHz bus | MuJoCo, emulated EtherCAT master and drive PD | the G1's low-level interface (SDK/DDS or EtherCAT), PD in the drives | to be written |
| state | exact from the sim | encoders and IMU | estimation and filtering |
| timing | normal kernel | PREEMPT_RT, `SCHED_FIFO`, isolated cores | configure |

We have no G1 and no code for its interface, so the effort of the last steps
cannot be estimated yet.

### What should be done before a physical G1?

**In short:** five steps, lowest risk first: real camera frames offline,
camera-to-action latency, the real-time loop, the gantry, the floor.

1. Feed real camera frames to the model offline and check the motion tokens.
2. Measure the full latency from camera to action.
3. Set up the real-time kernel and measure the 1 kHz loop.
4. Run on a gantry, releasing it step by step, with an emergency stop and
   joint limits.
5. Run on the floor.

## 4. Reading the performance numbers

### The same model: why does vla.cpp ROCm move less smoothly, and why does vla.cpp CPU fall?

**In short:** the three engines compute the same answers; they differ in how
fast, and the closed loop turns latency into motion: older plans, bigger jumps
between chunks, and on the CPU, plans that run out.

Over four runs per engine (2026-11-16 sessions and one before):

| engine | round trip | plan age p50 | joint acceleration RMS | pelvis tilt p95 | falls |
|--------|-----------:|-------------:|-----------------------:|----------------:|------:|
| vla-hip | 64 ms | 160 ms | 27.3 rad/s² | 10.8° | 0 of 4 (0 of 8 over all runs) |
| vla.cpp ROCm | 177 ms | 280 ms | 46.8 rad/s² | 12.9° | 1 of 4 (16.6 s, as the lunge began) |
| vla.cpp CPU, 8 threads | 379-527 ms | 680-780 ms | 44.8 rad/s² | 15.1° | 2 of 4 (7.0 and 25.0 s) |

- ROCm: each chunk is planned from an observation 280 ms old, and the
  controller switches to the next one further into the chunk (token 14
  against vla-hip's 8), where two chunks planned from different moments and
  different noise agree less. A small jump every 0.2 s: 71% more joint
  acceleration. That the jumps cause it is inferred from the mechanism; the
  log does not keep the tokens.
- CPU: 1.3-1.7 answers a second, each 0.4-0.5 s late, so for 33-66% of the
  time the plan is used up and the controller holds the last token. In the
  2 s before each fall the plan was used up 62-63% of the time. vla.cpp's
  CPU engine is the numerical reference itself, so the falls are timing, not
  wrong answers.

Source: [gr00t-sonic.md](gr00t-sonic.md#the-web-page-and-three-engines-in-the-same-loop).

### Why is vla-hip's GPU 33% busy and vla.cpp ROCm's 85%, on the same model?

**In short:** busy percent is the share of time the GPU has work, not how
well it is used; at 5 Hz it is the time per call over 200 ms, and vla-hip's
call is about three times shorter.

| engine | GPU time per call | estimate | measured |
|--------|------------------:|---------:|---------:|
| vla-hip | about 61 ms inference + 5 ms rendering | 66 / 200 = 33% | 32.5% |
| vla.cpp ROCm | about 175 ms + 2 ms | 177 / 200 = 88% | 85% |

The busier GPU also draws more: 49 W package power against 80 W. vla.cpp's
ROCm backend is ggml's general GPU path; vla-hip has kernels for this chip
and for small batches (GEMMs for 40-row DiT steps, epilogue fusion, flash
attention, one HIP graph per call). On the LIBERO GR00T N1.7 checkpoint:
69 ms against 210 ms.

Source: [roofline.md](roofline.md) (GR00T N1.7);
[gr00t-sonic.md](gr00t-sonic.md#the-web-page-and-three-engines-in-the-same-loop).

### Does 33% busy mean a lot of speed is left? Why did all the optimization not raise it?

**In short:** no: a faster call lowers busy percent at a fixed rate; the 67%
idle is room for more work, not for a faster call.

At 5 Hz, a 72 ms call was 36% busy, today's 66 ms is 33%, and a 55 ms one
would be 27%. To see how much faster one call can get, compare each phase
with its roofline floor (the time the bytes and FLOPs need at the chip's
measured bandwidth and rate): GR00T N1.7 on LIBERO measures 69.0 ms against
a 50 ms floor, about 72% of the roofline. What is left is hard to get (a
different weight split that would break bitwise equality in the DiT, a
rewritten data flow in the language prefix), which is why the optimization
rounds stopped at v0.3.1. The idle 67% is for more work: a higher call rate
(section 6) or a second model on the same GPU.

Source: [roofline.md](roofline.md), GR00T N1.7.

## 5. The model and its precision

### Is the model a GGUF? FP16 or quantized?

**In short:** a GGUF in BF16, not quantized: 6.3 GB, 1030 tensors, converted
from the checkpoint's safetensors with vla.cpp's converter.

| mode | weights | activations | switch | in the demo |
|------|---------|-------------|--------|-------------|
| default | BF16 | BF16, GEMMs accumulate in FP32 | none | yes |
| int8 DiT (W8A16) | the DiT's GEMM weights int8, quantized at load | BF16 | `VLA_HIP_EXPERT_I8=1` | no (section 6 measures it) |
| int8 DiT FFN only | the DiT FFN weights int8 | BF16 | `VLA_HIP_EXPERT_I8=1 VLA_HIP_GR00T_I8_FFN=1` | no; the PyTorch ROCm baseline's int8 scope |

The checkpoint is BF16, which has FP32's range. int8 is not written to the
file: one GGUF serves both modes. The chip has no FP8 instructions, so there
is no FP8 or FP4 mode.

Source: [gr00t-sonic.md](gr00t-sonic.md), sections 5 and 6.

### Is gfx1151's INT8 rate the same as BF16? Then does W8A16 help?

**In short:** the rates are the same, and W8A16 still helps, because the
gain comes from reading half the weight bytes, not from faster arithmetic.

| measured on gfx1151 | rate |
|---------------------|------|
| WMMA BF16 / FP16 | 48-50 TFLOP/s |
| WMMA IU8 to i32 | 49-51 TOP/s, the same: "INT8 only saves bytes" |
| DRAM read | 238-240 GB/s |

W8A16 does not use the INT8 instructions: the int8 weights are widened to
BF16 in registers and multiplied on the BF16 path. A robot call is one
observation, about 40 rows in the DiT, so its GEMMs wait on memory, and half
the bytes is close to half the time there:

| model | end to end, BF16 to int8 DiT | denoise |
|-------|------------------------------|---------|
| GR00T N1.7 (LIBERO, 2 views) | 69.0 to 53.5 ms | 38.3 to 22.5 ms |
| GR00T N1.7 G1 checkpoint, 4 steps | 59.6 to 43.5 ms | |
| VLA-JEPA (small DiT) | 47.5 to 46.1 ms | 6.4 to 5.1 ms |

The gain follows the quantized part's share of the time and whether it is
memory-bound; GR00T's DiT is both.

Source: [roofline.md](roofline.md); [gr00t-sonic.md](gr00t-sonic.md),
section 9.

### Would W8A8 be faster? What about accuracy? Can llama.cpp's GGUF tools do it?

**In short:** on gfx1151 little faster than W8A16, with more accuracy risk;
GGUF can carry W8A8 weights, but the compute has to be written in the engine.
Recorded for later, not planned.

- Speed: INT8 runs at BF16's rate, and a 40-row activation is small: a DiT
  FFN matrix (6144 x 1536) is 9.4 MB in int8, its 40-row BF16 input 123 KB.
  Making the activations int8 saves under 1% of the bytes. The one real gain
  is skipping the in-register widening of the weights, bounded by the gap
  between today's int8 time and the bandwidth floor (pi0.5's expert: 19.5 ms
  against about 13 ms), minus the cost of quantizing activations. W8A8 pays on
  GPUs whose INT8 rate is twice BF16 (CDNA, RDNA4), not in scope now.
- Accuracy: activations change with every input and have outliers; it needs
  SmoothQuant or a Hadamard rotation, calibrated on real data, and the error
  compounds over the 4 flow steps. W8A16 already sits at about 1.4 times
  BF16's distance on GR00T. W8A8 would have to pass the gate (cos, max|Δ|),
  the open-loop token error and the closed loop (LIBERO, the G1).
- Tools: llama.cpp's `llama-quantize` does not know the VLA architectures;
  vla.cpp's `quantize_gguf.py` (Q8_0 / Q4_0) is weight-only, another W8A16,
  of no use to vla-hip, which quantizes at load. vla.cpp's FoldQuant format is
  real W8A8 (int8 weights with per-row scales, Hadamard, SmoothQuant, dynamic
  per-token int8 activations; GR00T N1.7's LM and DiT), with CUDA and CPU
  kernels only. FoldQuant's integer sites are out of scope for vla-hip v0
  (AGENTS.md).

Source: [roofline.md](roofline.md); vla.cpp's `QUANTIZATION.md`.

### What do "4 steps" and "2 steps" mean?

**In short:** the number of denoising (flow) steps: how many times the DiT
runs to turn noise into a motion chunk. It is separate from BF16 or int8.

GR00T N1.7 reads the picture, the instruction and the state once (vision
encoder and language model), then starts from random noise (40 x 132) and
runs its 32-layer DiT N times, each pass correcting the chunk. Fewer passes:
less time, coarser in principle. On this checkpoint (engine, 2026-11-11):

| configuration | engine |
|---------------|-------:|
| BF16, 4 steps (the checkpoint's default, the demo) | 59.6 ms |
| BF16, 2 steps | 41.0 ms |
| int8 DiT, 4 steps | 43.5 ms |
| int8 DiT, 2 steps | 32.6 ms |
| int8 DiT FFN only, 2 steps (the PyTorch ROCm baseline's option) | 35.0 ms |

Open loop on the dataset, the motion-token error hardly moves: MSE 0.00242
and 71.4% on the recorded grid point (BF16, 4 steps) against 0.00210 and
70.3% (int8, 2 steps). `VLA_HIP_STEPS=2` sets the steps.

Source: [gr00t-sonic.md](gr00t-sonic.md), sections 6, 9 and 10.

## 6. How often to call the VLA

### Why does the demo call the VLA every 200 ms?

**In short:** the PyTorch ROCm baseline uses 5 Hz, which keeps the comparison
direct, and a 0.8 s chunk at 5 Hz leaves 0.6 s of slack; it is a parameter
(`run --hz`), not a limit.

The PyTorch ROCm baseline measures its loop at 2.5 and 5 Hz; matching it is what makes
64.6 against 123 ms a like-for-like number. Its PyTorch inference (123 ms)
would allow at most about 8 Hz. Any rate keeps the motion aligned in time,
since the controller picks tokens by the time since the observation.

### How fast could it go?

**In short:** about 14 Hz in BF16 and about 24 Hz with int8 DiT and 2 steps,
one call right after the other; above 50 Hz the controller could not use it.

A call is the camera rendering and the state (about 5 ms) and then the round
trip: 64 ms in BF16 with 4 steps, 37 ms with int8 DiT and 2 steps. The client
asks for the next chunk only when the last answer is in, so asked for 14 Hz,
BF16 answers 13.4 times a second, with the GPU 85% busy. the PyTorch ROCm baseline's 123 ms would allow about 8 Hz.

### Does a higher rate make the robot move better?

**In short:** it makes plans fresher, not motion smoother, and costs a lot of
power; BF16 at 5 Hz stays the demo's setting, int8 with 2 steps at 10 Hz is
the choice when reaction time matters.

Three rounds of the default script per setting, 2026-11-19
(`bench/gr00t_sonic_hz.sh`):

| setting | plan age p50 | joint acceleration RMS | package power | GPU busy | fell |
|---------|-------------:|-----------------------:|--------------:|---------:|-----:|
| BF16, 4 steps, 5 Hz | 160 ms | 23.8 | 49 W | 33% | 0/3 |
| BF16, 4 steps, 7.5 Hz | 120 ms | 27.3 | 66 W | 48% | 0/3 |
| BF16, 4 steps, 10 Hz | 107 ms | 46.5 | 81 W | 63% | 0/3 |
| BF16, 4 steps, 14 Hz | 100 ms | 36.2 | 88 W | 85% | 1/3 |
| int8 DiT, 2 steps, 10 Hz | 80 ms | 26.7 | 55 W | 37% | 0/3 |
| int8 DiT, 2 steps, 15 Hz | 60 ms | 30.4 | 73 W | 54% | 0/3 |

Each answer is a new sample from new noise and the controller switches to it
at once, so more answers mean more switches. A higher rate does not make the
motion faster either: the speed of a squat is in the tokens, balance in the
50 Hz controller. What it improves is how soon a new instruction or a push
shows up in the plan. Smoothing between chunks (real-time chunking and the
like) is not tried.

![six settings, four panels](img/g1_sonic_hz_chart.png)

Source: [gr00t-sonic.md](gr00t-sonic.md#how-often-to-call-the-vla).

## 7. Showing it elsewhere

### Can the release's zip be played on any computer?

**In short:** yes: it is a recording, played back in a browser, with no GPU,
network or install.

The zip (`vla-hip-g1-demo-v0.3.3.zip` on the
[v0.3.3 release](https://github.com/rocPAI-Forge/vla-hip.c/releases/tag/v0.3.3))
holds `index.html` and its videos: H.264 High, 1280x720, no external scripts,
styles or fonts. Things to know:

- unzip first; opening `index.html` from inside the zip finds no videos;
- keep the files together (relative paths);
- Chrome, Edge, Safari and Firefox on Windows and macOS play it; some Linux
  Firefox or Chromium builds lack H.264;
- a laptop or projector, 1000 px wide or more; phones are not a target;
- mail systems often block zips with HTML; use a drive or a USB stick;
- on a web server, it needs HTTP Range support (nginx, Apache; not Python's
  `http.server`) for the videos to seek.

### Does running it live need a Strix Halo?

**In short:** yes: vla-hip is built and checked for gfx1151 only.

The kernels are written for gfx1151's wave32 and WMMA (`HIP_ARCH=gfx1151`).
RDNA4 has different WMMA instructions and CDNA uses wave64 and MFMA; neither
is ported or checked. Other Strix Halo parts are gfx1151 too but have fewer
GPU compute units and are not tested, so their latency will differ. Options
for an event: bring a Strix Halo machine, show this one remotely, or replay
the zip.

### How do I set it up from scratch?

**In short:** one script on a Strix Halo with ROCm 7.2: about 25 minutes and
16 GB, mostly the checkpoint's download; then 4 minutes for the demo.

[g1-demo.md](g1-demo.md) goes from a fresh clone to the page:
`bench/gr00t_sonic_demo_setup.sh` checks the machine, builds vla-hip (and
vla.cpp, for the conversion and the optional comparison engines), fetches the
checkpoint, dataset, decoder, G1 model and tokenizer with their sha256,
converts the GGUF, and runs the demo. The run itself is real time; the page
is drawn afterwards.

Source: [g1-demo.md](g1-demo.md).

## 8. Cameras and real2sim2real

The measurements behind these answers, the potential issues and what is not
done yet: [g1-real2sim2real.md](g1-real2sim2real.md).

### How many cameras does a G1 have, and how many does the simulation?

**In short:** a G1 has one camera, a RealSense D435i (RGB and depth), and a
MID-360 lidar, both in the head; the simulation has three virtual cameras, of
which the model sees one, on the pelvis.

The pelvis camera (`ego`) is the VLA's only image. A free camera behind the
robot draws the videos' third-person view. The G1 model file has a
`head_camera` that nothing uses. The G1's head sensors serve perception;
balance runs on the joint encoders and the IMU. The G1's configuration is
Unitree's published one, not checked on hardware.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#3-cameras).

### Is the pelvis camera there to tell whether the robot is level?

**In short:** no; it is the VLA's image input, and levelness comes from the
gravity direction in the state, which on a robot comes from the IMU.

The VLA's state ends in the gravity direction; GEAR-SONIC reads the pelvis
angular velocity and gravity direction of the last 10 frames. The picture
shows some tilt as a side effect, and nothing uses it for that.

### A G1 has no pelvis camera: why does the model want one?

**In short:** the checkpoint's training images were rendered in simulation
from a virtual pelvis camera; no frame came from a real camera.

GR00T is a vision-language-action model and needs an image; the dataset's
author (`wsagi/SONIC-VLA-BonesSeed-V2`) replayed motion-capture motions
through GEAR-SONIC in physics and recorded a pelvis view of a grey scene
with each frame. GEAR-SONIC itself uses no camera. On a G1, GEAR-SONIC alone
needs none; the VLA on top needs one image per call.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#2-the-chain-real-then-simulation-then-real).

### Should a real G1 get a pelvis camera, to match?

**In short:** it fixes the view and not the content: a real room is still a
scene the model has not seen.

A pelvis camera 15 cm ahead of the pelvis, level, 60° vertical, 640x480
matches the training pose. A garage photo from about pelvis height still
raised the open-loop token error by 72% and made the lunge shallow. A fixed
demo site can add a grey backdrop and a floor like the training one; beyond
that, the model needs images from the real camera, or randomized ones from
simulation, to be fine-tuned on.

### Does the model care what the image shows?

**In short:** yes: any scene it has not seen raises its token error by
50-100%, while another frame of the training scene raises it 14%.

Open loop over 216 dataset samples with only the image replaced: uniform
grey +54%, a garage photo +72%, black +92%, a desk photo +100%. `stand` and
`jump on one leg` hardly change; the lunge changes most.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#open-loop-only-the-image-replaced).

### Does a wrong image make the robot fall, or not do what it is told?

**In short:** it does not make it fall; it changes how motions are done (the
lunge comes out shallow), and the walk's late starts are not the image's
doing.

Closed loop, 87 runs: falls 1 of 37 with the training view and 1 of 50 with
images or scenes it had not seen, both in the lunge; deep lunges 18 of 37
against 6 of 50 (p = 0.0002); late walks 4 of 19 against 4 of 20 in the 20
against 20 runs (p = 1).

### Where do realistic images for the simulation come from?

**In short:** CC0 indoor HDRI panoramas and photographed floors (Poly Haven,
ambientCG) as the skybox and floor; later, the demo site itself.

Panoramas become the skybox's six faces and the view turns with the robot;
floor photos give perspective; textured boxes give parallax. MuJoCo
rasterizes, so it is not a camera image either. The demo site as a 360°
panorama and floor photos would be the real2sim step for a given place;
Gaussian splatting or NeRF the most realistic, with a separate renderer.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#closed-loop-realistic-scenes).

### Why does "walk" sometimes not start?

**In short:** when the robot has come to rest before the instruction, it
usually marches in place for 5-10 s before walking off: 9 of 10 such runs
against 4 of 47 others.

The VLA switches at once (its tokens move to walking from the first call);
the body steps in place. Asked 1 s after the lunge, 2 of 19 were late; 4 s
(the default), 4 of 19; 7 s, 7 of 19. It happens with the training view and
has nothing to do with the camera or the engine. Not tested yet: a 1-2 s
stand before "walk" over more runs, and asking again after 3 s.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#walk-onset-from-rest).

### What does this mean for a physical G1?

**In short:** judge by the task, not only by falls; fix the visual data
before the robot; and expect the walk onset issue on the robot too.

Per instruction: onset, depth or distance, style, against a baseline from
the same session, about 20 runs each (three runs misled twice here). Test
balance on a gantry and decisions in simulation. Randomize the scenes in
simulation or use the robot's camera, and fine-tune. Watch "walk" at run
time and ask again if nothing moves.

Source: [g1-real2sim2real.md](g1-real2sim2real.md#6-guidance-for-sim2real).
