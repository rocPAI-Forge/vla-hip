# pi0.5 latency: vla-hip vs FlashRT, NVIDIA and VLA-HWBench

Measured on Strix Halo gfx1151 (Ryzen AI Max+ 395, Radeon 8060S, ROCm 7.2).
All vla-hip rows were refreshed on 2026-11-08 on `68e3208` (v0.2.2's code;
pi0.5's kernels are those of 2026-11-05): each is the median of three 50-call
runs (stage columns: 20-call `--phase` runs), with no other process on
`/dev/kfd` and the GPU idle for 15 s before each run (`bench/ab.sh -s pi05` in
the v0.2.2 release session and `-s pi05-shapes` on the same binary three
hours later). The 2026-11-05 rows (`5862f02`), the 2026-11-01 rows
(`9b57272`) and the build before them, `ba2cc82`, timed in an A/B session
that alternated the two, are kept as references
([below](#same-shape-10-denoise-steps--10-actions)). FlashRT gfx1151
numbers are local measurements from the FlashRT project (2026-10-22,
`baaf5398`); NVIDIA numbers are FlashRT's published results, and VLA-HWBench numbers come from
VLA-HWBench's tables. Neither was remeasured here.

## Summary

FlashRT's published NVIDIA numbers use a 13-token prompt (the task text only)
with 2×224 cameras, 10 denoise steps and 10 actions. At that shape vla-hip
runs pi0.5 in **124 ms BF16** (P95 128 ms) and **112 ms with int8 expert
weights**. FlashRT's HIP path on the same machine takes 219 ms (1.76× slower);
FlashRT FP8 on Jetson AGX Thor takes 40.7 ms (3.0× faster than vla-hip). At
the 574 prefix rows of FlashRT's own VLA-HWBench run on Thor, vla-hip takes
126 ms BF16 / 114 ms int8 against FlashRT's 72.8 / 47.9 / 44.4 ms in FP16 / FP8 /
NVFP4.

The gap to NVIDIA sits in vision and prefix, which are compute-bound: they
run 2.7× and 3.6× slower than Thor FP8. gfx1151 has no FP8 WMMA and its IU8
WMMA runs at the BF16 rate, so lower precision cannot close that part. The
denoise phase streams weights and is at parity once they are 1 byte: 25.0 ms
with int8 expert weights here vs 24.5 ms for Thor FP8's decoder.

Under 100 ms at 10 denoise steps is out of reach with kernel work. At the
13-token prompt the BF16 roofline floor is ~84 ms, so 100 ms would need ~84% of
roofline in every phase; vla-hip runs at ~68% today. At 144 tokens the floor
alone is ~100 ms.

VLA-HWBench ran LeRobot's PyTorch pi0.5 on a Ryzen AI Max+ PRO 395, the same
gfx1151 chip. Its fastest configuration there (torch.compile, 10 actions, the
prompt padded to 200 tokens) takes 347 ms. vla-hip runs the same work in
152 ms BF16 and 140 ms with int8 expert weights, 2.3× and 2.5× faster; see
[VLA-HWBench](#vla-hwbench-lerobot-pytorch-on-the-same-chip).

## Matching the work: how to compare with other platforms

A latency from another runtime or chip says something about vla-hip only
when both ran the same work: the same image slots, prompt length, denoise
steps and action horizon. Every vla-hip row on this page reruns the other
side's shape, and each comparison lists what still differs (hardware,
precision, checkpoint, timer).

### What sets the latency

- **Vision** runs SigLIP once per image slot, 256 tokens per 224×224 slot,
  about 8.5 ms a slot. The prompt does not change it.
- **Prefix** runs Gemma-2B over all image tokens and the prompt, so its row
  count is 256 × slots + prompt tokens. Its GEMMs work on 64- or 96-row
  tiles, and the cost moves in steps of tiles: with 2 slots, 13 to 62 prompt
  tokens (525 to 574 rows) cost the same, 144 tokens (656 rows) about 17 ms
  more, 200 tokens (712 rows) about 26 ms more. Padding counts like real
  tokens unless the runtime drops it.
- **Denoise** runs the action expert over the action rows once per step and
  reads all its weights each time (622 MB BF16, 311 MB with int8 expert
  weights), so it scales with the steps and the weight bytes. 50 actions
  instead of 10 add 7-8 ms; a longer prefix adds a little through the
  attention to its K/V.
- **Precision** sets the compute rate and the bytes: FP8 or NVFP4 on NVIDIA
  against BF16 here. gfx1151 has no FP8 WMMA, and int8 expert weights only
  shrink the denoise reads.
- **Host and power:** pi0.5 runs eagerly here, about 2,300 launches per
  call, and host CPU load or the ~117 W package cap lower the GPU clock
  ([Graph capture](#graph-capture)).

### What each case matches

The prompt lengths that appear on this page, and where they come from:

| Prompt | Tokens | Prefix rows | Used by |
|--------|-------:|------------:|---------|
| BOS + task text + newline | 13 | 525 | FlashRT's Thor / RTX numbers. Their OpenPI `pi05_libero` checkpoint does not put the state in the prompt. |
| `Task: …, State: <8 bins>;\nAction: ` | ~51 | ~563 | vla-hip's GGUF as vla.cpp's LIBERO client and `python/vla_hip.py` tokenize it; the test fixture has 50 |
| FlashRT's own prompt in VLA-HWBench's FlashRT run on Thor | 62 | 574 | VLA-HWBench's FlashRT rows (its Table 15: 574 prefix tokens) |
| the same template, state padded to 32 dims before binning | 144 | 656 | FlashRT's local LeRobot checkpoint (`lerobot/pi05_libero_finetuned_quantiles_v044`) |
| LeRobot's prompt padded to its maximum length | 200 | 712 | VLA-HWBench's LeRobot runs; VLA-HWBench puts a fifth of the 712 prefix rows down to padding |

The `bench/ab.sh` cases behind the vla-hip rows (set `pi05` for the first
three, `pi05-shapes` for the rest; `_i8`: int8 expert weights):

| Case | Slots | Prompt tokens (prefix rows) | Steps × actions | Matches | Still differs |
|------|------:|-----------------------------|-----------------|---------|---------------|
| `pi05_10x50`, `pi05_10x10`, both also `_i8` | 2 | 50 (562) | 10 × 50, 10 × 10 | vla-hip's LIBERO prompt; vla.cpp's CPU engine on the same inputs | nothing against vla.cpp: same GGUF, inputs and noise |
| `pi05_t13_10x10`, `_i8` | 2 | 13 (525) | 10 × 10 | FlashRT's published NVIDIA numbers (Thor, RTX 5090) and FlashRT on this chip | checkpoint, FP8 / NVFP4, CUDA Graph replay, timer |
| `pi05_t62_10x10`, `_i8` | 2 | 62 (574) | 10 × 10 | VLA-HWBench's FlashRT run on Thor | hardware; FP16 / FP8 / NVFP4 |
| `pi05_t144_10x10`, `_i8`; `pi05_t144_10x50` | 2 | 144 (656) | 10 × 10, 10 × 50 | FlashRT on this chip, with its LeRobot checkpoint | checkpoint (same architecture); FlashRT's timer also covers pre- and postprocessing |
| `pi05_t200_10x10`, `_i8` | 2 | 200 (712) | 10 × 10 | VLA-HWBench's "FlashRT workload" on LeRobot PyTorch, on this chip and on Thor | LeRobot masks its padding where vla-hip runs 200 real ids (the same compute); VLA-HWBench's timer adds 0.8 ms of host work |
| `pi05_3v_t200_10x50`, `_i8` | 3 | 200 (968) | 10 × 50 | VLA-HWBench's LeRobot LIBERO setup, on this chip and on Thor | as above; the third slot repeats the first view |
| `pi05_5s_10x10`, `pi05_t144_5s_10x10`, both also `_i8` | 2 | 50 (562), 144 (656) | 5 × 10 | no other run: the "fewer steps" lever ([below](#can-10-denoise-steps-go-under-100-ms)) | it changes the model's output |
| `pi05_10x50_phase`, `pi05_t13_10x10_phase`, `pi05_t144_10x10_phase`, `pi05_t200_10x10_phase` (the last two also `_i8`) | 2 | as above | as above | the stage tables: [Thor FP8](#where-the-time-goes-vs-thor-fp8) and VLA-HWBench's Table 15 | eager calls with events at the stage boundaries, which each runtime draws differently |

### How the inputs are built

`bench/ab.sh` builds the inputs it needs from the 50-token fixture
`tests/data/pi05_2v` (two views, state and noise) into `.cache/ab_inputs`.
Longer prompts repeat the fixture's ids up to the length (`pi05_2v_62`,
`pi05_2v_144`, `pi05_2v_200`), the 13-token prompt is Thor's ids
(`pi05_2v_13`), and a third slot copies the first view (`pi05_3v_200`). The
token and slot counts match the other side, and the compute depends on
nothing else. Only the fixture's own prompt gives meaningful actions: vla-hip's
GGUF (`vrfai/pi05-libero-gguf`, converted from `lerobot/pi05_libero_base`)
takes the state in the prompt, which the other prompts lack.

### What each side's timer covers

| | vla-hip | FlashRT gfx1151 | NVIDIA (FlashRT published) | VLA-HWBench |
|-|---------|-----------------|----------------------------|-------------|
| Checkpoint | `pi05-libero.gguf` (vrfai, from `lerobot/pi05_libero_base`) | `lerobot/pi05_libero_finetuned_quantiles_v044` | OpenPI `pi05_libero`; Orin uses `pi05_droid` | LeRobot 0.6.1's pi0.5 |
| Cameras | 2 × 224×224 (3 slots: the first view copied) | 2 × 224×224 | 2 cameras | one LIBERO-10 observation: two 256×256 images; 2 or 3 image slots |
| Denoise steps | 10 (GGUF `pi05.num_steps`) | 10 | 10 | 10 |
| Actions | 10 (`VLA_HIP_CHUNK=10`) or 50 (GGUF default); 7 real of 32 padded dims | 10×7 or 50×7 | 10×7 | 10 or 50 |
| Prompt tokens | 13 (Thor's ids), 50 (fixture), or 62 / 144 / 200 (fixture ids tiled) | 13 or 144 | Thor: 13 (`examples/thor/pi05.py`, no state); 5090: task text, no state | 200 (LeRobot's padding); FlashRT on Thor its own 62 |
| Precision | BF16; opt-in int8 expert weights | BF16 | FP8 / NVFP4 | LeRobot's (SigLIP in FP32); FlashRT FP16 / FP8 / NVFP4 on Thor |
| Graph | none (pi05 runs eagerly) | no full-model graph | steady-state CUDA Graph replay | eager or torch.compile on this chip; FlashRT and TensorRT on Thor only |
| Runs | first call + 3 warmups + 50 timed; 15 s idle before each run, median of 3 runs | 3 warmups + 50 (13 tok: 30) timed | Thor 200 + 1000; 5090 30 + 200 | 20 warmups + up to 100 timed |
| Timer | host wall clock around `vla_hip_predict`: input upload, compute, action download | host wall clock around `model.predict()`: preprocessing, transfer, compute, decoding, download | steady-state call | host observation to host action chunk (0.8 ms of it CPU pre- and postprocessing on this chip) |
| Statistic | P50 / P95, linear interpolation | P50 / P95, numpy | P50 (P95 where published) | median |

### Before quoting a number from elsewhere

1. **Image slots**, empty or padded ones included, and their resolution: they
   set the image tokens, 256 per 224×224 slot.
2. **Prompt tokens as the model sees them**, padding included: with the slots
   they give the prefix rows. A row count that lands in other GEMM tiles than
   an existing case needs a case of its own.
3. **Denoise steps and action horizon.**
4. **Precision** of vision, LM and action expert, and which weights are
   quantized.
5. **Timer boundaries:** the model call alone, or observation to action chunk
   with pre- and postprocessing and transfers.
6. **Statistic and run length:** P50, mean or median; warmups; how many
   timed calls (30 instead of 50 gives a P50 up to ~8 ms lower here, under
   the power cap); idle time before a run.
7. **Graph replay or eager launches**, and the host CPU load (this APU's CPU
   and GPU share package power and memory bandwidth).
8. **Same chip or not.** A run on this chip (FlashRT gfx1151, VLA-HWBench's
   Halo rows) compares implementations; another chip compares platforms,
   hardware and precision included.

Then add the shape to `bench/ab.sh` (a `make(...)` line in its input block,
a case in the `pi05-shapes` set) and quote the vla-hip number with what
still differs, as the tables below do.

The other models' external comparisons follow the same rules:

- **SmolVLA** against VLA-HWBench's LeRobot runs on this chip: 3 camera
  slots, LeRobot's 48-token padded prompt, 50 actions, 10 steps; case
  `smol_3v` (`.cache/ab_inputs/smol_3v_48`: the `rand2v` ids repeated to 48,
  the third view a copy of the first), in
  [smolvla.md](smolvla.md#vs-lerobot-pytorch-on-the-same-chip-vla-hwbench).
- **GR00T N1.7** against VLA-HWBench (the authors' PyTorch on this chip,
  FlashRT on Thor): VLA-HWBench ran a horizon of 16 actions, vla-hip runs
  the GGUF's 40 (`gr00t_2v`), so the DiT has 41 rows per step here against
  17 there; [roofline.md](roofline.md#reference-points) sets the stages side
  by side.
- **VLA-JEPA** has only vla.cpp's CPU engine to compare with, on the same
  inputs.

## Same shape: 10 denoise steps × 10 actions

| Hardware | Runtime | Precision | Graph | Prompt | P50 ms | P95 ms | vs vla-hip BF16, same prompt |
|----------|---------|-----------|-------|--------|-------:|-------:|------------------------------|
| **gfx1151** | **vla-hip** | **BF16** | no | 13 tok | **124.1** | 128.5 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 13 tok | 112.3 | 117.6 | 1.10× faster |
| gfx1151 | FlashRT, run here by the FlashRT project | BF16 | no | 13 tok | 218.76 | 220.78 | 1.76× slower |
| Jetson AGX Thor | FlashRT, published by FlashRT | FP8 | yes | 13 tok | 40.71 | — | 3.0× faster |
| Jetson AGX Thor | FlashRT, published by FlashRT | NVFP4 + FA4 | yes | 13 tok | 20.33 | — | 6.1× faster |
| RTX 5090 | FlashRT, published by FlashRT | FP8 | yes | task text | 13.10 | 13.18 | 9.5× faster |
| RTX 5090 | FlashRT, published by FlashRT | NVFP4 | yes | task text | 8.75 | 8.78 | 14× faster |
| gfx1151 | vla-hip | BF16 | no | 50 tok | 125.8 | 130.0 | |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 50 tok | 113.1 | 118.9 | |
| **gfx1151** | **vla-hip** | **BF16** | no | 62 tok (574 rows) | **125.7** | 130.6 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 62 tok (574 rows) | 113.9 | 119.5 | 1.10× faster |
| Jetson AGX Thor | FlashRT, run by VLA-HWBench | FP16 / FP8 / NVFP4 | yes | 574 rows | 72.8 / 47.9 / 44.4 | — | 1.7× / 2.6× / 2.8× faster |
| gfx1151 | vla-hip | BF16 | no | 144 tok | 142.7 | 147.8 | 1.0× |
| gfx1151 | vla-hip | BF16 + int8 expert | no | 144 tok | 130.1 | 137.2 | 1.10× faster |
| gfx1151 | FlashRT, run here by the FlashRT project | BF16 | no | 144 tok | 264.93 | 267.45 | 1.86× slower |
| Jetson AGX Orin | FlashRT (`pi05_droid`) | BF16 / INT8 W8A8 | — | — | 193 / 124 | — | different checkpoint |

The 574-row rows match the prefix that FlashRT ran on Thor in VLA-HWBench
(10 actions, two image slots, its own unpadded prompt): 2 × 256 image tokens
plus 62 prompt tokens.

On 2026-11-05 `5862f02` gave P50s of 124.0 / 112.3 ms (BF16 / int8) at 13
tokens, 125.4 / 113.7 at 50, 127.1 / 113.8 at 62 and 143.1 / 130.5 at 144,
and on 2026-11-01 `9b57272` 124.3 / 112.5, 125.4 / 113.6, 126.5 / 113.9 and
142.0 / 130.4. In that A/B session, alternating the two builds under the
same protocol, the build before (`ba2cc82`) gave
129.7 / 117.5 ms at 13 tokens, 130.6 / 118.7 at 50, 131.7 /
119.2 at 62 and 148.0 / 135.1 at 144. A 50-call p50 depends on how many calls
finish before the package reaches its ~117 W cap, and idle runs reach it
later: back to back, without the idle time, `6dee57a` measured 134.3 / 122.6
(13 tokens), 135.0 / 124.7 (50), 135.9 / 124.9 (62) and 153.1 / 142.4 ms (144)
on 2026-10-28.

## 50-action horizon (the GGUF default)

| Runtime | Prompt | P50 ms | P95 ms |
|---------|--------|-------:|-------:|
| vla-hip BF16 | 144 tok | 150.2 | 156.8 |
| vla-hip BF16 | 50 tok | 133.0 | 138.4 |
| FlashRT BF16, run here by the FlashRT project | 144 tok | 317.62 | 319.25 |

At the matched prompt vla-hip is 2.1× faster here. Going from 50 to 10
actions saves vla-hip 7-8 ms (5-6%) and FlashRT 52.7 ms (17%). The FlashRT page
notes that 50 actions fall outside its native small-M (M ≤ 48) GEMM and
decoder GQA (Q ≤ 16) kernels and fall back to hipBLASLt / SDPA; vla-hip's
packed expert GEMM covers up to 192 rows natively.

## VLA-HWBench: LeRobot PyTorch on the same chip

[VLA-HWBench](https://arxiv.org/html/2610.34717v2) (NUS and 0G Labs) times
18 VLA models stage by stage on a Jetson AGX Thor and on a Ryzen AI Max+ PRO
395 (40 CUs, the same gfx1151 chip; ROCm 7.2, PyTorch 2.14). Every
configuration sees one LIBERO-10 observation: two 256×256 images, the state and
the instruction. The timer runs from the host observation to the host action
chunk, over 20 warmups and up to 100 timed calls, and VLA-HWBench reports the
median. pi0.5 runs on LeRobot 0.6.1, which pads the prompt to 200 tokens. On the
AMD platform only torch.compile is available; VLA-HWBench runs FlashRT and
TensorRT on Thor only.

Same work, 10 denoise steps, ms:

| Shape | VLA-HWBench, Halo, eager | VLA-HWBench, Halo, torch.compile | vla-hip BF16 | vla-hip int8 expert | vla-hip vs VLA-HWBench's torch.compile |
|-------|----------------:|------------------------:|-------------:|--------------------:|-------------------------:|
| 10 actions, 2 image slots, 200-token prompt (712 prefix rows; VLA-HWBench's "FlashRT workload") | 631 | 347 | 152 | 140 | 2.3× / 2.5× |
| 50 actions, 3 image slots, 200-token prompt (968 rows; LeRobot's LIBERO setup) | 781 | 442 | 215 | 202 | 2.1× / 2.2× |

On Thor the first row goes from 318 ms eager to 128 ms compiled, then 72.8 ms on
FlashRT FP16, 47.9 ms on FP8 and 44.4 ms on NVFP4. FlashRT runs it without
LeRobot's padding, at 574 prefix rows. At those 574 rows (62 prompt tokens)
vla-hip takes 125.7 ms BF16 and 113.9 ms int8: FlashRT on Thor is 1.7×
faster in FP16, 2.6× in FP8 and 2.8× in NVFP4. The second row is 405 ms
eager and 159 ms compiled on Thor.

Stages of the first row (VLA-HWBench Table 15; vla-hip `--phase`, median of 3 runs):

| Stage | VLA-HWBench, Halo, torch.compile | vla-hip BF16 | vla-hip int8 expert | VLA-HWBench, Thor, FlashRT NVFP4 | Time / bound: VLA-HWBench Halo, vla-hip BF16, VLA-HWBench Thor |
|-------|------------------------:|-------------:|--------------------:|-------------------:|---------------------------------------------|
| Vision | 123.6 (FP32) | 17.2 | 17.1 | 5.66 (FP8) | 8.4×, 2.3×, 3.7× |
| Prefix | 115.9 | 97.1 | 96.5 | 15.20 (574 rows) | 2.4×, 2.0×, 3.7× |
| Denoise, per step | 8.09 | 3.70 | 2.50 | 1.92 (FP8) | 3.3×, 1.5×, 1.6× |
| End to end | 347 | 152 | 140 | 44.4 | |

The bound is max(F/P, W/B), with VLA-HWBench's F and W (vision 439.7 GFLOP;
prefix 2896.8 GFLOP and 3964 MB; one denoise step 636 MB of BF16 weights) and
its peaks (59.4 TFLOP/s BF16, derived from the CU count and clock, and
256 GB/s). Against the measured ~46 TFLOP/s and ~235 GB/s, vla-hip's ratios
are lower.

- **Vision, 7.2×.** LeRobot runs the SigLIP tower in FP32, which has no WMMA
  on RDNA 3.5; vla-hip runs it on BF16 WMMA.
- **Prefix, 1.2×.** Both are compute-bound, at 42% (PyTorch) and 50%
  (vla-hip) of the 59.4 TFLOP/s peak, and the prefix is 64% of vla-hip's call
  here. vla-hip's prefix GEMMs run at 63–79% of the ~46 TFLOP/s that WMMA
  sustains at the package power cap, which is where the rest of the gap to the
  59.4 TFLOP/s peak goes. Dropping LeRobot's padding (50 tokens, 562 rows)
  brings vla-hip's prefix to ~72 ms.
- **Denoise, 2.2× (int8: 3.2×).** Each step reads its weights once. vla-hip
  BF16 runs at 1.5× the weight-read bound, close to FlashRT on Thor (1.6×).
- **Actions.** VLA-HWBench finds that torch.compile flips a pi0.5 gripper
  command on the AMD platform (max|Δ| 2.0 vs eager, worst cosine 0.967), and
  that FlashRT NVFP4 on Thor has a worst cosine of 0.934 vs its FP16 output. vla-hip's
  gate against the vla.cpp CPU reference, with the same noise, is at worst
  cosine 0.99994 and max|Δ| 1.75e-2 over 8 inputs in both modes.

vla-hip rows: `68e3208` (v0.2.2's code, 2026-11-08), p50 of 50 calls with
the GPU idle for 15 s before each run, median of 3 runs; the stage columns
are 20-call `--phase` runs (at 712 rows the prefix attention keeps the pair
kernel). On 2026-11-05 `5862f02` gave 152.6 / 140.8 and 215.8 / 203.1 ms. In
an alternating A/B session under the same protocol on 2026-11-01, `ba2cc82`
gave 158.5 / 145.8 and 223.4 / 211.6 ms against 152.5 / 141.4 and
215.7 / 203.5 for `9b57272`. Back to back, without the
idle time, the p50 is higher, since more calls run after package power
reaches the ~117 W cap: 165 / 154 and 227 / 216 ms on `6dee57a`. For the same
reason a 30-call run gives a p50 up to ~8 ms lower than a 50-call one. The 200-token prompt is 200
real ids (the fixture tiled) instead of padding plus a mask, which costs the
same compute. The third image slot is a copy of the first view. vla-hip's
timer leaves out CPU preprocessing and postprocessing, which VLA-HWBench
measured at 0.8 ms on the AMD platform.

## Where the time goes vs Thor FP8

| Phase | Thor FlashRT FP8 | vla-hip BF16, 13 tok | vla-hip BF16, 144 tok | vla-hip int8 expert, 144 tok | vla-hip BF16 / Thor (13 tok) |
|-------|-----------------:|---------------------:|----------------------:|-----------------------------:|-----------------------------:|
| Vision (SigLIP, 27 layers) | 6.3 | 17.1 | 17.1 | 17.2 | 2.7× |
| Prefix (Gemma-2B, 18 layers) | 19.8 | 70.6 | 87.6 | 87.3 | 3.6× |
| Denoise (18 layers × 10 steps) | 24.5 | 36.5 | 36.9 | 25.0 | 1.5× (int8: 1.02×) |
| End to end | 44 (current 40.71) | 124.1 | 142.7 | 130.1 | 3.0× |

vla-hip: `--phase` events at the vision / prefix / denoise boundaries, 10 ×
10, 20-call runs on `68e3208` (2026-11-08), median of 3; 2026-11-05 on
`5862f02` gave 17.2 / 71.3 / 36.4 ms at 13 tokens and 2026-11-01 on
`9b57272` 17.1 / 71.1 / 36.4; back to back on `6dee57a`,
before the wide ViT GEMM: vision 22.5–22.8 ms, prefix 71.2 at 13 tokens and
87.6 at 144. End to end from the table above. Thor: FlashRT `docs/optimization-details.md` §2.1, from an
earlier 44 ms run whose encoder sequence is 522 (a 10-token prompt).

- **Vision and prefix are compute-bound.** Their ratio tracks matrix
  throughput: FP8 on Thor vs BF16 here. The prefix GEMMs run at 29–36 TFLOP/s,
  63–79% of the ~46 TFLOP/s that BF16 WMMA sustains on random data at the
  ~117 W package power cap. Int8 activations would not help: IU8 WMMA runs at
  the BF16 rate on gfx1151.
- **Denoise is weight-streaming.** Thor reads 1-byte FP8 weights at 273 GB/s;
  gfx1151 reads ~235 GB/s, so int8 weights land at parity and BF16 weights
  (2 bytes) at 1.5×.

## Graph capture

vla-hip's pi05 path has no HIP graph yet; FlashRT's gfx1151 numbers have none
either, and the NVIDIA numbers replay CUDA Graphs. On gfx1151 a graph node
costs ~1.75 µs vs ~1.94 µs per stream launch (`bench/roofline/hw_probe.hip`),
so capturing the ~2,300 kernels of one inference would save at most ~0.5 ms.
The ~4 ms launch floor shrinks only with fusion.

Measured with a model that has both paths (2026-11-04, v0.1.0; `./vla-hip
--bench 30` p50 / p95 after 15 s of idle GPU; the load is 32 shell busy
loops, the host's thread count):

| run | CPU idle | 32 busy CPU threads |
|-----|---------:|--------------------:|
| pi0.5, eager (2 views, 10×50) | 132.8 / 137.3 ms | 250.7 / 252.9 ms (+89%) |
| GR00T N1.7, HIP graph (2 views) | 73.0 / 73.4 ms | 119.4 / 120.1 ms (+64%) |
| GR00T N1.7, eager (`--no-graph`) | 73.2 / 73.6 ms | 123.1 / 126.6 ms (+68%) |

With the CPU idle the graph saves 0.2 ms, as the launch costs predict. With
the CPU saturated it saves 3.7 ms (3%), the eager launches now waiting for
CPU time, but the graph run is itself 64% slower: the APU's CPU and GPU
share the package power. During pi0.5 inference `rocm-smi` reads ~84 W of
socket package power in both cases, with the GPU clock at ~2340 MHz when the
CPU is idle and ~1150 MHz when it is busy. A pi0.5 graph would therefore buy
~0.4% on an idle host and about 2-3% on a saturated one, against one
captured graph per geometry (views, prompt length, which varies with the
state bins, chunk size, and the frame-cache path). On a robot computer the
bigger lever is keeping host CPU load off the inference APU.

Nor does a graph lower vla-hip's own CPU use. While a prediction runs the
process keeps two cores busy with or without one (GR00T N1.7: 1.97 cores
replaying the graph, 1.75 eager), and the time goes to waiting, not
launching. The calling thread spins until the GPU is done (HIP's default
active wait). The other core is a thread of the ROCm runtime. Under direct
dispatch, HIP's default on Linux since ROCm 4.4, the calling thread writes
the AQL packets itself and command completion comes back through callbacks:
ROCclr registers 2-3 `hsa_amd_signal_async_handler`s per prediction, and
ROCr's `AsyncEventsLoop` (`libhsa-runtime64`) waits for them with
`AMDKFD_IOC_WAIT_EVENTS`. Each wait passes `last_event_age` 1 for an event
whose age in KFD is already higher, so KFD counts it as fired and returns at
once; it writes the age back, and the next wait passes 1 again (gdb on the
ioctl, ROCm 7.2.1). That is about 96,000 waits of ~3 µs in a run of 10
predictions, against 8 GPU interrupts per prediction, mostly kernel time.
Neither thread costs anything while the GPU is idle. `VLA_HIP_BLOCKING_SYNC=1`
makes the calling thread sleep on an interrupt
(`hipDeviceScheduleBlockingSync`). `AMD_DIRECT_DISPATCH=0`, a ROCm runtime
variable read when the process initializes HIP, brings back one queue thread
per stream that submits the commands and waits for them itself; no callbacks
are registered and the polling stops (3,816 ioctls in a whole 10-prediction
run, 395 µs on average). The outputs stay bitwise identical with the first
alone and with both (36 of 36, `tests/bitwise.sh`). CPU time per prediction
over its latency (2026-11-04; `time ./vla-hip --bench 130` less
`--bench 30`, per call), and the p50 change from the default:

| run | default | `VLA_HIP_BLOCKING_SYNC=1` | and `AMD_DIRECT_DISPATCH=0` |
|-----|--------:|--------------------------:|----------------------------:|
| SmolVLA, HIP graph (1 view) | 2.00 cores | 1.03 | 0.08 |
| GR00T N1.7, HIP graph (2 views) | 1.96 cores | 1.05 | 0.09 |
| pi0.5, eager (2 views, 10×50) | 1.95 cores | 1.02 | 0.14 |
| p50, CPU idle (`bench/ab.sh`, all three sets) | | −0.9 to +0.5% | −2.4 to +1.4% |
| p50, 32 busy CPU threads (single runs) | | +2 to +6% | +31 to +144% |

On an idle CPU the pair even speeds pi0.5 up by 0.8–2.4%: its power-capped
prefix runs ~2.5 ms faster, presumably on package power the spinning cores
no longer draw, and its eager denoise ~1 ms slower; its p95 rises by
1–2.3 ms. With every hardware thread busy, `AMD_DIRECT_DISPATCH=0` alone costs
SmolVLA 109%, GR00T N1.7 34% and pi0.5 4% (p95 +28%); with 16 or 30 busy
threads the pair costs 0.5–4.4%.

`VLA_HIP_BLOCKING_SYNC=1` is the setting to use: it costs little under every
load measured and rests on a standard HIP call. `AMD_DIRECT_DISPATCH=0` is not
a recommendation. ROCm 7.2.1 deprecates it; it still works there, and the
queue-thread path is still in the develop branch of ROCm's CLR, but a later
release may drop it, and it slows inference down badly once the CPU is
saturated. On ROCm 7.2 it is worth a try only where the robot's other
software leaves a few hardware threads free.

The polling is a ROCr bug, not vla-hip's. Four queue signals share one KFD
event, and `AsyncEventsLoop` compacts its event list for the wait without
compacting the matching ages, so a pending completion handler's event goes in
with a stale age and every wait returns at once (a minimal HIP program that
keeps one stream busy shows the same thread at ~90% of a core). ROCr commits
c06ea68a5 and 78b874d460 fix it in TheRock 10.0 and later, not in ROCm
7.2.x. With both applied to ROCm 7.2.1's ROCr, GR00T N1.7 under
`VLA_HIP_BLOCKING_SYNC=1` uses 0.09 cores per prediction at the same p50,
without `AMD_DIRECT_DISPATCH=0`. The backport request is
[ROCm/rocm-systems#15004](https://github.com/ROCm/rocm-systems/issues/15004).
Every other number in these docs uses HIP's defaults, direct dispatch and
spinning waits.

## Can 10 denoise steps go under 100 ms?

All rows eager, 10 actions:

| Denoise steps | Prompt | Expert weights | P50 ms | P95 ms | Roofline floor ms |
|--------------:|--------|----------------|-------:|-------:|------------------:|
| 10 | 13 tok | BF16 | 124.1 | 128.5 | ~84 |
| 10 | 13 tok | int8 | 112.3 | 117.6 | ~71 |
| 10 | 50 tok | BF16 | 125.8 | 130.0 | ~90–94 |
| 10 | 50 tok | int8 | 113.1 | 118.9 | ~77–81 |
| 10 | 144 tok | BF16 | 142.7 | 147.8 | ~98–102 |
| 10 | 144 tok | int8 | 130.1 | 137.2 | ~85–89 |
| 5 | 50 tok | BF16 | 107.2 | 110.6 | ~74–77 |
| 5 | 50 tok | int8 | 101.1 | 105.3 | ~67–71 |
| 5 | 144 tok | BF16 | 123.1 | 128.7 | ~82–86 |
| 5 | 144 tok | int8 | 117.1 | 123.6 | ~75–79 |

Floors add the per-op roofline (WMMA at 48.8 TFLOP/s nominal or ~46
sustained, DRAM 235 GB/s) and the launch floor. Vision is ~10 ms. The prefix
is 43 ms at 13 tokens, 47–49 ms at 50 and 54–58 ms at 144. Denoise is ~27–30
ms BF16 or ~14–17 ms int8 per 10 steps, and launches ~4 ms per 10 steps. The
13-token floors come from the FlashRT session's roofline (80.0 ms BF16, 66.7 ms
with int8 expert weights) plus the launch floor.

At 144 tokens no BF16 kernel set gets under 100 ms: the floor is already ~100
ms. At 13 tokens it is ~84 ms, so 100 ms would need ~84% of roofline in every
phase. vla-hip reaches ~68% (BF16) and ~63% (int8) today. The prefix runs at
60–68% of its floor because of the power cap and the LDS / VALU work that shares the SIMD
with WMMA. Its GEMMs work in 64- or 96-row tiles, so 13 to 62 prompt tokens
(525–574 rows) fill the same 576 rows and cost about the same.

Levers, measured at 10 actions unless marked:

| Lever | Δ P50 | Kind |
|-------|------:|------|
| Prompt 144 → 50 tokens | −16.9 ms | input |
| Prompt 50 → 13 tokens (timing only for this GGUF) | −1.7 ms (same GEMM tiles) | input |
| Int8 expert weights | −12 to −13 ms | quantization, opt-in; LIBERO success as BF16's on all four suites ([pi05.md](pi05.md#libero-closed-loop)) |
| 10 → 5 denoise steps | −18.6 ms | model behaviour |
| Frame cache, every 2nd call reuses the prefix ([pi05.md](pi05.md#frame-cache-prefix-reuse)) | 93.9 ms mean per call at 144 tokens (full 151, reused 36.5; before the wide ViT GEMM) | stale observation on the reused calls |
| Kernel work done on 2026-10-28: one-buffer prefix GEMM tiles, one-wave prefix attention | −1.6 to −3.7 ms (same-session A/B) | bitwise |
| Kernel work done on 2026-11-01: ViT GEMMs on the wide GEMM, qkv bias / fc1 GELU in its epilogue | −4 to −8 ms (same-session A/B) | bitwise |
| Further kernel work: prefix attention at 144–200 tokens, norm fusion | −1 to −3 ms (estimate); the prefix sits at the power cap | mostly bitwise |
| HIP graph capture | ≤ −0.5 ms with the host CPU idle, ~2-3% with it saturated (GR00T N1.7 measures −0.2 / −3.7 ms; [Graph capture](#graph-capture)) | none |

At 5 steps with int8 and a 50-token prompt it is 101.1 ms. The frame cache brings the mean per call
under 100 ms, but every other chunk then acts on the previous observation; the
latency of a fresh observation does not change. Getting a fresh observation
under 100 ms at 10 steps needs changes outside the kernels:

- fewer or smaller image tokens, since vision and prefix scale with the
  2 × 256 image tokens;
- overlapping inference with action execution: with action chunks, latency
  only has to stay below the executed part of the chunk (executing 10 actions
  at 50 Hz takes 200 ms). FlashRT's asynchronous runners do this and drive
  vla-hip through `python/vla_hip.py` ([python.md](python.md)). With
  10-action chunks at 20 Hz, no control step waited for the model after the
  first chunk and no action had to be repeated. Temporal fusion keeps up to
  ~30 Hz with 10-action chunks, VLASh to 50 Hz;
- hardware with FP8 or a higher BF16 rate.

## Other published pi0.5 numbers (shapes differ)

| Hardware | DRAM | Runtime / precision | Latency | Notes |
|----------|------|---------------------|---------|-------|
| Jetson AGX Orin 64 GB | 204 GB/s | TensorRT FP16 → ZETIC | 215 → 77 ms | [ZETIC](https://zetic.ai/demos/pi-orin/) |
| Jetson AGX Thor | 273 GB/s | openpi JAX, unoptimized | 714 ms | FlashRT comparison |
| Jetson AGX Thor | 273 GB/s | PyTorch BF16 / TensorRT FP8 / FP8 + NVFP4 | 132 / 54 / 49 ms | [Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/) |
| RTX 4090 | 1008 GB/s | openpi default, **5** denoise steps | 76 ms | [Yotta Labs](https://www.yottalabs.ai/post/vla-inference-gpu-benchmarks) |
| RTX 4090 | 1008 GB/s | LeRobot PyTorch / torch.compile | ~200 / ~40 ms | FlashRT comparison |
| RTX 5060 Ti / L40 | 448 / 864 GB/s | FlashRT FP8 | 41.4 / 26.6 ms | FlashRT community table |
| RTX 5090 | 1792 GB/s | Triton VLA | 26.6 ms | arXiv 2510.26742 |
| H100 / B300 | HBM | openpi JAX | 44.2 / 35.9 ms | Yotta Labs |
| AMD Instinct MI350X | HBM | FlashRT FP8 | 16.4 ms | FlashRT |

At equal BF16 precision and similar DRAM bandwidth, gfx1151 sits between
Orin (FlashRT 193 ms) and Thor (PyTorch 132 ms).

## Reproduce

```bash
make HIP_ARCH=gfx1151 -j$(nproc)
G=/home/amd/HF-MODELS/pi05/pi05-libero.gguf
D=$(mktemp -d)
cp tests/data/pi05_2v/{image0.rgb,image1.rgb,state.f32,noise.f32} "$D"/
# Thor's 13-token prompt: BOS + "pick up the black bowl and place it on the plate" + newline
python3 -c "import numpy as n; n.array([2,18075,908,573,2656,14581,578,2040,665,611,573,8811,108], n.int32).tofile('$D/tokens.i32')"
# or FlashRT gfx1151's 144 tokens: tile the fixture ids
#   python3 -c "import numpy as n; n.resize(n.fromfile('tests/data/pi05_2v/tokens.i32', n.int32), 144).astype(n.int32).tofile('$D/tokens.i32')"
# or 62 (the 574 prefix rows of FlashRT's VLA-HWBench run on Thor), or
# VLA-HWBench's 200 (LeRobot's padded length): replace 144 with 62 or 200;
# for its 3 image slots add a third view: cp tests/data/pi05_2v/image0.rgb "$D"/image2.rgb
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 50          # P50 / P95
VLA_HIP_CHUNK=10 ./vla-hip --gguf $G --inputs "$D" --bench 20 --phase  # per-phase ms
# VLA_HIP_EXPERT_I8=1: int8 expert weights; VLA_HIP_STEPS=5: 5 denoise steps;
# --inputs tests/data/pi05_2v: the 50-token fixture
# every vla-hip row above, 3 runs each with 15 s idle, medians:
bench/ab.sh -w 3600 -s pi05,pi05-shapes ./vla-hip
```

P50 moves by about ±2 ms between sessions. Min sits 10–12 ms below P50: the
GPU holds ~2.44 GHz until package power reaches ~117 W, then settles near
2.25 GHz. Other GPU jobs on the machine move the numbers far more; check
`lsof /dev/kfd` before measuring.

Sources: FlashRT gfx1151 JSON in FlashRT `results/gfx1151_pi05_20261022/`
(`pi05_libero_native_h10.json`, `pi05_libero_native_h50.json`, commit
`baaf5398`); the 13-token vla-hip console log and token ids in the llm-wiki
evidence `my-projects/flashrt/evidence/2026-10-22/pi05-roofline/`. NVIDIA:
FlashRT `README.md`, `docs/thor/pi05.md`, `docs/pi05_prefix_nvfp4.md`,
`examples/blackwell/README.md`, `docs/deployment_orin.md`,
`docs/optimization-details.md`. GGUF provenance: the
[vrfai/pi05-libero-gguf](https://huggingface.co/vrfai/pi05-libero-gguf) model
card. VLA-HWBench: [arXiv 2610.34717v2](https://arxiv.org/html/2610.34717v2),
Tables 3, 7, 9, 12, 14 and 15.

The numbers of this page, with the four models against vla.cpp's CPU engine,
what v0.2.2 changed and SmolVLA's and GR00T N1.7's VLA-HWBench rows, are one
report:
[perf/vla-hip-performance-2026-11-08-en.pdf](perf/vla-hip-performance-2026-11-08-en.pdf)
and [.html](perf/vla-hip-performance-2026-11-08-en.html), in Chinese without
the `-en`. Both are rendered from the Cursor canvases
[canvas/vla-hip-performance-2026-11-08-en.canvas.tsx](canvas/vla-hip-performance-2026-11-08-en.canvas.tsx)
and [canvas/vla-hip-performance-2026-11-08.canvas.tsx](canvas/vla-hip-performance-2026-11-08.canvas.tsx)
with `tools/canvas_export/export.sh` (its header says what it needs):

```bash
tools/canvas_export/export.sh report docs/canvas/vla-hip-performance-2026-11-08-en.canvas.tsx \
    docs/perf/vla-hip-performance-2026-11-08-en \
    "vla-hip: current performance and the platforms it is compared with (2026-11-08)" en
```

The report of 2026-11-05 (`5862f02`, before v0.2.2's kernel changes) stays as
published:
[perf/vla-hip-performance-2026-11-05-en.pdf](perf/vla-hip-performance-2026-11-05-en.pdf),
from [canvas/vla-hip-performance-2026-11-05-en.canvas.tsx](canvas/vla-hip-performance-2026-11-05-en.canvas.tsx)
and [canvas/vla-hip-performance-2026-11-05.canvas.tsx](canvas/vla-hip-performance-2026-11-05.canvas.tsx).
An older canvas holds the VLA-HWBench and FlashRT tables with the 2026-10-28
data: [canvas/vla-hwbench-halo-baseline.canvas.tsx](canvas/vla-hwbench-halo-baseline.canvas.tsx).
Cursor renders a canvas only from its managed directory: copy the file to
`~/.cursor/projects/<workspace>/canvases/` on the machine that runs the agent
(the remote host under Remote SSH) and open it there.
