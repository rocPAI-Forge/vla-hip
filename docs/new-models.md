# New models: plan

Chinese: [new-models-zh.md](new-models-zh.md). Written 2026-11-17, before any
of the work; each section is updated when its model lands.

Status (2026-12-06): **v0.4.0** ships the whole batch, TurboVLA, VLA-Adapter,
XR0, XR1 and X-VLA, together with two models outside this plan: LingBot-VA (a
world-action model, in v0.4.0-rc1 already) and LingBot-VLA-V2 (after rc1, with a
RoboTwin 2.0 closed loop). X-VLA was deferred from v0.4.0-rc1 and landed on
2026-12-06. Where a model fell short of its plan, its section says so under
**Status**.

Five models join the current four (SmolVLA, pi0.5, GR00T N1.7, VLA-JEPA), one
at a time, the one with the least new work first. Each is vla-hip's own HIP
graph on the existing kernels; the engines named below are where the numbers
are checked, not code to port. Each model reaches the bar the current four
meet before the next one starts (the checklist at the end).

| # | Model | Weights | Structure | New to vla-hip | Reference |
|---|-------|---------|-----------|----------------|-----------|
| 1 | TurboVLA | `vrfai/turbovla-libero-gguf`, 0.86 GB f32 (about 215M parameters), one checkpoint for all four suites | DINOv3 ViT-B/16 over 2 views, BERT-base over the instruction, 6 bi-attention fusion layers each with a text enhancer, a 3-layer ACT decoder with 12 learned queries; one forward pass, no denoising | DINOv3 (RoPE, registers), BERT (post-LN), the bi-attention fusion | vla.cpp `src/models/turbovla.cpp` |
| 2 | VLA-Adapter | `vrfai/vla-adapter-libero-gguf`, 2.78 GB, LIBERO-Object only | DINOv2 + SigLIP towers at 224 px, Qwen2.5-0.5B (24 layers, 896 wide, 14 q / 2 kv heads) with 64 action queries, a 24-block bridge-attention head, an 8-step chunk; one pass | DINOv2 (LayerScale, CLS and 4 registers), the bridge attention and its tanh gate | vla.cpp `src/models/vla_adapter.cpp`, `src/modules/dual_tower.h` |
| 3 | Xiaomi-Robotics-0 (XR0) | `XiaomiRobotics/Xiaomi-Robotics-0-LIBERO`, 9.45 GB BF16 (about 4.7B), one checkpoint for all four suites | Qwen3-VL-4B: GR00T N1.7's vision tower unchanged (24 layers, 1024 wide, deepstack 5 / 11 / 17, merger out 2560), 36 LM layers (2560 wide, 32 q / 8 kv heads x 128, interleaved MRoPE 24/20/20, theta 5e6); a 16-layer DiT (1024 wide) over [sink, state, 30 actions] that cross-attends to the K/V of LM layers 20-35; 5 Euler steps t = 0 -> 1 | Little: the tower, the LM and the DiT pieces are GR00T N1.7's and VLA-JEPA's at other sizes; the per-layer K/V cross-attention is pi0.5's pattern | Embodied.cpp `models/xr0.cpp`, anchored once to the upstream PyTorch |
| 4 | Xiaomi-Robotics-1 (XR1) | `XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa` (also `-RoboCasa365`, `-VLABench`), 10.1 GB BF16 (about 5B); no LIBERO checkpoint | XR0's Qwen3-VL-4B unchanged; the DiT 36 layers (1024 wide), layer i reading LM layer i's K/V (a Mixture-of-Transformers); 5 Euler steps; 60-dim state and actions (mobile manipulation); 3 views at 256 px | Next to nothing after XR0: the DiT depth and its K/V start come from the config | Upstream PyTorch (`XR1.py`, transformers 4.57.1); Embodied.cpp's XR0 path if it runs the checkpoint |
| 5 | X-VLA | `2toINF/X-VLA-Libero`, 3.52 GB f32 (about 0.9B), one checkpoint | Florence-2 DaViT (4 stages, depths 1/1/9/1, dims 256-2048, window 12; strided convs, depthwise 3x3 convs, window attention alternating with channel attention), a 12-layer BART encoder (post-LN), a 24-block soft-prompted transformer (1024 wide) with domain-aware linears, 10 flow steps, a 30 x 20 chunk in ee6d | All of DaViT (conv stages, depthwise convs, window and channel attention), BART; on the client, ee6d actions with LIBERO's absolute controller | Embodied.cpp `models/xvla.cpp`, anchored once to the upstream PyTorch |

XR0 comes before X-VLA although it is five times larger: it needs little new
code, X-VLA needs a new vision tower and a new action space on the client.
XR1 follows XR0 directly: XR0 proves the Qwen3-VL-4B and DiT path against
LIBERO and a C++ reference, and XR1 then needs a new benchmark and protocol
more than new kernels.

## References and weights

**TurboVLA, VLA-Adapter:** as for the current four. vla.cpp's CPU engine
(`vla-oracle`) is the gate's reference and its ROCm build the GPU column of
the latency row; the GGUFs are vrfai's. `tools/oracle.c` already goes through
vla.cpp's C API, so they need input sets and the arch dispatch, not a new
oracle.

**XR0, X-VLA:** vla.cpp does not run them. Proposed:

- Weights: Embodied.cpp's converters (`scripts/convert_xr0_to_gguf.py`,
  `scripts/convert_xvla_to_gguf.py`) at a pinned commit (`156bed1`, 2026-10-17)
  from a pinned revision of each upstream Hugging Face snapshot, consumed as
  they write them: no format of our own.
- Gate reference: Embodied.cpp's CPU path on the same inputs (its
  `tools/xr0_parity.cpp`, `tools/xvla_parity.cpp`), checked once against the
  upstream PyTorch (its `scripts/parity_xr0_reference.py`,
  `scripts/parity_xvla_reference.py`), so that the reference is itself tied
  to the original. The gate stays cosine and `max|delta|`, as for the others.
- Latency row: Embodied.cpp's CPU engine, and a ggml HIP build of it if it
  builds (its custom kernels are CUDA and belong to Cosmos3 and LingBot; to
  be checked for these two).
- AGENTS.md: the scope lists each with its reference, and "Reporting a
  model" says that Embodied.cpp's engines stand in where vla.cpp has none.
- If vla.cpp adds one of them, its reference moves to vla.cpp.

**XR1:** neither vla.cpp nor Embodied.cpp lists it. Embodied.cpp's XR0
converter takes the DiT's K/V start as the LM depth less the DiT depth (0 for
XR1) and the action and state widths from the config, so its XR0 path may
convert and run XR1's checkpoint as it is; one conversion will tell. If it
does, it is the gate's reference as for XR0; if not, the reference is
Xiaomi's PyTorch (`xr1/mibot/models/VLA/XR1.py` with transformers 4.57.1) on
the CPU, and the weights come from Embodied.cpp's XR0 converter extended for
whatever differs.

## 1. TurboVLA

- **Graph:** BERT reruns only when the instruction changes (cached, as
  pi0.5's prefix is), then DINOv3 for each view, the fusion, the ACT decoder:
  one graph per prediction, captured as a HIP graph.
- **Tokenizer:** WordPiece with the vocabulary in the GGUF, in C, so the CLI
  and the servers need nothing new.
- **Precision:** the GGUF is f32. Default BF16 weights like the other
  models, checked against the f32 CPU reference; `vk_gemm_f32` is there if a
  part needs f32 to pass.
- **Expectation:** GEMMs 768 wide over a few hundred tokens, so launches and
  small kernels dominate; the HIP graph and fused epilogues are the levers.
  vla.cpp takes 5.8 ms on an RTX 3090 with f16 weights, 31.8 ms on an RX 9060
  XT. Target: under 10 ms, a policy rate above 100 Hz.
- **int8:** the plan guessed it would probably not pay at 215M parameters. That
  guess was never measured, and the roofline builder has no int8 variant.
- **LIBERO:** 2 views at 256 px, replay 12, all four suites.
- **Status:** done (gate, ledger [docs/turbovla.md](turbovla.md), LIBERO on all four
  suites, vla.cpp CPU and ROCm columns). Not met: the latency target. Measured
  10.8 ms against 10 ms; the fusion GEMMs run in f32, and a BF16 path is a
  recorded future change. int8 was not implemented; the plan's guess (parameter
  count) was not tested.

## 2. VLA-Adapter

- **Towers:** SigLIP-so400m/14 at 224 px is pi0.5's tower; DINOv2-L/14 is
  new (CLS and 4 register tokens dropped after the blocks, LayerScale).
- **LM:** Qwen2.5-0.5B, causal, GQA, NeoX RoPE: the kernels exist.
- **Head:** 24 bridge-attention blocks (8 heads x 112) that read each LM
  layer's states: self-attention over the action queries, attention to the
  task and vision states scaled by tanh of a learned gate; new composition,
  existing GEMMs and attention.
- **int8:** LM and head GEMMs W8A16, as for the action experts. Not implemented:
  the ledger's int8 cells are n/a because nothing was built or measured.
- **LIBERO:** vrfai publishes only the LIBERO-Object GGUF. Spatial, Goal and
  LIBERO-10 were converted locally from the upstream Pro finetunes (see below).
  The closed loop (2026-11-18/19) is in [docs/vla-adapter.md](vla-adapter.md#libero-closed-loop).
- **Status:** done for four suites (gate, ledger, vla.cpp ROCm and CPU columns,
  LIBERO against vla.cpp's CPU engine). int8 from the plan is not implemented (see above).

### The other LIBERO suites

The engine does not limit the suite. `vrfai/vla-adapter-libero-gguf` was
converted from the LIBERO-Object finetune only. Spatial, Goal and LIBERO-10
come from `VLA-Adapter/LIBERO-Spatial-Pro`, `LIBERO-Goal-Pro` and
`LIBERO-Long-Pro`, converted with vla.cpp's
`scripts/convert_vla_adapter_to_gguf.py` (2026-11-18) to
`vla-adapter-libero-spatial.gguf`, `vla-adapter-libero-goal.gguf` and
`vla-adapter-libero-long.gguf`. Each file's `vla_adapter.statistics_json`
holds one key (`libero_spatial_no_noops`, `libero_goal_no_noops`,
`libero_10_no_noops`), so the engine's default (the first key) selects it
and `VLA_ADAPTER_UNNORM_KEY` is not set.

The client's proprio normalizer is separate from the GGUF: it reads
`--stats-json`, the suite's `dataset_statistics.json`. `bench/libero.sh` is
run with `STATS` pointing at that file. The tokenizer and prompt template stay the Object checkpoint's
(`VLA_ADAPTER_PROMPT_TPL` in vla.cpp's `eval/client/vla_cpp_client.py`)
for every suite.

A forward on the existing front set (the Object prompt, not a suite image)
against vla.cpp's CPU engine: Spatial cos 0.999988, `max|delta|` 9.3e-3;
Goal cos 0.999994, `max|delta|` 4.9e-3; Long cos 0.999989, `max|delta|`
1.8e-3. All inside the gate bar. That checks the converted weights and the
statistics parse. It is not a per-suite gate. The closed loop, one run per
suite: Spatial 196/200 on both engines, Goal 195/200 on both, LIBERO-10
191/200 (vla-hip) and 183/200 (vla.cpp CPU). vla.cpp published no number for
these three suites.

## 3. Xiaomi-Robotics-0

The engine is `src/xr0.c`. It loads `xr0.gguf` and `xr0-mmproj.gguf` beside
it (`VLA_XR0_MMPROJ` overrides the mmproj). The vision tower is the Qwen3-VL
tower GR00T N1.7 runs, with the mmproj's F16 convs folded into the patch
GEMM and tanh-approximate GELU in the mergers (clip's `FFN_GELU`). The LM is
36 Qwen3-VL layers; deepstack is added after layers 0-2; the post-RoPE K and
raw V of layers 20-35 stay resident. The DiT is not GR00T's: 16 layers, 1024
wide, queries `[sink, state, 30 actions]`, one attention over `[LM K/V |
self K/V]` (the prefix is fully visible, the 32 queries are causal), adaLN
from each layer's table plus a timestep embedding, tanh-approximate GELU in
the projectors, 5 Euler steps from t = 0, then `mean + std * a`.

`tests/run_gate_xr0.sh` scores eight sets (one synthetic, seven recorded from the
LIBERO runs; 2 views, 256 px) against Embodied.cpp's CPU `xr0-parity`. On
2026-11-20, worst case over the eight, BF16 is cosine 0.9999981 and
max|delta| 7.9e-3 over all 32 dims; int8 DiT (`VLA_HIP_EXPERT_I8=1`) is
0.9999923 and 7.7e-3. Graph and eager match bitwise in all of them.

- **Tokenizer:** `vla_hip.Xr0Tokenizer` in `python/vla_hip.py`, next to the
  pi0.5 tokenizer. Qwen chat template, one `<|image_pad|>` per merged 2x2
  patch (LIBERO's 256 px: 64 per view).
- **Ledger:** [docs/xr0.md](xr0.md). BF16 p50 84.5 ms, int8 DiT 78.5 ms, against Embodied.cpp CPU 1174.7 ms. Floor 56.4 ms; the LM read is already near it, so this pass does not change kernels. LIBERO, 200 episodes per suite and run on 2026-11-20, two noise seeds plus Embodied.cpp's CPU engine through the same client: BF16 785 and 782 of 800, int8 DiT 778 and 779, CPU 783; per suite in [docs/xr0.md](xr0.md#libero).
- **LIBERO:** `python/xr0_libero.py`, launched by `ARCH=xr0 bench/libero.sh`.
  vla.cpp's client has no xr0 arch, so this process renders the suite, builds
  the prompt and calls the engine. Native 256 px, both views rotated 180
  degrees, relative control, replay 10 of the 30-step chunk, official step
  caps (spatial 220, object 280, goal 300, libero_10 520). The initial noise
  is torch Philox in bf16, CUDA when that torch has it and CPU otherwise, so
  a CPU torch build does not reproduce the published CUDA-seeded rates.
  `--noise-seed N` is the second seed, `--oracle` serves Embodied.cpp's CPU
  engine through the same client (`tools/xr0_oracle.cpp`), `--record DIR`
  saves requests for `bench/noise_floor.py`.
- **int8:** the DiT GEMMs only, W8A16. The LM stays BF16.
- **Status:** done. Not done from the plan: a ggml HIP build of Embodied.cpp was
  not checked, so there is no ROCm column; the latency row is Embodied.cpp's CPU engine only.

## 4. Xiaomi-Robotics-1

The engine is XR0's `src/xr0.c`, reading `xr1.*` keys (arch `xr1`; its mmproj
is `xr1-mmproj.gguf`, `VLA_XR0_MMPROJ` overrides). Neither vla.cpp nor
Embodied.cpp has XR1, so the weights are `tools/convert_xr1_to_gguf.py`'s (an
extension of Embodied.cpp's XR0 converter) and the gate's reference is the
checkpoint's own PyTorch model on the CPU in f32 (`tools/xr1_reference.py`).
Ledger: [docs/xr1.md](xr1.md).

- **Graph:** XR0's, with the DiT 36 layers deep and layer i attending to
  [LM layer i's K/V, its own K/V] (the K/V start 0 instead of 20), no norms
  after the residuals, 60-dim state and action projections (zero-padded to 64
  for the packed GEMMs), an output head 1024 -> 1024 -> 60, 3 views (192 image
  tokens). Every LM layer's K/V stays resident for the 5 steps.
- **Gate:** `tests/run_gate_xr1.sh`, 8 synthetic sets (3 views, 257 tokens),
  BF16 and int8 DiT. Worst case, cosine 0.9999951 and max|delta| 4.1e-3; graph
  and eager bitwise.
- **Expectation, from the bytes read:** about 80-100 ms BF16 and 65-80 ms with
  the DiT in int8. Measured 145.9 ms and 132.3 ms (floor 80.6): the first
  measurement, 167.3 ms, found a cliff at 257 prompt tokens, where the LM GEMMs
  were chunked in two and read the weights twice (96.6 against 70.5 ms of
  prefix at 256); `vk_gemm_packed_mid` now takes up to 384 rows, bitwise, and
  the prefix is 73.4 ms. The rest of the gap is generic GEMM efficiency; see the
  ledger. Against the PyTorch model: 3089 ms f32 and 849 ms bf16 on the CPU.
- **Protocol:** `python/xr1_server.py` serves Xiaomi's length-prefixed socket
  protocol (`deploy/server.py`'s), so their own client and processor drive
  vla-hip unchanged (`tests/test_xr1_server.py`).
- **Tokenizer:** none of ours: the client's HF processor builds the chat
  template, the image patches and the normalized state; the server hands the
  prompt ids to the engine and cuts `pixel_values` back into the 3 u8 views.
- **Closed loop:** no LIBERO checkpoint. RoboCasa v0.2 (24 kitchen tasks,
  robosuite and MuJoCo; Xiaomi's checkpoint and client, published 74.2%, README
  74.5%) takes LIBERO's place: `bench/xr1_robocasa.sh` runs their
  `eval_robocasa/main.py` unmodified against the server. The assets are not
  downloadable from this machine's network at the official URL; the ledger
  says which mirror they came from and how they were checked. RoboCasa365 and
  VLABench later if wanted.
- **Result:** 25 episodes per task (seeds 0-24), 24 tasks, two noise seeds:
  BF16 72.3% and 70.5%, int8 DiT 73.0% and 69.3% (857 and 854 of 1200
  pooled, 71.4% and 71.2%) against the published 74.2%: 2.9 points lower,
  1.6 standard errors of one run, not distinguishable on a quarter of the
  seeds. Noise floor on 50 recorded requests against the PyTorch f32 model:
  arm max|delta| 2.0e-3 (BF16) and 2.7e-3 (int8), a noise draw 1.6e-1.
  Details and the reduced scope in [docs/xr1.md](xr1.md#results).
- **Status:** done on RoboCasa, in place of LIBERO (there is no LIBERO checkpoint).
  Not done: RoboCasa365 and VLABench (later, if wanted). No ROCm column, and no
  Embodied.cpp reference: the reference is the checkpoint's PyTorch model on the CPU.

## 5. X-VLA

- **Status:** done on 2026-12-06 (after v0.4.0-rc1, deferred from it on
  2026-12-03): engine `src/xvla.c`, gate against Embodied.cpp's `xvla-parity`
  with F32 weights, ledger [docs/xvla.md](xvla.md), LIBERO client
  `python/xvla_libero.py` with absolute control. All of it in BF16: the
  arm lands 5e-4 to 8e-4 from the F32 reference, as far as Embodied.cpp's
  own BF16 path. Short of the plan: int8 DiT is slower than BF16 (122.1 against
  115.0 ms with the wide int8 GEMM written for it), and Embodied.cpp's HIP build was not
  timed.
- **DaViT:** strided convs (k7 s4, then k3 s2 three times; im2col and GEMM),
  a depthwise 3x3 conv before every attention and FFN, window attention
  (window 12, windows as batch) alternating with channel attention: new
  kernels.
- **BART:** 12 post-LN layers over 100 tokens (50 image tokens of the first
  view and 50 text tokens); LayerNorm and exact GELU exist.
- **Action transformer:** 24 pre-LN blocks, tanh GELU, domain-aware linears
  (one slice of the weights per embodiment), 10 flow steps; the gripper
  channels zeroed in the input and passed through a sigmoid at the end.
- **Precision:** the checkpoint is f32; Embodied.cpp keeps an open X-VLA
  BF16 numerical failure in its ledger, so parts may have to stay f32.
- **Client:** ee6d actions (10 values per row: position, 6D rotation,
  gripper) with LIBERO's absolute controller, replay of the whole 30-step
  chunk.

## Checklist for each model

From AGENTS.md, as for the current four:

- `engine.c` dispatches on the GGUF's `general.architecture`; the
  `vla_hip_*` API and the CLI unchanged.
- A gate script in `make test`: up to 8 input sets, BF16 and int8 where
  int8 exists, graph == eager bitwise, cosine and `max|delta|` against the
  reference CPU engine.
- Its input sets in `tests/bitwise.sh` (the bitwise check grows past 52
  outputs), `bench/ab.sh` with a row in `CASES` of `bench/perf_history.py`,
  `bench/vlacpp.sh` (or its Embodied.cpp counterpart), a `build_<arch>()` in
  `bench/roofline/roofline.py`.
- A ledger section: latency against the reference's CPU and GPU engines with
  the vision / prefix / action split, the reference GPU engine's distance
  from its CPU engine.
- README rows and LIBERO closed loop: four suites x 200 episodes, BF16 and
  int8 over two noise seeds, the reference engine through the same server
  (`--oracle`), published numbers where they exist; the noise floor on
  recorded requests.
- The Python servers (vla.cpp protocol) serve it.

## Version

The whole batch ships in one minor release, **v0.4.0**. A model joins that
release only after its gate passes and, where a closed loop exists, that
loop has been run. Models not verified by then wait for a later release.
v0.3.4's outputs stay bit for bit through every tag in the series.

Integration stays on one pre-release tag, `v0.4.0-rc1`, until the models
in this batch are in. rc1 is not one model: TurboVLA, VLA-Adapter, and the
models that follow them (XR0's engine is on this line) land on the same tag. A published tag is
never moved, so rc1 is cut once, when that set is ready to checkpoint, and
the notes list every model in it and the checks each one passed. A later
rc is only a follow-up checkpoint after that tag exists. The release checks
in AGENTS.md — clean build, `make test`, `tests/bitwise.sh` against the
previous tag, and a `bench/ab.sh` session recorded in `docs/perf/history.csv`
— run for the final v0.4.0. rc1 was cut on 2026-12-03 with TurboVLA, VLA-Adapter,
XR0, XR1 and LingBot-VA (a world-action model, outside the `vla_hip_*` API: its own
`lingbot-hip` and `liblingbot_hip.so`); it ran all of those checks, and `tests/bitwise.sh`
found the 52 outputs of v0.3.4's models bit for bit equal (README, Releases). X-VLA
is not in it; it came after, on `model/xvla`.

## Risks

- TurboVLA is small enough that host-side work and launches can dominate;
  its latency is measured end to end, tokenization included.
- VLA-Adapter has one suite's checkpoint on vrfai.
- XR0 and X-VLA rest on a younger reference; their clients need new
  preprocessing (XR0's chat template, X-VLA's ee6d and absolute control).
- XR1 may have no C++ reference at all, only Xiaomi's PyTorch, and its
  closed loop is a new benchmark (RoboCasa) with its own harness.
- LIBERO at four suites x 200 episodes x 2 seeds x 2 precisions is hours per
  model; XR0 the longest. RoboCasa for XR1 likewise.
- Licenses: TurboVLA's weights carry DINOv3's license; XR1's code and
  RoboCasa365 checkpoint are Apache-2.0; XR0's, X-VLA's and the other XR1
  checkpoints' to be read before their weights are named in the docs.
