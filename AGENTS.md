# AGENTS.md — vla-hip.c

HIP inference engine for Vision-Language-Action policies on AMD GPUs.
Sibling of h3-hip.c and FoundationStereo-hip.c: one tree, ROCm-only.

Correctness oracle and GGUF packaging live in
[VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp). Where vla.cpp
has no model, Embodied.cpp is the reference and its converter writes the
GGUF. Do not vendor ggml or chase a multi-backend runtime here.

## Scope

- **Models:** SmolVLA, pi0.5 (`pi05` GGUF arch), GR00T N1.7 (`gr00t_n1_7`,
  `vrfai/gr00tn1d7-libero-gguf`; oracle `src/models/gr00tn1d7.cpp`),
  VLA-JEPA (`vla_jepa`, `vrfai/vla-jepa-libero`; oracle
  `src/models/vla_jepa.cpp`; runs on GR00T N1.7's path in `src/gr00t.c`),
  TurboVLA, VLA-Adapter, Xiaomi-Robotics-0 (`xr0`, `src/xr0.c`; where
  vla.cpp has no oracle, Embodied.cpp's `xr0-parity` is the reference), and
  Xiaomi-Robotics-1 (`xr1`, the same `src/xr0.c`; neither project has it, the
  reference is the checkpoint's own PyTorch model, `tools/xr1_reference.py`), and
  LingBot-VLA-V2 (`lingbot_vla_v2`, `src/lingbot_vla2.c`; neither project has it:
  our converter `tools/convert_lingbot_vla2_to_gguf.py` as for XR1, the reference
  the upstream PyTorch policy in bf16, `tools/lingbot_vla2_reference.py`), and
  X-VLA (`xvla`, `src/xvla.c`, `2toINF/X-VLA-Libero` through Embodied.cpp's
  converter; Embodied.cpp's `xvla-parity` with F32 weights is the reference). Same
  `vla_hip_*` API; `engine.c` dispatches on `general.architecture`. LingBot-VA
  (`lingbot_va`, a world-action model) is not in that API: it has its own graph
  family (`src/lingbot.c`, `src/lingbot_vae.c`, `src/lingbot_t5.c`,
  `kernels/wam.hip`, `liblingbot_hip.so`, `lingbot-hip`), no vla.cpp support, and
  the checkpoint's own PyTorch code on the CPU (`python/lingbot_reference.py`)
  as reference; `docs/lingbot-va.md`.
- **GPU ISAs:** `gfx1151` (Strix Halo) first; CDNA (`gfx90a` / `gfx942`) when needed.
- **Weights:** consume vla.cpp / `vrfai` GGUF, or, where vla.cpp has none, the
  GGUF Embodied.cpp's converter writes. Do not invent a parallel format.
- **Numeric gate:** action cosine and `max|delta|` against `vla-cli` CPU on the
  same image, text, state, and seed. XR0 and X-VLA are scored the same way
  against Embodied.cpp's `xr0-parity` and `xvla-parity`.
- **WAM:** a second graph family (LingBot-VA). Do not share kernels with VLA.

## Build

`HIP_ARCH` is required on every build except `make clean` (same rule as
h3-hip.c):

```bash
make HIP_ARCH=gfx1151 -j$(nproc)
make HIP_ARCH=gfx1151 test   # kernel unit checks + numeric gate vs vla.cpp CPU
make clean
```

Any numeric change must keep `tests/run_gate.sh` (SmolVLA: BF16 and int8
expert, graph == eager bitwise, cos / max|delta| vs `ref.f32`),
`tests/run_gate_pi05.sh` (pi05: 8 input sets, BF16 and int8 expert, gripper
compared by sign; see `docs/pi05.md#gate`), `tests/run_gate_gr00t.sh`
(GR00T N1.7: 8 input sets, BF16 and int8 DiT, arm dims on all 40 steps,
gripper by sign, graph == eager bitwise) and `tests/run_gate_vlajepa.sh`
(VLA-JEPA: 8 input sets, BF16 and int8 DiT, arm dims on all 7 steps, gripper
by side of 0.5, graph == eager bitwise) passing, and likewise
`tests/run_gate_turbovla.sh`, `tests/run_gate_vla_adapter.sh` and
`tests/run_gate_xr0.sh` (XR0: 8 input sets, BF16 and int8 DiT, against
Embodied.cpp's CPU) and `tests/run_gate_xr1.sh` (XR1: 8 input sets, BF16 and
int8 DiT, against its PyTorch model on the CPU), `tests/run_gate_lingbot_vla2.sh`
(LingBot-VLA-V2: 8 input sets, BF16 and int8 expert, all 14 joints by value
against the upstream policy in bf16, graph == eager bitwise), `tests/run_gate_xvla.sh`
(X-VLA: 8 input sets, BF16 and int8 DiT, the 10 real dims against
Embodied.cpp's CPU with F32 weights, graph == eager bitwise), and for LingBot-VA
`tests/run_gate_lingbot.sh` (8 recorded sessions, BF16 and int8 FFN, arm distance as a
fraction of a noise draw's, gripper by sign), `tests/test_wam_attn`,
`tests/run_gate_lingbot_vae.sh` and `tests/run_gate_lingbot_t5.sh`. Performance ledgers: `docs/smolvla.md`, `docs/pi05.md`,
GR00T N1.7 and VLA-JEPA in `docs/roofline.md`, TurboVLA, VLA-Adapter and XR0
in `docs/turbovla.md`, `docs/vla-adapter.md`, `docs/xr0.md`, `docs/xr1.md`, `docs/lingbot-vla2.md`, `docs/xvla.md`, LingBot-VA in
`docs/lingbot-va.md`.

GR00T N1.7's GEAR-SONIC checkpoint (its gate `tests/run_gate_gr00t_sonic.sh`, in `make test` when its GGUF exists; scripts; Isaac-GR00T policy server) is documented on its own in `docs/gr00t-sonic.md`.

A change claimed bitwise must give the same outputs (132 as of X-VLA, 228 with LingBot-VA's eight recorded sessions; a model whose GGUF is missing is skipped on both sides) as the build before it
(`tests/bitwise.sh OUT REF`). One that is not also needs the noise-floor check
on recorded LIBERO requests (`bench/noise_floor.py`): new as far from vla.cpp
as old, and as far from old as from vla.cpp. Latencies for the ledgers come
from `bench/ab.sh` (alternating A/B, 15 s idle, median of 3) on a quiet
machine: `-w SECS` waits for other `/dev/kfd` users to leave; stop CPU-heavy
jobs such as vla.cpp's CPU engine by hand, since they share the memory
bandwidth.

After changing arch, always `make clean` before rebuilding.

## Reporting a model

Every model, and every model added later, reports two comparisons in the
same format, as rows of the README tables and in its ledger:

- **Inference latency against vla.cpp:** vla.cpp's CPU engine
  (`vla-oracle --bench 5`, its default 16 threads, mean) and its ROCm/HIP
  backend (`vla-oracle-rocm --bench 20`, mean), both from `bench/vlacpp.sh`
  (median of 3 runs), then vla-hip BF16 and vla-hip int8
  (`VLA_HIP_EXPERT_I8=1`) on the same inputs, end to end (HIP graph p50 from
  `bench/ab.sh`), with the speedups over both, for each camera count the
  ledger quotes. The ledger adds the vision / prefix / denoise split on both
  sides where vla.cpp times its phases, and how far the ROCm backend's actions
  land from the CPU reference, scored as the gate scores vla-hip's. Measure a
  table's vla.cpp columns in one `bench/vlacpp.sh` session.
- **LIBERO closed loop** (`bench/libero.sh`: vla.cpp's client and settings,
  all four suites, 200 episodes each): successes of vla-hip BF16 and int8 over
  two noise seeds, of vla.cpp's CPU engine through the same server
  (`--oracle`), and vla.cpp's published numbers where they exist; plus the
  engines' action distance on recorded requests next to a noise draw's
  (`bench/noise_floor.py`).

Examples: SmolVLA in `docs/smolvla.md`, GR00T N1.7 and VLA-JEPA in
`docs/roofline.md`. A new model also gets its gate script in `make test`, its
input sets in `tests/bitwise.sh`, `bench/ab.sh` and `bench/vlacpp.sh`, and a
`build_<arch>()` in `bench/roofline/roofline.py`.

Performance history: the numbers the ledgers and reports quote come from
sessions recorded in `docs/perf/history.csv`, one row per number.
`python3 bench/perf_history.py record outputs/ab/<log>` adds a `bench/ab.sh`
session (the log names the build), `add` a number measured otherwise
(vla.cpp's CPU time, a LIBERO count), and `report` regenerates
`docs/perf/history.md`. A new `bench/ab.sh` case gets a row in `CASES` of
`bench/perf_history.py`. Other platforms' numbers go to `docs/perf/external.csv` with their
source. A dated report (`docs/perf/vla-hip-performance-<date>*`) is not edited
once published; new numbers get a new date.

## Releases

A published tag is not moved. Later changes go into the next version: a
patch (v0.2.1) for documents, tests, bench scripts and opt-in options that
leave the default outputs bitwise; a minor (v0.3.0) for new models, new
interfaces or a numeric change on a default path. On the commit that gets
the tag: clean build, `make HIP_ARCH=gfx1151 test`, `tests/bitwise.sh`
against a build of the previous tag, and a `bench/ab.sh` session recorded in
`docs/perf/history.csv`; the release notes say which outputs stayed bitwise.

## Layout (planned)

| Path | Role |
|------|------|
| `kernels/` | HIP device kernels (GEMM helpers, short SDPA, fused denoise) |
| `src/` | host load / predict / CLI |
| `tests/` | numeric gates vs vla.cpp CPU, bitwise check against another build |
| `python/` | ctypes binding over `libvla_hip.so`, pi0.5 tokenizer, FlashRT runtime adapter, vla.cpp `vla-server` protocol server |
| `docs/` | performance ledgers and design notes; `docs/perf` the performance history and the dated reports, `docs/canvas` the canvases they and `docs/architecture` are rendered from |
| `bench/` | reproduce scripts (latency A/B, vla.cpp's CPU engine and ROCm backend on the same inputs, performance history, roofline, LIBERO closed loop, noise floor on recorded requests) |
| `tools/` | the oracle CLI over vla.cpp's C API (`oracle.c`), vla.cpp's timing-split patch, `canvas_export` (canvas to HTML and PDF) |

## Key constraints

- Small-batch VLA: prefix once, then many short denoise steps. Keep prefix KV
  resident; do not round-trip activations to the host between steps.
- RDNA (`gfx1151`) uses wave32 / rocWMMA; CDNA uses wave64 / MFMA. Select at
  compile time via `HIP_ARCH`.
- Action outputs are robot-critical. Prefer matching the vla.cpp CPU reference
  within the project's fidelity bar over speculative speed-ups.
- Default path is BF16. Opt-in `VLA_HIP_EXPERT_I8=1` is W8A16 on the
  action-expert GEMM weights only (pi0.5, SmolVLA, the DiTs of GR00T N1.7, VLA-JEPA,
  XR0, XR1 and X-VLA; activations stay BF16); see `docs/pi05.md`, `docs/smolvla.md`,
  `docs/roofline.md`. That is not FoldQuant or BitVLA.
- FoldQuant integer sites and BitVLA ternary kernels remain out of scope for
  v0.

## Reference

- Local oracle tree: `/home/amd/Repo/vla.cpp`: `build-cpu` for `vla-oracle`,
  `build-rocm` (`-DGGML_HIP=ON -DGPU_TARGETS=gfx1151`) for `vla-oracle-rocm`
  (`make HIP_ARCH=gfx1151 vla-oracle-rocm`)
- Published GGUFs: https://huggingface.co/vrfai
- HIP style reference: `/home/amd/Repo/h3-hip.c`
