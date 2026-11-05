# Python binding and FlashRT asynchronous runners

`python/vla_hip.py` wraps `libvla_hip.so` with ctypes. It adds a pi0.5 prompt
tokenizer and an adapter that lets FlashRT's asynchronous chunk runners
(`flash_rt.runtime`) drive vla-hip.

```bash
make HIP_ARCH=gfx1151 libvla_hip.so          # also built by `make all`
PYTHONPATH=python python3 -c "import vla_hip"
```

`VLA_HIP_LIB` overrides where the library is loaded from (default: the repo
root). The binding needs numpy; the tokenizer also needs `sentencepiece` and
the PaliGemma SentencePiece model.

## API

| | |
|-|-|
| `Model(gguf, max_views=2, use_graph=True, phase_timing=False)` | loads a GGUF; `chunk`, `action_dim`, `image_side`, `num_steps`, `last_stats` |
| `Model.predict(images, tokens, noise=None, state=None)` | full prediction; `images` are `[side, side, 3]` RGB views, uint8 or float32 in [0, 1] (vla.cpp's `F32_RGB_01`; u8 / 255 gives the uint8 result bitwise), `tokens` the prompt ids; returns `[chunk, action_dim]` actions in robot units |
| `Model.predict_reuse_prefix(noise=None)` | denoise only, against the prefix of the last `predict` (pi05; see [pi05.md](pi05.md#frame-cache-prefix-reuse)) |
| `Model.state_quantiles()` | the GGUF's `state_q01` / `state_q99` |
| `Pi05Tokenizer.from_model(model, spm_model=None)` | pi0.5 prompt ids from a task string and the raw state |
| `Pi05Policy(model, tokenizer, task, cache_frames=1)` | `infer_actions(observation)`: FlashRT's `ActionChunkAdapter` contract |

`noise=None` draws standard-normal noise. Calls on one `Model` are serialized
with a lock. ctypes releases the GIL while a prediction runs, so a background
thread can predict while the caller's loop keeps running. The C library exits
the process on HIP errors.

## pi0.5 prompt

The GGUF (`vrfai/pi05-libero-gguf`, converted from `lerobot/pi05_libero_base`)
takes the robot state in the prompt. `Pi05Tokenizer` builds that prompt the way
vla.cpp's `src/tokenizer.cpp` and its LIBERO client do:

```text
Task: {task, trimmed, "_" and newlines -> spaces}, State: {b0 b1 ... b7};\nAction: 
```

Each state value is scaled by the GGUF's q01 / q99 to [-1, 1]. Its bin is the
last of 256 edges `-1 + b / 128` at or below it (−1 below the range, 255 for
NaN). The prompt is encoded with SentencePiece, BOS first, and cut to 200 ids.
The model file comes from `spm_model`, `VLA_HIP_SPM`, or FlashRT's cache
(`~/.cache/flash_rt/paligemma_tokenizer.model`). `tests/test_python.py` checks
the ids against vla.cpp's `tests/test_prompt.cpp` reference.

A LIBERO task gives ~51 ids with the 8 real state dims. Two other conventions
show up in benchmarks. FlashRT's LeRobot checkpoint pads the state to 32 dims
before binning, which gives 144 ids. OpenPI's `pi05_libero`, the checkpoint
behind FlashRT's Thor numbers, leaves the state out, which gives 13 ids (BOS,
task text, newline). Latency follows the id count only
([pi05-comparison.md](pi05-comparison.md#what-each-case-matches)).

## FlashRT runners

`Pi05Policy` implements `infer_actions(observation) -> [horizon, action_dim]`.
The observation is a mapping with `images` (the camera views) and `state`
(the raw robot state). That is all `flash_rt.runtime` needs:

```python
from flash_rt.runtime import AsyncTemporalFusionRunner, TemporalFusionConfig
import vla_hip

model = vla_hip.Model("pi05-libero.gguf")
policy = vla_hip.Pi05Policy(model, vla_hip.Pi05Tokenizer.from_model(model), "put the bowl on the plate")
runner = AsyncTemporalFusionRunner(policy, TemporalFusionConfig(action_hz=20, start_next_at=25))
while running:
    robot.send_action(runner.next_action({"images": [view0, view1], "state": state}))
runner.close()
```

### Synchronous vs asynchronous

![Measured control-loop timelines, synchronous vs asynchronous](img/pi05_async_timeline.svg)

Measured with `python/examples/async_timeline.py` (pi0.5, 10-action chunks,
20 Hz, the fixture views; PNG copy: [img/pi05_async_timeline.png](img/pi05_async_timeline.png)).
Each block on the robot row is one action sent to the arm. The color shows
which inference's chunk the action came from.

- **Synchronous:** the loop calls the model, then sends its 10 actions, one
  per control period (500 ms at 20 Hz). During each ~135 ms inference the arm
  holds its last action, so it moves 500 ms, stops 135 ms, and so on.
- **Asynchronous:** the runner hands out actions from the active chunk. When
  that chunk reaches action `start_next_at`, a worker thread starts the next
  inference from the current observation. At the first `next_action` call
  after the new chunk is ready, the runner switches to it. After the first
  chunk, no control step waits for the model.

### What `action_hz` and `start_next_at` do

- **The control loop sets the pace.** It calls `next_action` once per
  control period. The runner has no timer of its own and does not throttle
  the model: each inference runs as fast as the GPU allows.
- **`action_hz` turns wall-clock time into control steps.** A chunk's action
  0 belongs to the step at which its inference started, when its observation
  was taken. When the chunk is ready, the steps that passed in the meantime
  are skipped. At 20 Hz a ~137 ms inference skips actions 0–2, so each new
  chunk takes over at its action 3. Where chunks overlap, temporal fusion
  blends them with weights `exp(-decay * |index difference|)`. `action_hz`
  must therefore equal the rate at which the loop really calls `next_action`.
- **`start_next_at` is an action index within the chunk, counted from action
  0.** With `start_next_at=5` and the switch at action 3, the next inference
  starts two actions after a chunk takes over. Each chunk therefore serves
  about five actions, one inference every ~250 ms in the figure.
- **Deadline.** The next chunk has to be ready before the active one runs
  out. Otherwise the runner repeats the last action (`miss_policy="hold_last"`,
  the default; `next_action` still returns at once) or waits (`"block"`). A
  chunk covers horizon / `action_hz` seconds counted from its observation, and
  it takes over one inference latency after that. The next inference starts
  at action `start_next_at`, or right at the switch if the chunk took over
  later than that. So with temporal fusion:
  latency ≤ (horizon − max(`start_next_at`, latency × `action_hz`)) / `action_hz`.
  At high rates the right-hand side becomes horizon / `action_hz` − latency,
  so a chunk has to last at least **twice** the inference latency.

VLASh starts each new chunk at its action 0 and instead predicts from a state
projected `lookahead_steps` actions ahead. Its chunks serve more actions each,
so it runs fewer inferences. Its deadline is only
latency ≤ (horizon − `start_next_at`) / `action_hz`. For its actions to match
where the arm really is, `lookahead_steps` should cover the latency (about
latency × `action_hz` steps).

### Measured

`python/examples/flashrt_async.py`, 10 s per row, with FlashRT's runtime venv:

```bash
PY=~/Repo/FlashRT/.venv-xr1-runtime/bin/python
G=/home/amd/HF-MODELS/pi05/pi05-libero.gguf
# 50-action chunks (the GGUF default), next inference at action 25
PYTHONPATH=python $PY python/examples/flashrt_async.py --gguf $G [--runner vlash]
# 10-action chunks
VLA_HIP_CHUNK=10 PYTHONPATH=python $PY python/examples/flashrt_async.py --gguf $G \
    --start-next-at 5 [--runner vlash] [--hz 50 --start-next-at 2]
# the timeline figure above (SVG, plus a 2x PNG for slides)
PYTHONPATH=python $PY python/examples/async_timeline.py --gguf $G \
    --svg docs/img/pi05_async_timeline.svg --png docs/img/pi05_async_timeline.png
```

| Chunk | Runner | Control rate | `start_next_at` | Inferences | Inference p50 | Held actions | Longest wait after the first chunk |
|-------|--------|-------------:|----------------:|-----------:|--------------:|-------------:|-----------------------------------:|
| 50 actions | temporal fusion | 20 Hz | 25 | 9 | 140 ms | 0 of 200 | 1.3 ms |
| 50 actions | VLASh | 20 Hz | 25 | 8 | 140 ms | 0 of 200 | 1.8 ms |
| 10 actions | temporal fusion | 20 Hz | 5 | 41 | 137 ms | 0 of 200 | 1.5 ms |
| 10 actions | VLASh | 20 Hz | 5 | 26 | 136 ms | 0 of 200 | 0.8 ms |
| 10 actions | temporal fusion | 30 Hz | 2 | 61 | 136 ms | 3 of 300 (1%) | |
| 10 actions | temporal fusion | 35 Hz | 2 | 66 | 139 ms | 44 of 350 (13%) | |
| 10 actions | temporal fusion | 40 Hz | 2 | 67 | 144 ms | 136 of 400 (34%) | |
| 10 actions | temporal fusion | 50 Hz | 2 | 67 | 139 ms | 334 of 500 (67%) | 1.0 ms |
| 10 actions | temporal fusion, int8 expert | 50 Hz | 2 | 72 | 133 ms | 286 of 500 (57%) | 0.8 ms |
| 10 actions | VLASh | 50 Hz | 2 | 54 | 138 ms | 0 of 500 | |

"Held actions" are control steps where the active chunk had run out and the
runner repeated the previous action. The wait column cannot show them, because
`hold_last` returns at once. Only the synchronous first chunk makes the
example's loop late; it then catches up on the periods it missed. The temporal
fusion runner computes that chunk inside the first `next_action` call; VLASh
computes it in `reset`.

With 10-action chunks, temporal fusion keeps up to about 30 Hz. At 50 Hz a
chunk covers 200 ms from its observation, but it only takes over ~138 ms
later, at its action 7. Its last 3 actions last 60 ms, while the next chunk
needs another ~138 ms. So 4 of every ~7 steps repeat the last action. The
twice-the-latency rule gives 10 / (2 × 0.137 s) ≈ 36 Hz; waiting for the next
control tick to switch brings it to ~30 Hz in practice. VLASh holds 50 Hz,
because it keeps every action of the new chunk: the ~138 ms inference fits in
the (10 − 2) × 20 ms = 160 ms left. Longer chunks raise the limit: 50 actions
last 1 s at 50 Hz.

### End to end in asynchronous mode

Each inference still takes ~135–140 ms and works from the observation taken
when it started; running it asynchronously does not shorten it. What changes:

- **The arm never waits for it.** The longest `next_action` wait after the
  first chunk was 0.8–1.5 ms.
- **Replanning happens more often without stopping the arm.** The robot
  reacts to a change in the scene once an inference that saw the change
  finishes and its chunk takes over.

| 10-action chunks at 20 Hz | Synchronous | Asynchronous (temporal fusion) |
|---------------------------|------------:|-------------------------------:|
| a new observation is taken every | ~635 ms (135 inference + 500 executing) | ~245 ms |
| arm holds per cycle | 135 ms | none |
| change in the scene to the first action that reflects it | ~455 ms on average, up to ~770 ms | ~290 ms on average, up to ~435 ms |

The reaction times are derived from those intervals: half or all of the
observation interval, plus the inference, plus up to one control period
until the switch. With temporal fusion the new chunk is blended in, so its
effect phases in over a few steps.

### Control rate vs arm speed

The control rate is how many commands the arm receives per second (one every
50 ms at 20 Hz). It is not how fast the arm moves. Each LIBERO action is a
small end-effector position / rotation step plus the gripper command, so arm
speed = step size × control rate: 1 cm per step at 20 Hz is 20 cm/s. The
policy chooses step sizes for the rate its training data was recorded at, so
`action_hz` should match the robot's control rate (LIBERO: 20 Hz), not be
raised to go faster. What the rate decides for the engine is the time budget
per chunk, horizon / rate: 500 ms for 10 actions at 20 Hz, 200 ms at 50 Hz.

### Simulation vs a real robot

A LIBERO evaluation does not run against the clock. vla.cpp's client
(`eval/client/run_sim_client_direct.py`) calls the policy, then `env.step` with
the next action, and the simulator only advances when it gets one. Latency
there sets how long the evaluation takes, not its success rate, and the
asynchronous runners are not needed. They matter when the robot keeps time on
its own: a real arm, or a simulator throttled to wall-clock time. In that
case the runner has to keep up with the control rate.

### Notes

VLASh adds each action dim to one state dim. LIBERO has 8 state dims (end
effector position 3, axis-angle 3, two gripper fingers) and 7 action dims, so
the example projects the first 7 and keeps the second finger from the
measured state.

With `cache_frames=2` the policy reuses the previous call's prefix on every
other chunk. Under an asynchronous runner that prefix is one prediction
interval old, so this mostly pays off in synchronous loops (see
[pi05.md](pi05.md#frame-cache-prefix-reuse)).

## vla.cpp's server protocol

`python/vla_hip_server.py` answers vla.cpp's `vla-server` protocol (ZeroMQ
REP; `PredictRequest` / `PredictResponse` from vla.cpp's
`src/serving/vla.proto`), so vla.cpp's eval clients drive vla-hip unchanged:

```bash
python python/vla_hip_server.py --gguf gr00tn1d7-libero-object.gguf --addr "tcp://*:5555"
```

The client builds the prompt, normalizes the state and unnormalizes the
actions. The server decodes the views (`F32_RGB_01` as float pixels, as
vla-server does: vla.cpp's SmolVLA and pi0.5 clients resize with bilinear
interpolation, so those pixels are not u8 levels; `RGB_U8`, `JPEG`), runs
`Model.predict` and returns its chunk; for GR00T N1.7 and VLA-JEPA that is
the raw normalized [40][132] / [7][7] chunk vla-server sends too. A request without noise gets
standard-normal noise from a generator seeded by `--seed`.
`--oracle path/to/libvla.so` serves vla.cpp's CPU engine through the same
loop. It needs pyzmq, protobuf and grpcio-tools (the proto is compiled at
start). `bench/libero.sh` runs a LIBERO suite this way; GR00T N1.7 and
VLA-JEPA results are in [roofline.md](roofline.md#libero-closed-loop).
VLA-JEPA's client needs a python of its own, a copy of the LIBERO venv with
newer transformers and torch; the commands are in the header of
`bench/libero.sh`.

`--record DIR` saves every `--record-every`-th request (default 5, up to
`--record-max`, default 40) as `DIR/req_NNNN.bin`, e.g.
`SERVER_ARGS="--record outputs/rec_smolvla" ARCH=smolvla ... bench/libero.sh`.
`bench/noise_floor.py run` predicts those real observations with one engine
under fixed noise draws (`--oracle` for vla.cpp, `VLA_HIP_LIB` for another
vla-hip build), and `bench/noise_floor.py cmp REF OLD NEW` prints how far
each is from the reference and from the other: the check that a new
summation order stays within the noise floor (k-order WMMA lanes failed it
on SmolVLA, [smolvla.md](smolvla.md#tried-and-dropped)).

`--timing FILE` appends one JSON line per request: its index `n`, arrival
time `t` (Unix seconds), `ms_total` (decode and inference: what the client
waits for, less the transport) and `ms_inference` (`Model.predict` alone).
With the episode video it rebuilds a closed-loop run on the wall clock: the
robot waits `ms_total` for each chunk, then executes its actions at the
control rate (20 Hz in LIBERO).

While a prediction runs, the process keeps two CPU cores busy waiting for the
GPU. On a robot computer whose APU also runs perception or planning, start
the server (or any process that loads the binding) with
`VLA_HIP_BLOCKING_SYNC=1`: one core less, the same actions, and a p50 within
−0.9% to +0.5% of the default on an idle CPU (+2 to +6% with every CPU thread
busy). The other core is a polling thread of the ROCm runtime; measurements
and the cause are in [pi05-comparison.md](pi05-comparison.md#graph-capture).

### Side-by-side LIBERO videos

`bench/libero_video/` runs one LIBERO scene on vla.cpp's CPU engine and on
vla-hip (BF16, int8) and lays the episodes out on the wall clock, one row per
model:

LIBERO-10 task 3, the black bowl into the bottom drawer and close it
(previews at 4x speed, animated WebP at the grids' 1920×1080):

![LIBERO-10 task 3: three models on vla.cpp CPU, vla-hip BF16 and int8, 4x speed](img/libero10_grid_t3.webp)

Task 5, the book into the caddy's back compartment:

![LIBERO-10 task 5: three models on vla.cpp CPU, vla-hip BF16 and int8, 4x speed](img/libero10_grid_t5.webp)

Task 9, the yellow and white mug into the microwave and close it:

![LIBERO-10 task 9: three models on vla.cpp CPU, vla-hip BF16 and int8, 4x speed](img/libero10_grid_t9.webp)

The full-speed MP4 grids (25-28 MB each) are not in the repo; the commands
below make them. WebP keeps full size and color at 2.5-3.2 MB per grid, where
a GIF needs 1280 wide and 8x speed for 4.9 MB (no inter-frame compression,
256 colors) and is 66 MB at full size and speed.

Each panel holds its frame for every request's measured time (`--timing`),
then plays the chunk's actions at 20 Hz: the robot waits for the policy, as
with vla.cpp's synchronous client. The clock stops at LIBERO's success check.
That check only asks whether the object's position lies inside the goal
region (no pose, no release, no settling), every step, and the stock env
ends the episode at the first pass. Here the episode runs 1.5 s on, and the
panel's last line says whether the check still holds then. A row shares the
scene (task and initial state) and the noise seed; `find_seed.sh` takes the
first seed where all three engines pass.

```bash
# environment as for bench/libero.sh: LIBERO_PY, protoc on PATH, tokenizers,
# GGUFs (PI05_GGUF, VLA_GGUF, GR00T_GGUF; see the header of run_scene.sh)
bench/libero_video/run_scene.sh gr00t_n1_7 3 12 bf16   # model, task, initial state, engine
SEED=3 bench/libero_video/run_scene.sh pi05 3 12 cpu   # noise seed 3, vla.cpp CPU
bench/libero_video/find_seed.sh pi05 3 12 0 11          # first seed where int8, BF16 and CPU pass
$LIBERO_PY bench/libero_video/grid.py --task 3 --episode 12 \
    --seeds pi05=3,smolvla=0,gr00t_n1_7=0 --out grid_t3.mp4   # --models pi05: one row
bench/libero_video/preview.sh grid_t3.mp4 grid_t3.webp   # 4x WebP, 1920 wide (or .gif / .mp4)
```

Run the scenes one at a time on an idle machine, since their timings go
into the video. `record_episode.py` drives vla.cpp's client stack and env
unchanged up to the success check, with the initial state set directly: the
stock client walks them in order and skips one after every success,
because `LiberoEnv` resets itself inside `step()` then
([roofline.md](roofline.md#libero-closed-loop)).

Time to LIBERO's success check, in seconds, on task 3 / 5 / 9 (2026-11-03;
the black bowl into the bottom drawer and close it, initial state 12; the
book into the caddy's back compartment, 0; the yellow and white mug into the
microwave and close it, 14):

| model | vla.cpp CPU (16 threads) | vla-hip BF16 | vla-hip int8 | request per chunk (CPU / BF16 / int8) |
|-------|-------------------------:|-------------:|-------------:|---------------------------------------|
| pi0.5 | 70.7 / 91.6 / 71.5 | 26.0 / 25.4 / 21.4 | 24.1 / 24.8 / 20.9 | 1.63-1.66 s / 139 ms / 127 ms |
| SmolVLA | 23.5 / 20.4 / 26.5 | 12.3 / 10.8 / 16.3 | 12.6 / 11.2 / 16.1 | 0.45-0.54 s / 50 ms / 48 ms |
| GR00T N1.7 | 18.8 / 16.0 / 21.6 | 12.5 / 10.1 / 13.9 | 12.0 / 9.8 / 13.4 | 0.55 s / 75 ms / 64 ms |

The rest of each time is the actions at 20 Hz, so vla-hip reaches success
1.5-3.6× sooner than vla.cpp's CPU engine, and BF16 and int8 differ by under
2 s (their trajectories differ slightly). In task 5, pi0.5's BF16 and int8
episodes pass the check with the book still tilted in the gripper, and 1.5 s
later it is out of the back compartment; every other panel keeps its object
in place.

## Isaac-GR00T's policy-server protocol

`python/vla_hip_gr00t_server.py` stands in for Isaac-GR00T's
`python -m gr00t.eval.run_gr00t_server` (at 3df8b38) on a GR00T N1.7 GGUF, so
Isaac-GR00T's clients (`PolicyClient`, the GEAR-SONIC demo's VLA client)
drive vla-hip unchanged:

```bash
python python/vla_hip_gr00t_server.py --gguf gr00t-sonic.gguf \
    --embodiment-tag unitree_g1_sonic --tokenizer DIR --port 5555   # [--use-sim-policy-wrapper]
```

The protocol is Isaac-GR00T's: ZeroMQ REP on `tcp://HOST:PORT`,
msgpack-numpy requests `{"endpoint", "data", "api_token"}`, the endpoints
`ping`, `kill`, `reset`, `get_modality_config` (the embodiment's
`ModalityConfig`s as Isaac-GR00T's serializer sends them) and `get_action`
(`{"observation", "options"}` in, `[action, info]` out). The observation is
`Gr00tPolicy`'s nested one (`video {key: uint8 (B, T, H, W, 3)}`,
`state {key: float32 (B, T, D)}`, `language {key: [[str]] per item}`) or,
with `--use-sim-policy-wrapper`, the flat one (`video.key`, `state.key`, the
language key with `[str]` per item). Actions come back in robot units,
`{key (flat: action.key): float32 (B, horizon, D)}`, with
`info = {"vla_hip_ms": [per item]}`.

Unlike `python/vla_hip_server.py` above, the server does the client's part
too. The embodiment's modality config, statistics, projector slot and image
sizes come from the GGUF (vla.cpp's converter stores them); observations go
through Isaac-GR00T's eval preprocessing as in `bench/gr00t_sonic.py`
([gr00t-sonic.md](gr00t-sonic.md#7-inputs)); the actions are unnormalized.
It needs pyzmq, msgpack-numpy, tokenizers, opencv and a Qwen3-VL
`tokenizer.json` in `--tokenizer` (Cosmos-Reason2-2B's is gated;
`Qwen/Qwen3-VL-2B-Instruct`'s gives the same ids). It refuses relative
actions and sin / cos or mean / std state encodings at start.
`options={"noise": float32 [40, 132]}` fixes a call's noise.

`tests/test_gr00t_server.py` checks it on the GEAR-SONIC checkpoint: two
dataset frames (squat, walk and turn around) in one batch, nested and flat,
bit for bit equal to `bench/gr00t_sonic.py`'s path. Through the protocol one
640x480 frame takes 63.9 ms p50 (65.6 p99) back to back, 62.4 ms of it in the
engine: msgpack, ZeroMQ and the preprocessing add ~1.5 ms. Batch items run
one after the other. Each prompt length is a geometry with its own graph,
captured at its first call (about twice that call's time) and replayed after
that, alternating prompts included.
