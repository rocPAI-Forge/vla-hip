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
| `Model.predict(images, tokens, noise=None, state=None)` | full prediction; `images` are uint8 `[side, side, 3]` RGB views, `tokens` the prompt ids; returns `[chunk, action_dim]` actions in robot units |
| `Model.predict_reuse_prefix(noise=None)` | denoise only, against the prefix of the last `predict` (pi05; see [pi05.md](pi05.md#frame-cache-prefix-reuse)) |
| `Model.state_quantiles()` | the GGUF's `state_q01` / `state_q99` |
| `Pi05Tokenizer.from_model(model, spm_model=None)` | pi0.5 prompt ids from a task string and the raw state |
| `Pi05Policy(model, tokenizer, task, cache_frames=1)` | `infer_actions(observation)`: FlashRT's `ActionChunkAdapter` contract |

`noise=None` draws standard-normal noise. Calls on one `Model` are serialized
with a lock. ctypes releases the GIL while a prediction runs, so a background
thread can predict while the caller's loop keeps running. The C library exits
the process on HIP errors.

## pi0.5 prompt

pi0.5 puts the robot state into the prompt.
`Pi05Tokenizer` builds it the way vla.cpp's `src/tokenizer.cpp` does:

```text
Task: {task, trimmed, "_" and newlines -> spaces}, State: {b0 b1 ... b7};\nAction: 
```

Each state value is scaled by the GGUF's q01 / q99 to [-1, 1]. Its bin is the
last of 256 edges `-1 + b / 128` at or below it (−1 below the range, 255 for
NaN). The prompt is encoded with SentencePiece, BOS first, and cut to 200 ids.
The model file comes from `spm_model`, `VLA_HIP_SPM`, or FlashRT's cache
(`~/.cache/flash_rt/paligemma_tokenizer.model`). `tests/test_python.py` checks
the ids against vla.cpp's `tests/test_prompt.cpp` reference.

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
20 Hz, the fixture views). Each block on the robot row is one action sent to
the arm. The colour shows which inference's chunk the action came from.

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
  out: inference latency ≤ (horizon − `start_next_at`) / `action_hz`. If it is
  late, the runner repeats the last action (`miss_policy="hold_last"`) or
  waits (`"block"`).

VLASh starts each new chunk at its action 0 and instead predicts from a state
projected `lookahead_steps` actions ahead. Its chunks serve more actions each,
so it runs fewer inferences.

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
# the timeline figure above
PYTHONPATH=python $PY python/examples/async_timeline.py --gguf $G --svg docs/img/pi05_async_timeline.svg
```

| Chunk | Runner | Control rate | `start_next_at` | Inferences | Inference p50 | New chunk every | Longest wait after the first chunk | Late steps |
|-------|--------|-------------:|----------------:|-----------:|--------------:|----------------:|-----------------------------------:|-----------:|
| 50 actions | temporal fusion | 20 Hz | 25 | 9 | 151 ms | ~1.1 s | 1.1 ms | 2 |
| 50 actions | VLASh | 20 Hz | 25 | 8 | 142 ms | ~1.25 s | 1.0 ms | 0 |
| 10 actions | temporal fusion | 20 Hz | 5 | 41 | 138 ms | ~245 ms | 1.5 ms | 2 |
| 10 actions | VLASh | 20 Hz | 5 | 26 | 136 ms | ~385 ms | 0.8 ms | 0 |
| 10 actions | temporal fusion | 50 Hz | 2 | 68 | 138 ms | ~147 ms | 1.0 ms | 6 |
| 10 actions | temporal fusion, int8 expert | 50 Hz | 2 | 72 | 133 ms | ~139 ms | 0.8 ms | 6 |

"New chunk every" is 10 s divided by the number of inferences. All late steps
follow the synchronous first chunk: the example's loop then catches up on the
periods it missed. The temporal fusion runner computes that chunk inside the
first `next_action` call; VLASh computes it in `reset`.

At 50 Hz a 10-action chunk lasts 200 ms and the next inference starts at
action 2. The ~138 ms inference has to fit in the remaining 160 ms, and the
GPU is busy ~94% of the time. That is about the ceiling for 10-action chunks
on this machine.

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

### Notes

VLASh adds each action dim to one state dim. LIBERO has 8 state dims (end
effector position 3, axis-angle 3, two gripper fingers) and 7 action dims, so
the example projects the first 7 and keeps the second finger from the
measured state.

With `cache_frames=2` the policy reuses the previous call's prefix on every
other chunk. Under an asynchronous runner that prefix is one prediction
interval old, so this mostly pays off in synchronous loops (see
[pi05.md](pi05.md#frame-cache-prefix-reuse)).
