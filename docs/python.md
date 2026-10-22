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

`python/examples/flashrt_async.py` runs a 20 Hz loop for 10 s on the fixture
views, run with FlashRT's runtime venv:

```bash
PYTHONPATH=python ~/Repo/FlashRT/.venv-xr1-runtime/bin/python \
    python/examples/flashrt_async.py --gguf /home/amd/HF-MODELS/pi05/pi05-libero.gguf [--runner vlash]
```

| Runner | Chunks in 10 s | Model latency per chunk (p50) | `next_action` wait after the first chunk | Late control steps |
|--------|---------------:|------------------------------:|------------------------------------------|-------------------:|
| temporal fusion | 9 | 151 ms | p50 0.009 ms, max 1.1 ms | 2 (both after the synchronous first chunk) |
| VLASh | 8 | 142 ms | p50 0.024 ms, max 1.0 ms | 0 |

Each chunk is 50 actions; the next prediction starts after 25 of them
(1.25 s at 20 Hz). So the ~145 ms inference never sits on the control path
after the first chunk. The temporal fusion runner computes that first chunk
synchronously inside `next_action`; VLASh does it in `reset`.

VLASh adds each action dim to one state dim. LIBERO has 8 state dims (end
effector position 3, axis-angle 3, two gripper fingers) and 7 action dims, so
the example projects the first 7 and keeps the second finger from the
measured state.

With `cache_frames=2` the policy reuses the previous call's prefix on every
other chunk. Under an asynchronous runner that prefix is one prediction
interval old (1.25 s above), so this mostly pays off in synchronous loops.
