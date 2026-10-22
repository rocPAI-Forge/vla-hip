#!/usr/bin/env python3
"""Drive vla-hip pi0.5 from FlashRT's asynchronous action-chunk runners.

    PYTHONPATH=python ~/Repo/FlashRT/.venv-xr1-runtime/bin/python \\
        python/examples/flashrt_async.py --gguf /home/amd/HF-MODELS/pi05/pi05-libero.gguf

A --hz control loop runs for --seconds on the tests/data/pi05_2v views. The
runner (FlashRT temporal fusion, or VLASh with --runner vlash) predicts the
next chunk on a background thread while the loop keeps taking actions, so after
the first, synchronous chunk no control step waits for the model. Needs
flash_rt, sentencepiece and the PaliGemma tokenizer model
(vla_hip.Pi05Tokenizer.from_model).
"""

import argparse
import time
from pathlib import Path

import numpy as np
from flash_rt.runtime import (AsyncTemporalFusionRunner, AsyncVLAShRunner, TemporalFusionConfig,
                              VLAShConfig)

import vla_hip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    ap.add_argument("--runner", choices=["fusion", "vlash"], default="fusion")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start-next-at", type=int, default=25,
                    help="actions of the active chunk consumed before the next prediction starts")
    ap.add_argument("--cache-frames", type=int, default=1)
    args = ap.parse_args()

    data = Path(__file__).resolve().parents[2] / "tests/data/pi05_2v"
    model = vla_hip.Model(args.gguf, max_views=2)
    side = model.image_side
    images = [np.fromfile(data / f"image{v}.rgb", np.uint8).reshape(side, side, 3) for v in range(2)]
    state = np.fromfile(data / "state.f32", np.float32)
    policy = vla_hip.Pi05Policy(model, vla_hip.Pi05Tokenizer.from_model(model), args.task,
                                cache_frames=args.cache_frames, seed=0)
    obs = {"images": images, "state": state}

    if args.runner == "fusion":
        runner = AsyncTemporalFusionRunner(
            policy, TemporalFusionConfig(action_hz=args.hz, start_next_at=args.start_next_at))

        def step():
            return runner.next_action(obs)
    else:
        # VLASh adds each action dim to one state dim. LIBERO has 8 state dims (eef pos 3,
        # axis-angle 3, two gripper fingers) and 7 action dims, so it projects the first 7
        # and the second finger comes from the measured state.
        class FirstSevenProjected:
            def infer_actions(self, observation):
                full = np.append(observation["state"], state[7]).astype(np.float32)
                return policy.infer_actions(dict(observation, state=full))

        runner = AsyncVLAShRunner(
            FirstSevenProjected(),
            VLAShConfig(action_hz=args.hz, lookahead_steps=2, start_next_at=args.start_next_at))
        runner.reset(obs, state=state[:7])

        def step():
            return runner.next_action(obs, state=state[:7])

    period = 1.0 / args.hz
    wait_ms, late = [], 0
    t_next = time.perf_counter()
    try:
        for _ in range(int(args.seconds * args.hz)):
            t0 = time.perf_counter()
            action = step()
            wait_ms.append((time.perf_counter() - t0) * 1e3)
            t_next += period
            slack = t_next - time.perf_counter()
            if slack > 0:
                time.sleep(slack)
            else:
                late += 1
    finally:
        runner.close()
        model.close()
    stats = runner.stats

    w = np.array(wait_ms[1:])
    lat = np.array(policy.latencies_ms)
    print(f"runner={args.runner} hz={args.hz:g} steps={len(wait_ms)} chunks={policy.calls} "
          f"horizon={model.chunk} action_dim={action.shape[-1]}")
    print(f"model latency per chunk: p50={np.median(lat):.1f} ms max={lat.max():.1f} ms")
    print(f"first next_action (synchronous chunk): {wait_ms[0]:.1f} ms")
    print(f"later next_action wait: p50={np.median(w):.3f} ms p99={np.percentile(w, 99):.3f} ms "
          f"max={w.max():.3f} ms; late control steps: {late}")
    # hold_last: when the active chunk runs out before the next one is ready, the runner
    # returns at once but repeats the last action instead of a planned one
    print(f"held actions (chunk ran out before the next was ready): {stats.held_actions} of "
          f"{stats.actions_served}, deadline misses {stats.deadline_misses}")


if __name__ == "__main__":
    main()
