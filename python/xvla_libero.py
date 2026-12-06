#!/usr/bin/env python3
"""LIBERO closed loop for X-VLA (2toINF/X-VLA-Libero) on vla-hip.

The LIBERO setup follows vla.cpp's eval/client/vla_cpp_client.py (Apache
License 2.0), modified; see NOTICE.

vla.cpp has no X-VLA. This process renders LIBERO and calls ``vla_hip.Model``
directly, with the official evaluator's observation and action handling as
Embodied.cpp's reference rollout mirrors it (scripts/rollout_xvla_reference.py,
eval/sim/libero/libero_env.py, the XVLA LIBERO parser):

- both cameras rendered at 256 px; the agent view rotated 180 degrees, the
  wrist view as rendered; each resized to 224 px with PIL bicubic on uint8 (the
  processor's CLIP resize)
- the task text through the checkpoint's BartTokenizer, padded to 50 with
  id 1 (processing_xvla.py)
- proprio [end-effector position, the controller orientation matrix's first
  two columns, 0] then ten zeros; domain 3 (the engine's VLA_XVLA_DOMAIN default)
- absolute end-effector control (``use_delta = False`` after the settling
  steps); each chunk row [position, rotation 6D, gripper] becomes
  [position, axis-angle, +1 if gripper > 0.5 else -1]; the whole 30-step chunk
  is replayed before the next query
- per-suite step caps 220 / 280 / 300 / 520, 10 settling steps, env seed 42,
  init state = episode index

Initial noise: N(0, 1) [30][20] from torch's CPU generator seeded with the
SHA256 hash of the observation (state, image md5s, task) that Embodied.cpp's
client uses for X-VLA; ``--noise-seed N`` mixes ``0x9E3779B1 * N`` into it.

    python python/xvla_libero.py --suite libero_object --task-ids 0 --n-episodes 2 \\
        --output-dir outputs/xvla_smoke

``--oracle [LIB]`` serves the loop from Embodied.cpp's CPU engine instead
(python/xvla_oracle.py over ``make xvla-oracle``'s libxvla_oracle.so).

``--record DIR`` saves every ``--record-every``-th request, up to
``--record-max``, as ``DIR/req_NNNN.npz`` for bench/noise_floor.py.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_hip
from xr0_libero import MAX_STEPS, Recorder, Suite, mix_seed

import hashlib
import json

SIDE = 224
TEXT_LEN = 50


def hash_seed(state, images, language):
    """Embodied.cpp's _xr0_hash_seed("xvla", ...) on the 224 px views."""

    def enc(obj):
        if isinstance(obj, np.ndarray):
            return {"__type": "numpy", "dtype": str(obj.dtype), "shape": list(obj.shape),
                    "data": obj.tobytes().hex()}
        if isinstance(obj, (list, tuple)):
            return [enc(o) for o in obj]
        if isinstance(obj, dict):
            return {k: enc(v) for k, v in obj.items()}
        return obj

    payload = {
        "task_id": "xvla",
        "state": np.asarray(state, np.float32),
        "images": [hashlib.md5(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images],
        "language": language,
    }
    js = json.dumps(enc(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(js.encode("utf-8")).hexdigest(), 16) % (2 ** 32)


def resize(img):
    return np.ascontiguousarray(Image.fromarray(np.ascontiguousarray(img, np.uint8)).resize(
        (SIDE, SIDE), Image.BICUBIC), np.uint8)


def xvla_state(env, raw):
    pos = np.asarray(raw["robot0_eef_pos"], np.float64).reshape(-1)[:3]
    mat = np.asarray(env.robots[0].controller.ee_ori_mat, np.float64).reshape(3, 3)
    cur = np.concatenate([pos, mat[:3, 0], mat[:3, 1], [0.0]]).astype(np.float32)
    return np.concatenate([cur, np.zeros_like(cur)])


def rot6d_to_axisangle(r6d):
    import robosuite.utils.transform_utils as T

    a1, a2 = np.asarray(r6d[0:3], np.float64), np.asarray(r6d[3:6], np.float64)
    b1 = a1 / (np.linalg.norm(a1) + 1e-6)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + 1e-6)
    b3 = np.cross(b1, b2)
    return np.asarray(T.quat2axisangle(T.mat2quat(np.stack([b1, b2, b3], axis=-1))), np.float64)


def env_action(row):
    a = np.asarray(row, np.float64).reshape(-1)[:10]
    return np.concatenate([a[0:3], rot6d_to_axisangle(a[3:9]),
                           [1.0 if a[9] > 0.5 else -1.0]]).astype(np.float32)


def reset_episode(env, init_state, seed, wait):
    env.seed(seed)
    env.reset()
    raw = env.set_init_state(init_state)
    settle = np.zeros(7, np.float32)
    for _ in range(wait):
        raw, _, _, _ = env.step(settle)
    for robot in env.robots:
        robot.controller.use_delta = False
    return raw


def predict(model, tok, env, raw, language, noise_seed=0, recorder=None):
    import torch

    images = [resize(np.asarray(raw["agentview_image"])[::-1, ::-1]),
              resize(raw["robot0_eye_in_hand_image"])]
    state = xvla_state(env, raw)
    tokens = np.asarray(tok(language, padding="max_length", max_length=TEXT_LEN,
                            truncation=True)["input_ids"], np.int32)
    seed = mix_seed(hash_seed(state, images, language), noise_seed)
    torch.manual_seed(seed)
    noise = torch.randn(1, model.chunk, model.max_action_dim).numpy().reshape(-1)
    if recorder is not None:
        recorder.maybe(images, tokens, state, noise)
    t0 = time.perf_counter()
    actions = model.predict(images, tokens, noise=noise, state=state)
    return actions, (time.perf_counter() - t0) * 1e3


def run_task(model, tok, suite, task_id, args, out_root, recorder=None):
    language, init_states, bddl = suite.task(task_id)
    env = suite.make(bddl)
    out = out_root / "xvla" / args.suite / f"task_{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    cap = MAX_STEPS[args.suite]
    success = skipped = 0
    step_ms, rows = [], []
    try:
        for episode in range(args.n_episodes):
            print(f"*** Episode {episode + 1}/{args.n_episodes}  {args.suite} task {task_id}", flush=True)
            raw = reset_episode(env, init_states[episode % len(init_states)], args.seed, args.wait)
            queue, calls = [], []
            step_id = 0
            done = aborted = False
            while step_id < cap and not done:
                if not queue:
                    actions, ms = predict(model, tok, env, raw, language, args.noise_seed, recorder)
                    calls.append(ms)
                    queue.extend(np.asarray(actions[: args.replay], np.float32))
                action = env_action(queue.pop(0))
                try:
                    raw, _, done, _info = env.step(action)
                except ValueError as exc:
                    if "terminated episode" not in str(exc):
                        raise
                    print(f"- Episode aborted: {exc}", flush=True)
                    aborted = True
                    break
                done = bool(done or env.check_success())
                step_id += 1
            ok = 0
            if aborted:
                skipped += 1
            else:
                ok = int(bool(env.check_success()))
                success += ok
                if calls and step_id:
                    step_ms.append(sum(calls) / step_id)
                print(f"- Episode finished after {step_id} steps, success {ok}, "
                      f"model {calls[0]:.1f} ms first call", flush=True)
            rows.append((episode, ok, step_id, int(aborted)))
    finally:
        env.close()
    counted = max(1, args.n_episodes - skipped)
    avg = round(sum(step_ms) / len(step_ms), 2) if step_ms else 0.0
    (out / "summary.txt").write_text(
        f"Arch: xvla\nTask: {args.suite}/task_{task_id}\nn_action_steps: {args.replay}\n"
        f"Success rate: {success / counted:.2%}  ({success}/{args.n_episodes - skipped})\n"
        f"Skipped (terminated mid-step): {skipped}/{args.n_episodes}\n"
        f"Average inference time per step: {avg} ms\n"
        f"max_steps: {cap}\ncontrol: absolute\nimage: 256 -> 224\nnoise_seed: {args.noise_seed}\n"
    )
    with (out / "episodes.csv").open("w") as fh:
        fh.write("episode,success,steps,aborted\n")
        fh.writelines(f"{e},{s},{n},{a}\n" for e, s, n, a in rows)
    print(f"[{args.tag}] xvla {args.suite} task {task_id}: {success}/{args.n_episodes - skipped}", flush=True)
    return success, args.n_episodes - skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=os.environ.get(
        "XVLA_GGUF", "/home/amd/HF-MODELS/xvla-libero/xvla-libero.gguf"))
    ap.add_argument("--tokenizer", default=os.environ.get("XVLA_TOKENIZER", "/home/amd/HF-MODELS/xvla-libero"))
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--replay", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wait", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tag", default="bf16")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--oracle", nargs="?", const="", metavar="LIB",
                    help="Embodied.cpp's CPU engine (libxvla_oracle.so) instead of vla-hip")
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--record-every", type=int, default=10, metavar="N")
    ap.add_argument("--record-max", type=int, default=40, metavar="M")
    args = ap.parse_args()
    if args.suite not in MAX_STEPS:
        ap.error(f"suite must be one of {', '.join(MAX_STEPS)}")
    if not 1 <= args.replay <= 30:
        ap.error("--replay must be in [1, 30]")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from transformers import BartTokenizerFast

    tok = BartTokenizerFast.from_pretrained(args.tokenizer)
    print(f"xvla-libero: loading {args.gguf}", flush=True)
    if args.oracle is not None:
        from xvla_oracle import XvlaOracle

        model = XvlaOracle(args.gguf, lib=args.oracle or None)
    else:
        model = vla_hip.Model(args.gguf, max_views=2)
    if model.image_side != SIDE:
        raise SystemExit(f"X-VLA takes {SIDE} px; this model takes {model.image_side}")
    recorder = Recorder(args.record, args.record_every, args.record_max) if args.record else None
    suite = Suite(args.suite, args.wait)
    ok = total = 0
    for task_id in args.task_ids:
        s, n = run_task(model, tok, suite, task_id, args, args.output_dir, recorder)
        ok += s
        total += n
    print(f"[{args.tag}] xvla {args.suite}: {ok}/{total}", flush=True)
    model.close()


if __name__ == "__main__":
    main()
