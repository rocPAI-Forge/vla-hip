#!/usr/bin/env python3
"""LIBERO closed loop for Xiaomi-Robotics-0 on vla-hip.

The LIBERO setup and observation conversion follow vla.cpp's
eval/client/vla_cpp_client.py and Embodied.cpp's adapter/sim/libero.py (both
Apache License 2.0), modified; see NOTICE.

The simulator is the installed LIBERO package. This process owns the
preprocessing vla.cpp's client does not have, and calls ``vla_hip.Model``
directly:

- both cameras rendered at 256 px, rotated 180 degrees, sent as uint8
- the Qwen chat prompt (``vla_hip.Xr0Tokenizer``), 64 ``<|image_pad|>`` per view
- an 8-D end-effector state (position, axis-angle, two gripper joints) padded
  to the model's state width
- initial noise from a torch Philox generator seeded by a hash of the
  observation (bf16 on CUDA when that torch build has it, otherwise CPU)
- relative control, and 10 of the 30 predicted steps replayed
- per-suite step caps of the official LIBERO evaluator: spatial 220, object
  280, goal 300, libero_10 520

The engine already returns actions in world units (``mean + std * a``). The
first 7 values of each row are the delta the controller consumes.

    python python/xr0_libero.py --gguf xr0.gguf --tokenizer /path/to/hf \\
        --suite libero_object --task-ids 0 --n-episodes 2 --output-dir outputs/xr0_smoke

``--noise-seed N`` mixes N into the observation hash (0 is the evaluator's
hash itself) for a second run of the same suite. ``--oracle`` runs Embodied.cpp's
CPU engine (``make xr0-oracle``) in vla-hip's place, through the same loop.
``--record DIR`` saves every ``--record-every``-th request, up to
``--record-max``, as ``DIR/req_NNNN.npz`` for bench/noise_floor.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_hip

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")


def quat_to_axisangle(quat):
    quat = np.asarray(quat, np.float64).reshape(-1)[:4].copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(max(0.0, 1.0 - quat[3] * quat[3]))
    if den <= 1e-12:
        return np.zeros(3, np.float32)
    return (quat[:3] * 2.0 * np.arccos(quat[3]) / den).astype(np.float32)


def libero_state(raw):
    pos = np.asarray(raw["robot0_eef_pos"], np.float32).reshape(-1)[:3]
    grip = np.asarray(raw["robot0_gripper_qpos"], np.float32).reshape(-1)
    g = np.zeros(2, np.float32)
    g[: min(2, grip.size)] = grip[:2]
    return np.concatenate([pos, quat_to_axisangle(raw["robot0_eef_quat"]), g])


def rotate_u8(image):
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"expected HWC image, got {arr.shape}")
    return np.ascontiguousarray(arr[::-1, ::-1])


def hash_seed(state, images, language):
    """SHA256 seed of the observation, matching the XR0 LIBERO evaluator."""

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
        "task_id": "libero_all",
        "state": np.asarray(state, np.float32),
        "images": [hashlib.md5(np.ascontiguousarray(im).tobytes()).hexdigest() for im in images],
        "language": language,
    }
    js = json.dumps(enc(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(js.encode("utf-8")).hexdigest(), 16) % (2 ** 32)


def mix_seed(seed, noise_seed):
    """Second run of a suite: noise_seed 0 keeps the evaluator's hash."""
    return int(seed) if not noise_seed else (int(seed) + 0x9E3779B1 * int(noise_seed)) % (2 ** 32)


class Recorder:
    """Raw requests of a closed loop, one npz each (images, tokens, state, noise)."""

    def __init__(self, directory, every, limit):
        self.dir, self.every, self.limit = directory, max(1, every), limit
        self.n = self.saved = 0
        if directory:
            Path(directory).mkdir(parents=True, exist_ok=True)

    def maybe(self, images, tokens, state, noise):
        if self.dir and self.n % self.every == 0 and self.saved < self.limit:
            np.savez(Path(self.dir) / f"req_{self.saved:04d}.npz", images=np.stack(images),
                     tokens=tokens, state=state, noise=noise)
            self.saved += 1
        self.n += 1


def initial_noise(seed, chunk, dim, dtype_name):
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32 if dtype_name == "f32" else torch.bfloat16
    generator = torch.Generator(device=device).manual_seed(int(seed))
    # The evaluator draws randn_like on a contiguous [1, chunk, dim] tensor.
    # A flat draw is a different Philox sequence.
    noise = torch.randn((1, chunk, dim), generator=generator, device=device, dtype=dtype)
    return np.ascontiguousarray(noise.float().cpu().numpy().reshape(-1)), device, dtype_name


class Suite:
    def __init__(self, name, wait):
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        import torch

        self.name = name
        self.wait = wait
        self.suite = benchmark.get_benchmark_dict()[name]()
        self._torch = torch
        self._OffScreen = OffScreenRenderEnv
        self._root = get_libero_path

    def task(self, task_id):
        task = self.suite.get_task(task_id)
        bddl = os.path.join(self._root("bddl_files"), task.problem_folder, task.bddl_file)
        states = os.path.join(self._root("init_states"), task.problem_folder, task.init_states_file)
        return task.language, self._torch.load(states, weights_only=False), bddl

    def make(self, bddl):
        env = self._OffScreen(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.reset()
        return env


def reset_episode(env, init_state, seed, wait):
    env.seed(seed)
    env.reset()
    raw = env.set_init_state(init_state)
    settle = np.zeros(7, np.float32)
    for _ in range(wait):
        raw, _, _, _ = env.step(settle)
    for robot in env.robots:
        robot.controller.use_delta = True
    return raw


def predict(model, tokenizer, raw, noise_seed=0, recorder=None):
    images = [rotate_u8(raw[name]) for name in CAMERAS]
    side = model.image_side
    for im in images:
        if im.shape != (side, side, 3):
            raise ValueError(f"camera is {im.shape[1]}x{im.shape[0]}, the model takes {side}")
    state = libero_state(raw)
    language = str(raw["__language"]).capitalize()
    tokens = tokenizer.encode(language + ".", len(images), side)
    padded = np.zeros(model.max_state_dim, np.float32)
    padded[: state.size] = state
    seed = mix_seed(hash_seed(state, images, language), noise_seed)
    noise, device, dtype_name = initial_noise(seed, model.chunk, model.max_action_dim, "bf16")
    if recorder is not None:
        recorder.maybe(images, tokens, padded, noise)
    t0 = time.perf_counter()
    actions = model.predict(images, tokens, noise=noise, state=padded)
    return actions[:, :7], (time.perf_counter() - t0) * 1e3, device, dtype_name


def run_task(model, tokenizer, suite, task_id, args, out_root, recorder=None):
    language, init_states, bddl = suite.task(task_id)
    env = suite.make(bddl)
    out = out_root / "xr0" / args.suite / f"task_{task_id}"
    out.mkdir(parents=True, exist_ok=True)
    cap = MAX_STEPS[args.suite]
    success = skipped = 0
    step_ms = []
    rows = []
    try:
        for episode in range(args.n_episodes):
            print(f"*** Episode {episode + 1}/{args.n_episodes}  {args.suite} task {task_id}", flush=True)
            raw = reset_episode(env, init_states[episode % len(init_states)], args.seed, args.wait)
            raw["__language"] = language
            queue = []
            calls = []
            noise_where = ""
            step_id = 0
            done = aborted = False
            while step_id < cap and not done:
                if not queue:
                    actions, ms, device, dtype_name = predict(model, tokenizer, raw, args.noise_seed, recorder)
                    calls.append(ms)
                    noise_where = noise_where or f"{device} {dtype_name}"
                    queue.extend(np.asarray(actions[: args.replay], np.float32))
                action = queue.pop(0)
                try:
                    raw, _, done, _info = env.step(action)
                except ValueError as exc:
                    if "terminated episode" not in str(exc):
                        raise
                    print(f"- Episode aborted: {exc}", flush=True)
                    aborted = True
                    break
                raw["__language"] = language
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
                      f"model {calls[0]:.1f} ms first call ({noise_where} noise)", flush=True)
            rows.append((episode, 0 if aborted else ok, step_id, int(aborted)))
    finally:
        env.close()
    counted = max(1, args.n_episodes - skipped)
    avg = round(sum(step_ms) / len(step_ms), 2) if step_ms else 0.0
    (out / "summary.txt").write_text(
        f"Arch: xr0\nTask: {args.suite}/task_{task_id}\nn_action_steps: {args.replay}\n"
        f"Success rate: {success / counted:.2%}  ({success}/{args.n_episodes - skipped})\n"
        f"Skipped (terminated mid-step): {skipped}/{args.n_episodes}\n"
        f"Average inference time per step: {avg} ms\n"
        f"max_steps: {cap}\ncontrol: relative\nimage: 256\nnoise_seed: {args.noise_seed}\n"
    )
    with (out / "episodes.csv").open("w") as fh:
        fh.write("episode,success,steps,aborted\n")
        fh.writelines(f"{e},{s},{n},{a}\n" for e, s, n, a in rows)
    print(f"[{args.tag}] xr0 {args.suite} task {task_id}: {success}/{args.n_episodes - skipped}", flush=True)
    return success, args.n_episodes - skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default=os.environ.get("XR0_GGUF", "/home/amd/HF-MODELS/xr0/xr0.gguf"))
    ap.add_argument("--tokenizer", default=os.environ.get("XR0_TOKENIZER", "/home/amd/HF-MODELS/xr0/hf"))
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--replay", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--wait", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--tag", default="bf16")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--oracle", action="store_true",
                    help="Embodied.cpp's CPU engine (libxr0_oracle.so) instead of vla-hip")
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--record-every", type=int, default=75, metavar="N")
    ap.add_argument("--record-max", type=int, default=40, metavar="M")
    args = ap.parse_args()
    if args.suite not in MAX_STEPS:
        ap.error(f"suite must be one of {', '.join(MAX_STEPS)}")
    if not 1 <= args.replay <= 30:
        ap.error("--replay must be in [1, 30]")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    tokenizer = vla_hip.Xr0Tokenizer(args.tokenizer)
    print(f"xr0-libero: loading {args.gguf}", flush=True)
    if args.oracle:
        import xr0_oracle

        model = xr0_oracle.Xr0Oracle(args.gguf)
    else:
        model = vla_hip.Model(args.gguf, max_views=2)
    recorder = Recorder(args.record, args.record_every, args.record_max) if args.record else None
    if model.image_side != 256:
        raise SystemExit(f"XR0 LIBERO renders 256 px; this model takes {model.image_side}")
    suite = Suite(args.suite, args.wait)
    ok = total = 0
    for task_id in args.task_ids:
        s, n = run_task(model, tokenizer, suite, task_id, args, args.output_dir, recorder)
        ok += s
        total += n
    print(f"[{args.tag}] xr0 {args.suite}: {ok}/{total}", flush=True)
    model.close()


if __name__ == "__main__":
    main()
