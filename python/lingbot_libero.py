#!/usr/bin/env python3
"""LIBERO closed loop for LingBot-VA on vla-hip (GPU transformer, GPU VAE encoder).

The loop is evaluation/libero/client.py of the upstream LingBot-VA tree, in process:

- one env per episode, 128 px cameras (agentview, eye-in-hand), both flipped with [::-1]
- 5 zero-action settling steps, then the initial observation is the first chunk's frame
- per chunk: predict (the first observation's latent only at the episode's first chunk),
  execute 16 actions (4 latent frames x 4 steps; the first chunk skips action frame 0),
  stop on the env's done, else cache update with the 12 or 16 frames seen and the chunk
- at most 800 env timesteps (the env's own count, settling included)
- noise: torch CPU generator, bf16 randn of [1, 48, 4, 8, 16] then [1, 30, 4, 4, 1], seeded
  per episode from --noise-seed, the task, and the episode index
- text: the prompt's UMT5 embeddings and the negative prompt's, from --t5 (python/lingbot_export.py
  writes them the same way), or with --text gpu from the GPU's UMT5 (python/lingbot_t5.py), once
  per task

    python python/lingbot_libero.py --suite libero_10 --task-ids 0 --n-episodes 1 \\
        --output-dir outputs/lingbot/libero_smoke

Results go to OUTPUT/results.jsonl (one line per episode; re-running skips the episodes already
there) and OUTPUT/summary.json. The norm statistics come from the upstream config (the same
literal python/lingbot_export.py reads).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("MUJOCO_GL", "egl")

from lingbot_export import bf16_bits, norm_stat, t5_file  # noqa: E402

DEFAULT_GGUF = "/home/amd/HF-MODELS/lingbot-va/lingbot_va_transformer_bf16.gguf"
DEFAULT_VAE = "/home/amd/HF-MODELS/lingbot-va/lingbot_va_vae_encoder_f32.gguf"
DEFAULT_T5 = ROOT / "outputs/lingbot/t5"
DEFAULT_T5_GGUF = "/home/amd/HF-MODELS/lingbot-va/lingbot_va_text_encoder_bf16.gguf"
DEFAULT_TOKENIZER = "/home/amd/HF-MODELS/lingbot-va/tokenizer"
DEFAULT_UPSTREAM = os.environ.get("LINGBOT_VA_DIR", "/home/amd/Repo/lingbot-va")
CAP_TIMESTEPS = 800
SETTLE_STEPS = 5
ENV_SEED = 42  # vla.cpp's eval/run_libero.sh env seed
LATENT_FRAMES = 4
STEPS_PER_FRAME = 4
PX = 128


def extract(obs):
    """[2, 128, 128, 3] uint8: agentview, then eye-in-hand, both flipped vertically."""
    return np.stack([np.ascontiguousarray(obs["agentview_image"][::-1]),
                     np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])])


def episode_seed(noise_seed, task, episode):
    return int(noise_seed) * 1_000_003 + int(task) * 1_009 + int(episode)


def draw_noise(gen):
    import torch

    ln = torch.randn((1, 48, LATENT_FRAMES, 8, 16), generator=gen, dtype=torch.bfloat16)
    an = torch.randn((1, 30, 4, 4, 1), generator=gen, dtype=torch.bfloat16)
    return (ln.float().numpy().reshape(48, LATENT_FRAMES, 8, 16),
            an.float().numpy().reshape(30, 4, 4))


def run_episode(eng, vae, env_args, init_states, episode, seed, text, timers, trace=None, env_seed=ENV_SEED):
    import torch
    from libero.libero.envs import OffScreenRenderEnv

    # LIBERO's reset draws from the global numpy RNG, and the draws reach the physics
    # (two identical action sequences split at frame 70 without this), so pin it.
    np.random.seed(env_seed)
    env = OffScreenRenderEnv(**env_args)
    try:
        env.reset()
        env.set_init_state(init_states[episode % init_states.shape[0]])
        obs = None
        for _ in range(SETTLE_STEPS):
            obs, _, _, _ = env.step([0.0] * 7)
        first = extract(obs)

        eng.reset(*text)
        vae.reset()
        gen = torch.Generator().manual_seed(seed)
        done = False
        first_chunk = True
        chunks = 0
        predict_ms, cache_ms = [], []
        t_start = time.perf_counter()
        while env.env.timestep < CAP_TIMESTEPS:
            t0 = time.perf_counter()
            init = vae.encode(first[:, None]).reshape(48, 1, 8, 16) if eng.frame_st() == 0 else None
            noise_lat, noise_act = draw_noise(gen)
            act, _ = eng.predict(init, noise_lat, noise_act)
            predict_ms.append((time.perf_counter() - t0) * 1e3)
            if trace is not None:
                trace.append(act.copy())

            key = []
            start = 1 if first_chunk else 0
            for i in range(start, LATENT_FRAMES):
                for j in range(STEPS_PER_FRAME):
                    obs, _, done, _ = env.step(act[:, i, j])
                    if done:
                        break
                    # action_per_frame is 4 // 4 = 1 here, so every step's frame is a key frame
                    key.append(extract(obs))
                if done:
                    break
            first_chunk = False
            chunks += 1
            if done:
                break
            t1 = time.perf_counter()
            lat = vae.encode(np.stack(key, axis=1))
            eng.cache_update(lat, act)
            cache_ms.append((time.perf_counter() - t1) * 1e3)
        steps = int(env.env.timestep)
        wall = time.perf_counter() - t_start
    finally:
        env.close()
    timers["predict"].extend(predict_ms)
    timers["cache"].extend(cache_ms)
    return {
        "success": bool(done),
        "env_timesteps": steps,
        "chunks": chunks,
        "wall_s": round(wall, 2),
        "predict_ms_mean": round(float(np.mean(predict_ms)), 1) if predict_ms else 0.0,
        "cache_ms_mean": round(float(np.mean(cache_ms)), 1) if cache_ms else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-ids", type=int, nargs="*", default=None, help="default: every task of the suite")
    ap.add_argument("--n-episodes", type=int, default=20, help="episodes per task (20 x 10 = 200 per suite)")
    ap.add_argument("--noise-seed", type=int, default=0, help="the model's noise (the env seed stays 42)")
    ap.add_argument("--env-seed", type=int, default=ENV_SEED)
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--vae-gguf", default=DEFAULT_VAE)
    ap.add_argument("--t5", default=str(DEFAULT_T5), help="dir of UMT5 embeddings (.npy per prompt)")
    ap.add_argument("--text", choices=("file", "gpu"), default="file",
                    help="UMT5 embeddings from --t5's files, or encoded on the GPU (--t5-gguf)")
    ap.add_argument("--t5-gguf", default=DEFAULT_T5_GGUF)
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--upstream", default=DEFAULT_UPSTREAM, help="LingBot-VA tree (norm statistics)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--trace-dir", default=None, help="save every chunk's actions per episode (npz)")
    args = ap.parse_args()

    from libero.libero import benchmark
    from lingbot_hip import LingbotTransformer
    from lingbot_vae import LingbotVAE

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    norm_path = out / "norm_stat.f32"
    norm_path.write_bytes(norm_stat(Path(args.upstream)).tobytes())

    suite = benchmark.get_benchmark_dict()[args.suite]()
    tasks = args.task_ids if args.task_ids else list(range(suite.get_num_tasks()))
    t5_dir = Path(args.t5)
    t5 = None
    if args.text == "gpu":
        from lingbot_t5 import LingbotT5
        t5 = LingbotT5(args.t5_gguf, args.tokenizer)
        neg = t5.encode_bits([""])[0]
    else:
        neg = bf16_bits(np.load(t5_file(t5_dir, "")))

    results = out / "results.jsonl"
    results.touch(exist_ok=True)
    done_keys = set()
    if results.exists():
        for line in results.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done_keys.add((r["task"], r["episode"], r["noise_seed"]))

    eng = LingbotTransformer(args.gguf, str(norm_path))
    vae = LingbotVAE(args.vae_gguf)
    timers = {"predict": [], "cache": []}
    per_task = {}
    t_all = time.perf_counter()
    try:
        for task in tasks:
            task_obj = suite.get_task(task)
            prompt = task_obj.language
            env_args = {
                "bddl_file_name": suite.get_task_bddl_file_path(task),
                "camera_heights": PX,
                "camera_widths": PX,
            }
            init_states = suite.get_task_init_states(task)
            cond = t5.encode_bits([prompt])[0] if t5 else bf16_bits(np.load(t5_file(t5_dir, prompt)))
            print(f"*** task {task}: {prompt}", flush=True)
            succ = 0
            for episode in range(args.n_episodes):
                key = (task, episode, args.noise_seed)
                if key in done_keys:
                    continue
                seed = episode_seed(args.noise_seed, task, episode)
                t0 = time.perf_counter()
                trace = [] if args.trace_dir else None
                r = run_episode(eng, vae, env_args, init_states, episode, seed, (cond, neg), timers, trace,
                                args.env_seed)
                if trace is not None:
                    tdir = Path(args.trace_dir)
                    tdir.mkdir(parents=True, exist_ok=True)
                    np.savez(tdir / f"t{task}_e{episode}_s{args.noise_seed}.npz",
                             acts=np.stack(trace) if trace else np.zeros((0, 7, 4, 4), np.float32),
                             steps=r["env_timesteps"])
                row = {"suite": args.suite, "task": task, "prompt": prompt, "episode": episode,
                       "noise_seed": args.noise_seed, **r}
                with results.open("a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(f"- task {task} ep {episode}: success {int(r['success'])}  "
                      f"steps {r['env_timesteps']}  chunks {r['chunks']}  wall {r['wall_s']} s  "
                      f"predict {r['predict_ms_mean']} ms  cache {r['cache_ms_mean']} ms", flush=True)
            rows = [json.loads(x) for x in results.read_text().splitlines() if x.strip()]
            mine = [x for x in rows if x["task"] == task and x["noise_seed"] == args.noise_seed]
            succ = sum(int(x["success"]) for x in mine)
            per_task[task] = {"prompt": prompt, "episodes": len(mine), "successes": succ}
            print(f"[lingbot] {args.suite} task {task}: {succ}/{len(mine)}", flush=True)
    finally:
        eng_close = getattr(eng, "close", None)
        if eng_close:
            eng_close()

    rows = [json.loads(x) for x in results.read_text().splitlines() if x.strip()]
    mine = [x for x in rows if x["noise_seed"] == args.noise_seed and x["suite"] == args.suite]
    total = len(mine)
    succ = sum(int(x["success"]) for x in mine)
    summary = {
        "suite": args.suite,
        "noise_seed": args.noise_seed,
        "episodes": total,
        "successes": succ,
        "success_rate": round(succ / total, 4) if total else None,
        "per_task": per_task,
        "predict_ms_mean": round(float(np.mean(timers["predict"])), 1) if timers["predict"] else None,
        "cache_ms_mean": round(float(np.mean(timers["cache"])), 1) if timers["cache"] else None,
        "wall_s": round(time.perf_counter() - t_all, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[lingbot] {args.suite} noise_seed {args.noise_seed}: {succ}/{total}", flush=True)


if __name__ == "__main__":
    main()
