#!/usr/bin/env python3
"""Reset every RoboCasa task of Xiaomi's eval_robocasa/main.py and time it.

    MUJOCO_GL=egl robocasa-venv/bin/python bench/xr1_env_check.py \
        --xr1-repo /home/amd/Repo/Xiaomi-Robotics-1 [--steps 20] [TASK ...]

Runs the client's own create_env / render_obs on seed 0 for each of the 24
tasks, steps the environment with zero actions, and prints the instruction, the
three camera frames' shape, the 8-wide proprioceptive state and the seconds
spent in make+reset, one render, and one step. It proves the assets, the
renderer and the observation code work before a long closed-loop run.
"""
import argparse
import importlib.util
import os
import sys
import time

import numpy as np


def load_client(repo):
    path = os.path.join(repo, "eval_robocasa", "main.py")
    spec = importlib.util.spec_from_file_location("xr1_eval_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xr1-repo", default="/home/amd/Repo/Xiaomi-Robotics-1")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("tasks", nargs="*")
    a = ap.parse_args()
    m = load_client(a.xr1_repo)
    tasks = a.tasks or list(m.TASK_MAX_STEPS)
    bad = 0
    for t in tasks:
        try:
            t0 = time.time()
            env = m.create_env(env_name=t, render_onscreen=False, seed=a.seed)
            env.reset()
            c = env.robots[0].composite_controller
            b2w = np.eye(4)
            b2w[:3, :3] = c.part_controllers[c.arms[0]].origin_ori
            b2w[:3, 3] = c.part_controllers[c.arms[0]].origin_pos
            t1 = time.time()
            rgbs, prop, eef = m.render_obs(env, m.camera_names, b2w)
            t2 = time.time()
            act = np.zeros(env.action_spec[0].shape)
            for _ in range(a.steps):
                env.step(act)
            t3 = time.time()
            print(f"{t:24s} ok  reset {t1 - t0:5.1f}s render {1e3 * (t2 - t1):5.0f}ms "
                  f"step {1e3 * (t3 - t2) / a.steps:5.1f}ms  rgbs {rgbs.shape} "
                  f"state {prop.shape} max {np.abs(prop).max():.2f} | "
                  f"{env.get_ep_meta()['lang']}", flush=True)
            env.close()
        except Exception as e:  # report every task, do not stop at the first
            bad += 1
            print(f"{t:24s} FAIL {type(e).__name__}: {e}", flush=True)
            if os.environ.get("XR1_TRACE"):
                import traceback; traceback.print_exc()
    print(f"{len(tasks) - bad}/{len(tasks)} tasks ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
