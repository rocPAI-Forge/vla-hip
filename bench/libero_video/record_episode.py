#!/usr/bin/env python3
"""One LIBERO episode for the side-by-side videos, through vla.cpp's eval client
stack: the same VlaCppClient, pipeline adapters, LiberoEnv and video frames as
eval/client/run_sim_client_direct.py, with two changes. --episode-index picks
the initial state (the stock client walks them in order and skips one after
every success, since LiberoEnv resets itself inside step() then). And the
episode runs --extra-steps past the first step where LIBERO's success check
holds, where the stock env stops. episode.json records that step, the steps
run and whether the check still holds at the end. Run it with LIBERO's python
against a running python/vla_hip_server.py (bench/libero_video/run_scene.sh).
"""
import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--arch", required=True, help="pi05 | smolvla | gr00t_n1_7")
ap.add_argument("--vla-addr", default="tcp://localhost:5690")
ap.add_argument("--vla-cpp", default=os.environ.get("VLA_CPP",
                str(Path(__file__).resolve().parents[2].parent / "vla.cpp")))
ap.add_argument("--task", default="libero_10")
ap.add_argument("--task-id", type=int, required=True)
ap.add_argument("--episode-index", type=int, default=0, help="initial state of the task")
ap.add_argument("--n-action-steps", type=int, required=True, help="actions replayed per chunk")
ap.add_argument("--output-dir", required=True)
ap.add_argument("--tokenizer")
ap.add_argument("--stats-json")
ap.add_argument("--extra-steps", type=int, default=30, help="steps past the success check (20 Hz)")
ap.add_argument("--seed", type=int, default=42, help="LIBERO env seed, as the stock client")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--realtime", action="store_true",
                help="hold each action for 1/20 s of wall time, so the episode runs at LIBERO's control rate")
a = ap.parse_args()

sys.path.insert(0, str(Path(a.vla_cpp) / "eval"))
import gymnasium as gym  # noqa: E402

import sim.libero  # noqa: E402,F401  registers the LIBERO envs
from client.adapters import Gr00tPipelineAdapter, LeRobotPipelineAdapter  # noqa: E402
from client.vla_cpp_client import VlaCppClient  # noqa: E402

out = Path(a.output_dir)
out.mkdir(parents=True, exist_ok=True)
client = VlaCppClient(vla_addr=a.vla_addr, arch=a.arch, tokenizer_name=a.tokenizer, image_size=None,
                      max_state_dim=None, real_action_dim=7,
                      image_keys=["observation.images.image", "observation.images.image2"],
                      max_length=None, recv_timeout_ms=600_000, n_action_steps=a.n_action_steps,
                      stats_json=a.stats_json, bitvla_unnorm_key=None)
client = (Gr00tPipelineAdapter(client=client) if a.arch in ("gr00t_n1_6", "gr00t_n1_7")
          else LeRobotPipelineAdapter(client=client))
env = gym.make(f"{a.task}/task_{a.task_id}", seed=a.seed, video_fps=a.fps, output_video_dir=out,
               video_view_mode="multi-view", episode_index=a.episode_index)
state = {"success_step": None, "success": False}


def step(self, action):
    """LiberoEnv.step without the reset on success, stopping extra_steps later.
    LIBERO's own step returns done = its success check; robosuite only ends the
    episode at its horizon, which raises here."""
    try:
        raw_obs, reward, _, info = self._env.step(action)
    except ValueError as e:
        if "terminated episode" not in str(e):
            raise
        self._finalize_episode_video()
        return self._last_obs, 0.0, True, False, {"is_success": state["success"]}
    ok = bool(self._env.check_success())
    obs = self._format_raw_obs(raw_obs)
    self._last_obs = obs
    self._append_video_frame(obs)
    self._step_id += 1
    if ok and state["success_step"] is None:
        state["success_step"] = self._step_id
    state["success"] = ok
    stop = state["success_step"] is not None and self._step_id >= state["success_step"] + a.extra_steps
    truncated = state["success_step"] is None and self._step_id >= self._max_episode_steps
    if stop or truncated:
        self._finalize_episode_video()
    info.update({"is_success": ok})
    return obs, reward, stop, truncated, info


inner = env.unwrapped
inner.step = types.MethodType(step, inner)
client.reset()
obs, _ = env.reset()
steps, clock = 0, []
while True:
    t0 = time.monotonic()
    action = client.get_action(obs)  # a request every n_action_steps steps, from the chunk otherwise
    t1 = time.monotonic()
    obs, _, term, trunc, _ = env.step(action)
    clock.append((round(t0, 4), round(t1, 4)))
    steps += 1
    if term or trunc:
        break
    if a.realtime:
        time.sleep(max(0.0, t1 + 0.05 - time.monotonic()))
env.close()
# time.monotonic() of each step's get_action call and its answer: grid.py lines the samples of
# bench/libero_video/sample_usage.py up with the video's timeline through them
(out / "clock.json").write_text(json.dumps({"realtime": a.realtime, "steps": clock}))
res = {"suite": a.task, "task_id": a.task_id, "episode_index": a.episode_index, "task": inner.task_description,
       "scene": inner.task, "success_step": state["success_step"], "steps": steps,
       "success_at_end": state["success"], "extra_steps": a.extra_steps, "replay": a.n_action_steps}
(out / "episode.json").write_text(json.dumps(res, indent=1))
print(f"success_step={state['success_step']} steps={steps} success_at_end={state['success']}")
