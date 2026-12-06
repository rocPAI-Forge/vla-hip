"""LingBot-VLA-V2 closed loop on RoboTwin 2.0, one episode per seed, through vla-hip.

Follows Robbyant/lingbot-vla-v2's experiment/robotwin client: each step sends
the three cameras (head, left wrist, right wrist), the 14-joint
``joint_action`` vector and the task text; the 50 x 14 chunk comes back and is
executed in order with take_action(qpos) before the next inference.

Setup (see docs/lingbot-vla2.md#robotwin):
  - a RoboTwin checkout at 13c3c47 with tools/robotwin_curobo_stub.patch
    applied (curobo is CUDA-only; the stub keeps robot.reset() working, and the
    scripted expert, which needs curobo planning, cannot run);
  - the RoboTwin 2.0 assets unpacked into RoboTwin/assets;
  - the LingBot-VLA-V2 post-trained GGUF (LINGBOT_VLA2_GGUF) and its mmproj.

    ROBOTWIN_DIR=/path/to/RoboTwin python python/lingbot_robotwin.py \\
        [--task beat_block_hammer] [--seeds 0-9] [--out DIR] [--video] [--denoise hip]

--denoise runs OIDN 2.5.1 (OIDN_DIR; python/oidn_denoise.py) on the camera frames, on the
AMD GPU: sapien's own denoiser needs CUDA and fails here.

Differences from the upstream client, all stated in docs/lingbot-vla2.md:
  - images are resized as the server resizes them (torch bilinear with
    antialias to 256 x 256, float RGB in [0, 1]);
  - the noise is numpy's standard normal (upstream draws it on the GPU), so
    rollouts follow the same distribution, not the same samples;
  - the prompt is the ChatML user turn of the task text, bit-exact with the
    upstream tokenizer's output on the 8 gate sets;
  - only tasks whose instruction placeholders the scene itself determines are
    supported (beat_block_hammer); the upstream fills them from the scripted
    expert's episode info, which needs curobo.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import vla_hip  # noqa: E402

SIDE = 256
NOISE_DIM = 55  # the upstream action space; the engine's noise is chunk x 55
DEFAULT_GGUF = "/home/amd/HF-MODELS/lingbot-vla2-robotwin/lingbot-vla2.gguf"
DEFAULT_TOKENIZER = "/home/amd/HF-MODELS/lingbot-vla-v2-robotwin/hf/checkpoints/global_step_50000/hf_ckpt"


def prompt_tokens(tok, text):
    """The ChatML user turn the upstream tokenizer produces for the task text (unpadded)."""
    ids = tok(f"<|im_start|>user\n{text}<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return np.asarray(ids, np.int32)


def view(rgb):
    """240 x 320 uint8 RGB -> 256 x 256 float RGB in [0, 1], resized as the server does."""
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()[None]
    y = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", align_corners=False, antialias=True)[0]
    return (y.permute(1, 2, 0).numpy() / 255.0).astype(np.float32)


def build_args(robotwin, task_name):
    """The task args of script/eval_policy.py, for the demo_clean config with one embodiment."""
    import yaml
    cfg = Path(robotwin) / "task_config" / "demo_clean.yml"
    args = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    args.update(task_name=task_name, task_config="demo_clean", ckpt_setting="lingbot", policy_name="lingbot")
    types = yaml.safe_load((Path(robotwin) / "task_config" / "_embodiment_config.yml").read_text(encoding="utf-8"))
    cams = yaml.safe_load((Path(robotwin) / "task_config" / "_camera_config.yml").read_text(encoding="utf-8"))
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cams[head]["h"], cams[head]["w"]
    robot_file = types[args["embodiment"][0]]["file_path"]
    robot_file = str(Path(robotwin) / robot_file) if not os.path.isabs(robot_file) else robot_file
    emb = yaml.safe_load((Path(robot_file) / "config.yml").read_text(encoding="utf-8"))
    args.update(left_robot_file=robot_file, right_robot_file=robot_file, dual_arm_embodied=True,
                left_embodiment_config=emb, right_embodiment_config=emb, eval_mode=True,
                render_freq=0, eval_video_log=False, clear_cache_freq=5)
    return args


def cam_rgb(obs, den):
    """The head, left-wrist and right-wrist RGB frames of an observation, denoised if ``den`` is given."""
    o = obs["observation"]
    frames = [o["head_camera"]["rgb"], o["left_camera"]["rgb"], o["right_camera"]["rgb"]]
    return [den(f) for f in frames] if den else frames


class Video:
    """Side-by-side head | left wrist | right wrist frames, one per simulator step, to an mp4."""

    def __init__(self, path, fps=10):
        import subprocess
        self.path = path
        self.proc = None
        self.fps = fps
        self._open = lambda w, h: subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", f"{w}x{h}", "-framerate", str(fps), "-i", "-", "-pix_fmt", "yuv420p",
             "-vcodec", "libx264", "-crf", "23", str(path)], stdin=subprocess.PIPE)

    def add(self, frames):
        frame = np.concatenate(frames, axis=1)
        if self.proc is None:
            self.proc = self._open(frame.shape[1], frame.shape[0])
        self.proc.stdin.write(np.ascontiguousarray(frame, np.uint8).tobytes())

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()


def run_episode(robotwin, model, tok, task_name, seed, out_dir, video=False, den=None):
    from script.eval_policy import class_decorator
    from description.utils.generate_episode_instructions import generate_episode_descriptions
    from PIL import Image

    env = class_decorator(task_name)
    env.setup_demo(now_ep_num=0, seed=100000 * (1 + seed), is_test=True, **build_args(robotwin, task_name))

    # the instruction placeholders this scene determines: the arm follows the block's side
    block_x = float(env.block.get_functional_point(0, "pose").p[0])
    info = {"{A}": "020_hammer/base0", "{a}": "left" if block_x < 0 else "right"}
    np.random.seed(seed)
    random.seed(seed)
    text = str(np.random.choice(generate_episode_descriptions(task_name, [info], 1)[0]["seen"]))
    env.set_instruction(instruction=text)
    tokens = prompt_tokens(tok, text)

    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    lat, states, actions = [], [], []
    chunk = 0
    vid = Video(out_dir / f"{task_name}_s{seed}.mp4") if video else None
    if vid is not None:
        vid.add(cam_rgb(env.get_obs(), den))
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        obs = env.get_obs()
        images = [view(f) for f in cam_rgb(obs, den)]
        state = np.asarray(obs["joint_action"]["vector"], np.float32)
        noise = rng.standard_normal((model.chunk, NOISE_DIM)).astype(np.float32)

        t = time.time()
        act = model.predict(images, tokens, noise=noise, state=state)
        lat.append((time.time() - t) * 1e3)
        states.append(state.copy())
        actions.append(act.copy())
        if chunk == 0:
            Image.fromarray((images[0] * 255).round().astype(np.uint8)).save(out_dir / "head_start.png")
        for a in act:
            env.take_action(a.astype(np.float64), action_type="qpos")
            if vid is not None:
                vid.add(cam_rgb(env.get_obs(), den))
            if env.eval_success or env.take_action_cnt >= env.step_lim:
                break
        chunk += 1

    if vid is not None:
        vid.close()
    final = cam_rgb(env.get_obs(), den)[0]
    Image.fromarray(final).save(out_dir / f"head_final_t{env.take_action_cnt:03d}.png")
    np.savez(out_dir / "chunks.npz", states=np.stack(states), actions=np.stack(actions))
    result = dict(task=task_name, seed=seed, text=text, steps=env.take_action_cnt, step_lim=env.step_lim,
                  success=bool(env.eval_success), median_infer_ms=float(np.median(lat)), chunks=len(lat))
    env.close_env()
    return result


def parse_seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="beat_block_hammer")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=str(HERE.parent / "outputs" / "robotwin"))
    ap.add_argument("--denoise", choices=["none", "hip", "cpu"], default="none",
                    help="OIDN 2.5.1 (OIDN_DIR) on every camera frame, before the policy and the video; "
                         "sapien's own denoiser needs CUDA, so the frames are otherwise the raw 32 spp render")
    ap.add_argument("--video", action="store_true", help="record every step (head | left | right) to an mp4")
    args = ap.parse_args()

    robotwin = os.environ.get("ROBOTWIN_DIR")
    if not robotwin:
        sys.exit("set ROBOTWIN_DIR to the RoboTwin checkout (13c3c47 with the curobo stub)")
    sys.path.insert(0, robotwin)
    sys.path.insert(0, str(Path(robotwin) / "policy"))
    sys.path.insert(0, str(Path(robotwin) / "description" / "utils"))
    os.chdir(robotwin)
    import warnings
    warnings.simplefilter("ignore")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ.get("LINGBOT_TOKENIZER", DEFAULT_TOKENIZER))
    gguf = os.environ.get("LINGBOT_VLA2_GGUF", DEFAULT_GGUF)
    model = vla_hip.Model(gguf, max_views=3)
    assert model.action_dim == 14 and model.image_side == SIDE, (model.action_dim, model.image_side)

    den = None
    if args.denoise != "none":
        from oidn_denoise import Denoiser
        den = Denoiser(args.denoise)
    results = []
    for seed in parse_seeds(args.seeds):
        out_dir = Path(args.out) / f"{args.task}_s{seed}"
        r = run_episode(robotwin, model, tok, args.task, seed, out_dir, video=args.video, den=den)
        results.append(r)
        print(f"RESULT {r}", flush=True)
    n_ok = sum(r["success"] for r in results)
    print(f"SUMMARY {args.task}: {n_ok}/{len(results)} success", flush=True)


if __name__ == "__main__":
    main()
