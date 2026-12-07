#!/usr/bin/env python3
"""PyTorch baseline on this GPU: LeRobot's SmolVLA (or pi0.5) eager and with torch.compile.

The cross-check behind citing VLA-HWBench's PyTorch numbers for this platform
(arXiv 2610.34717, Ryzen AI Max+ PRO 395, ROCm 7.2, PyTorch 2.14, LeRobot
0.6.1): the same checkpoint and software on this machine, so that their
numbers and ours describe the same chip.

Times policy.predict_action_chunk on a batch the policy's own pre-processor
built (images, state, tokenized task), with a device synchronize around each
call: one full inference call, as vla-hip's p50 is. Host pre-processing
(tokenization, normalization) is timed apart.

    python bench/lerobot_baseline.py [--policy smolvla|pi05] [--compile none|max-autotune|reduce-overhead]
                                     [--iters 30] [--warmup 10]

Run with the ROCm PyTorch venv (torch 2.14.1+rocm7.2, lerobot 0.6.1).
"""
import argparse
import statistics
import time

import torch

REPOS = {"smolvla": "HuggingFaceVLA/smolvla_libero", "pi05": "lerobot/pi05_libero_base"}
TASK = "put the black bowl in the bottom drawer of the cabinet and close it"


def load(policy_name, repo, compile_mode):
    from lerobot.configs.policies import PreTrainedConfig
    if policy_name == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as Policy
    else:
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy as Policy
    cfg = PreTrainedConfig.from_pretrained(repo)
    cfg.device = "cuda"
    if compile_mode != "none":
        cfg.compile_model = True
        cfg.compile_mode = compile_mode
    policy = Policy.from_pretrained(repo, config=cfg).to("cuda").eval()
    return policy, cfg


def make_batch(cfg):
    batch = {"task": TASK}
    for key, ft in cfg.image_features.items():
        batch[key] = torch.rand(1, *ft.shape)
    state = cfg.robot_state_feature
    if state is not None:
        batch["observation.state"] = torch.zeros(1, *state.shape)
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=list(REPOS), default="smolvla")
    ap.add_argument("--repo")
    ap.add_argument("--compile", default="none", choices=["none", "max-autotune", "reduce-overhead", "default"])
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=10)
    a = ap.parse_args()
    repo = a.repo or REPOS[a.policy]

    from lerobot.policies.factory import make_pre_post_processors
    policy, cfg = load(a.policy, repo, a.compile)
    pre, _ = make_pre_post_processors(cfg, pretrained_path=repo)
    raw = make_batch(cfg)
    views = len(cfg.image_features)

    t = time.perf_counter()
    obs = pre(dict(raw))
    pre_ms = (time.perf_counter() - t) * 1e3

    for _ in range(a.warmup):
        policy.reset()
        policy.predict_action_chunk(obs)
    torch.cuda.synchronize()
    ms = []
    for _ in range(a.iters):
        policy.reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = policy.predict_action_chunk(obs)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t) * 1e3)
    ms.sort()
    p95 = ms[min(len(ms) - 1, int(round(0.95 * (len(ms) - 1))))]
    print(f"lerobot_ms policy={a.policy} compile={a.compile} views={views} chunk={tuple(out.shape)} "
          f"p50={statistics.median(ms):.2f} p95={p95:.2f} min={ms[0]:.2f} runs={len(ms)} "
          f"pre_ms={pre_ms:.2f} torch={torch.__version__}")


if __name__ == "__main__":
    main()
