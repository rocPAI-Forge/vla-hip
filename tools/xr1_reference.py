#!/usr/bin/env python3
"""Xiaomi-Robotics-1's own PyTorch model on CPU, as the numeric reference.

vla.cpp and Embodied.cpp have no XR1 engine, so the oracle is the checkpoint's
modeling_mibot.py (transformers 4.57.1, trust_remote_code) run on the CPU in
float32 (weights widened from bf16), fed the same pixels, prompt, state and
initial noise the engine gets. The evaluator's own server runs bf16 on a GPU;
``--dtype bf16`` reproduces that on the CPU for the distance between the two.

  gen    write one gate input set: images, tokens, state, noise and ref.f32
  run    predict for existing sets in place (ref.f32 / ref_bf16.f32)
  time   one set, wall time of a predict (processor excluded) after a warmup:
         `time SET [--runs N]` prints each run and the median, in ms

An input set is a directory:

  image0.rgb .. imageN.rgb   256 x 256 x 3 uint8, the views as the client sends
                             them (after its 0.95 centre crop and resize back)
  instruction.txt            the task text of the prompt
  state.f32                  60 floats (the 8 live dims zero-padded)
  noise.f32                  10 x 60 floats, the initial x of the Euler loop
  tokens.i32                 the prompt ids from the model's own processor
  ref.f32                    10 x 60, decoded: x * std + mean

Run with the venv holding torch + transformers 4.57.1 (.cache/xr1/ref-venv).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROBOT = "robocasa_mg"
VIEWS = 3
SIDE = 256
STATE_DIM = 60
CHUNK = 10


def messages(instruction: str, images):
    """eval_robocasa/main.py: two base views, then the wrist view."""
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "The following observations are captured from multiple views.\n# Base View\n"},
                {"type": "image", "image": images[0]},
                {"type": "image", "image": images[1]},
                {"type": "text", "text": "\n# Left-Wrist View\n"},
                {"type": "image", "image": images[2]},
                {"type": "text", "text": f"\nGenerate robot actions for the task:\n{instruction} /no_cot"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
    ]


def load_set(d: Path):
    images = [Image.fromarray(np.fromfile(d / f"image{i}.rgb", np.uint8).reshape(SIDE, SIDE, 3))
              for i in range(VIEWS)]
    instruction = (d / "instruction.txt").read_text().strip()
    state = np.fromfile(d / "state.f32", np.float32)
    noise = np.fromfile(d / "noise.f32", np.float32).reshape(1, CHUNK, STATE_DIM)
    return images, instruction, state, noise


class Reference:
    def __init__(self, model_dir: str, dtype: str):
        from transformers import AutoModel, AutoProcessor

        self.dtype = torch.float32 if dtype == "f32" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True, use_fast=False)
        self.model = AutoModel.from_pretrained(
            model_dir, trust_remote_code=True, attn_implementation="eager", dtype=self.dtype
        ).to(self.dtype).eval()
        self.model.t_embedder.dtype = self.dtype  # hard-coded bf16 in TimestepEmbedder

    def inputs(self, images, instruction, state):
        padded = np.zeros(STATE_DIM, np.float32)
        padded[: state.size] = state
        return self.processor.apply_chat_template(
            messages(instruction, images), tokenize=True, return_dict=True, return_tensors="pt",
            state=padded.reshape(1, 1, STATE_DIM), robot_type=ROBOT,
        )

    @torch.no_grad()
    def predict(self, data, noise):
        batch = {k: (v.to(self.dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                 for k, v in dict(data).items()}
        batch["seed"] = 42
        want = torch.from_numpy(noise).to(self.dtype)
        original = torch.randn_like
        torch.randn_like = lambda x, **kw: want.to(x.dtype).reshape(x.shape)
        try:
            out = self.model(**batch).actions
        finally:
            torch.randn_like = original
        return self.processor.decode_action(out.float(), robot_type=ROBOT)[0].numpy()


def write_set(d: Path, images, instruction, state, noise, tokens, ref, name="ref.f32"):
    d.mkdir(parents=True, exist_ok=True)
    for i, im in enumerate(images):
        np.asarray(im, np.uint8).tofile(d / f"image{i}.rgb")
    (d / "instruction.txt").write_text(instruction + "\n")
    padded = np.zeros(STATE_DIM, np.float32)
    padded[: state.size] = state
    padded.tofile(d / "state.f32")
    np.asarray(noise, np.float32).reshape(-1).tofile(d / "noise.f32")
    np.asarray(tokens, np.int32).tofile(d / "tokens.i32")
    np.asarray(ref, np.float32).reshape(-1).tofile(d / name)


def synthetic(seed: int):
    """Smooth gradients plus blobs, one pattern per view and per seed."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32) / SIDE
    views = []
    for v in range(VIEWS):
        img = np.stack([
            0.5 + 0.4 * np.sin(2 * np.pi * (xx * (v + 1) + rng.random())),
            0.5 + 0.4 * np.cos(2 * np.pi * (yy * (v + 2) + rng.random())),
            0.5 + 0.3 * (xx - yy),
        ], -1)
        for _ in range(4):
            cx, cy, r = rng.random() * SIDE, rng.random() * SIDE, 12 + rng.random() * 30
            mask = (xx * SIDE - cx) ** 2 + (yy * SIDE - cy) ** 2 < r * r
            img[mask] = rng.random(3)
        views.append(np.clip(img * 255, 0, 255).astype(np.uint8))
    state = np.concatenate([rng.uniform(-1, 1, 7) * 0.5, rng.uniform(0, 0.04, 1)]).astype(np.float32)
    noise = rng.standard_normal((1, CHUNK, STATE_DIM)).astype(np.float32)
    return views, state, noise


TASKS = [
    "pick the apple from the counter and place it in the sink",
    "open the single door of the cabinet",
    "turn on the microwave",
    "press the button on the coffee machine",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/home/amd/HF-MODELS/xr1/hf")
    ap.add_argument("--dtype", default="f32", choices=["f32", "bf16"])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen", help="write a synthetic or recorded input set and its reference")
    g.add_argument("out", type=Path)
    g.add_argument("--seed", type=int, default=0, help="synthetic images / state / noise")
    g.add_argument("--task", type=int, default=0, help="index into the synthetic task list")
    g.add_argument("--request", type=Path, help="recorded npz (images, instruction, state, noise)")
    r = sub.add_parser("run", help="reference for existing sets")
    r.add_argument("sets", type=Path, nargs="+")
    t = sub.add_parser("time", help="latency of a predict on one set")
    t.add_argument("set", type=Path)
    t.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()

    torch.set_num_threads(int(__import__("os").environ.get("XR1_REF_THREADS", "16")))
    ref = Reference(a.model, a.dtype)
    name = "ref.f32" if a.dtype == "f32" else "ref_bf16.f32"
    if a.cmd == "gen":
        if a.request:
            z = np.load(a.request, allow_pickle=False)
            views = [z["images"][i] for i in range(VIEWS)]
            instruction, state, noise = str(z["instruction"]), z["state"], z["noise"].reshape(1, CHUNK, STATE_DIM)
        else:
            views, state, noise = synthetic(a.seed)
            instruction = TASKS[a.task % len(TASKS)]
        data = ref.inputs([Image.fromarray(v) for v in views], instruction, state)
        out = ref.predict(data, noise)
        write_set(a.out, views, instruction, state, noise, data["input_ids"][0].numpy(), out, name)
        print(f"{a.out}: {data['input_ids'].shape[1]} tokens, |ref| max {np.abs(out[:, :7]).max():.3f}")
    elif a.cmd == "time":
        import statistics
        import time

        images, instruction, state, noise = load_set(a.set)
        data = ref.inputs(images, instruction, state)
        ref.predict(data, noise)  # warmup
        ms = []
        for _ in range(a.runs):
            t0 = time.perf_counter()
            ref.predict(data, noise)
            ms.append(1e3 * (time.perf_counter() - t0))
            print(f"{a.dtype} predict {ms[-1]:.1f} ms", flush=True)
        print(f"{a.dtype} median {statistics.median(ms):.1f} ms over {a.runs} runs, "
              f"{torch.get_num_threads()} threads")
    else:
        for d in a.sets:
            images, instruction, state, noise = load_set(d)
            data = ref.inputs(images, instruction, state)
            out = ref.predict(data, noise)
            out.astype(np.float32).reshape(-1).tofile(d / name)
            np.asarray(data["input_ids"][0].numpy(), np.int32).tofile(d / "tokens.i32")
            print(f"{d}: wrote {name}")


if __name__ == "__main__":
    sys.exit(main())
