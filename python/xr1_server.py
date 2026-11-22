#!/usr/bin/env python3
"""vla-hip behind Xiaomi-Robotics-1's own evaluation protocol.

deploy/server.py of github.com/XiaomiRobotics/Xiaomi-Robotics-1 loads the HF
model and answers pickled requests over a length-prefixed socket; eval_robocasa/
main.py (and the RoboCasa365 / VLABench clients) talk to it unchanged. This is
the same server on libvla_hip.so: a request is the HF processor's output
(input_ids, pixel_values, image_grid_thw, state, action_mask) plus ``task_id``
and ``seed``; the reply is the pickled normalized chunk ``[1, chunk, dim]``
that the client decodes with ``x * std + mean``.

What the engine takes instead of the processor's tensors:

  - the prompt ids as they are;
  - the pixels: pixel_values is the u8 image / 255, normalized by 0.5 / 0.5 and
    cut into 16 x 16 x 2 patches in merge-block order; it is cut back into the
    three u8 views (exact: the bf16 rounding of those values is below half a
    grey level), the engine patches them again itself;
  - the initial noise: ``torch.randn`` bf16 of the action mask's shape from
    ``seed`` (``--noise-seed`` adds to it for a second run). The reference
    server draws it on the GPU's generator; on the CPU it is another draw of
    the same distribution.

The engine returns decoded actions (``mean + std * x``); the reply undoes that.

    python python/xr1_server.py --gguf xr1.gguf --model <HF dir> --port 10086
    VLA_HIP_EXPERT_I8=1 ...                 int8 DiT weights
    --record DIR --record-every N           raw requests as DIR/req_NNNN.npz
"""

from __future__ import annotations

import argparse
import json
import pickle
import socket
import socketserver
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vla_hip  # noqa: E402

PATCH, MERGE, TEMPORAL = 16, 2, 2
PROMPT_HEAD = "Generate robot actions for the task:\n"
PROMPT_TAIL = " /no_cot"


def merge_block_order(grid: int, merge: int = MERGE):
    """(row, col) of patch s in the processor's order: block row, block col, then inside the block."""
    s = np.arange(grid * grid)
    wj = s % merge
    wi = (s // merge) % merge
    bc = (s // (merge * merge)) % (grid // merge)
    br = s // (merge * merge * (grid // merge))
    return br * merge + wi, bc * merge + wj


def views_from_pixels(pixel_values: torch.Tensor, grids: torch.Tensor) -> list[np.ndarray]:
    """Cut the processor's patch tensor back into u8 [side, side, 3] views."""
    pv = pixel_values.float().numpy()
    out, at = [], 0
    for t, h, w in grids.tolist():
        if t != 1 or h != w:
            raise ValueError(f"image_grid_thw {(t, h, w)}: expected one square frame per image")
        n = h * w
        p = pv[at:at + n].reshape(n, 3, TEMPORAL, PATCH, PATCH)[:, :, 0]
        row, col = merge_block_order(h)
        img = np.empty((h * PATCH, w * PATCH, 3), np.uint8)
        px = np.clip(np.rint((p * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
        for s in range(n):
            img[row[s] * PATCH:(row[s] + 1) * PATCH, col[s] * PATCH:(col[s] + 1) * PATCH] = px[s].transpose(1, 2, 0)
        out.append(img)
        at += n
    return out


class Xr1Server:
    def __init__(self, gguf, model_dir, robot="robocasa_mg", noise_seed=0, record=None, every=1, limit=0):
        pre = json.loads((Path(model_dir) / "preprocessor_config.json").read_text())["action_config"][robot]
        self.mean = np.asarray(pre["mean"], np.float32).reshape(-1, np.asarray(pre["mean"]).shape[-1])[0]
        self.std = np.asarray(pre["std"], np.float32).reshape(-1, self.mean.size)[0]
        self.model = vla_hip.Model(gguf, max_views=3)
        self.chunk, self.dim = self.model.chunk, self.model.max_action_dim
        self.noise_seed = noise_seed
        self.record, self.every, self.limit = record, max(1, every), limit
        self.n = self.saved = 0
        self.lock = threading.Lock()
        self.tok = None
        if record:
            from tokenizers import Tokenizer

            self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
            Path(record).mkdir(parents=True, exist_ok=True)

    def noise(self, seed, shape):
        g = torch.Generator().manual_seed(int(seed) + self.noise_seed)
        return torch.randn(shape, generator=g, dtype=torch.bfloat16).float().numpy().reshape(-1)

    def predict(self, req: dict) -> torch.Tensor:
        tokens = req["input_ids"][0].numpy().astype(np.int32)
        views = views_from_pixels(req["pixel_values"], req["image_grid_thw"])
        state = req["state"].float().numpy().reshape(-1)
        shape = tuple(req["action_mask"].shape)
        # "noise" is a test hook (tests/test_xr1_server.py); the evaluator's clients never send it
        noise = (req["noise"].float().numpy().reshape(-1) if "noise" in req
                 else self.noise(req.get("seed", 42), shape))
        out = self.model.predict(views, tokens, noise=noise, state=state)  # [chunk, dim] decoded
        if self.record:
            self.maybe_record(views, tokens, state, noise)
        live = self.std > 1e-5
        x = np.zeros_like(out)
        x[:, live] = (out[:, live] - self.mean[live]) / self.std[live]
        return torch.from_numpy(x).reshape(1, *out.shape)

    def maybe_record(self, views, tokens, state, noise):
        with self.lock:
            take = self.n % self.every == 0 and self.saved < self.limit
            idx = self.saved
            self.n += 1
            if take:
                self.saved += 1
        if not take:
            return
        text = self.tok.decode(tokens.tolist(), skip_special_tokens=False)
        head, tail = text.rfind(PROMPT_HEAD), text.rfind(PROMPT_TAIL)
        instruction = text[head + len(PROMPT_HEAD):tail] if head >= 0 and tail > head else ""
        np.savez(Path(self.record) / f"req_{idx:04d}.npz", images=np.stack(views), tokens=tokens,
                 state=state, noise=noise, instruction=instruction)

    def handle(self, conn: socket.socket):
        def recv_all(n):
            buf = bytearray()
            while len(buf) < n:
                chunk = conn.recv(n - len(buf))
                if not chunk:
                    return None
                buf += chunk
            return bytes(buf)

        count, total = 0, 0.0
        try:
            while True:
                head = recv_all(4)
                if not head:
                    break
                body = recv_all(struct.unpack(">I", head)[0])
                if body is None:
                    break
                t0 = time.time()
                reply = pickle.dumps(self.predict(pickle.loads(body)))
                conn.sendall(struct.pack(">I", len(reply)) + reply)
                count += 1
                total += time.time() - t0
        except Exception as exc:  # keep serving other connections
            import traceback

            traceback.print_exc()
            print(f"xr1-server: connection dropped: {exc}", flush=True)
        finally:
            conn.close()
            if count:
                print(f"xr1-server: {count} requests, {total / count * 1e3:.1f} ms mean", flush=True)

    def serve(self, host, port):
        me = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                me.handle(self.request)

        class S(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            request_queue_size = 64

        with S((host, port), H) as srv:
            print(f"xr1-server: vla-hip on {host}:{port}", flush=True)
            srv.serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default="/home/amd/HF-MODELS/xr1/xr1.gguf")
    ap.add_argument("--model", default="/home/amd/HF-MODELS/xr1/hf", help="HF dir: preprocessor_config.json")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=10086)
    ap.add_argument("--robot", default="robocasa_mg")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--record", metavar="DIR")
    ap.add_argument("--record-every", type=int, default=50)
    ap.add_argument("--record-max", type=int, default=40)
    a = ap.parse_args()
    srv = Xr1Server(a.gguf, a.model, a.robot, a.noise_seed, a.record, a.record_every, a.record_max)
    srv.serve(a.host, a.port)


if __name__ == "__main__":
    main()
