#!/usr/bin/env python3
"""python/xr1_server.py against Xiaomi-Robotics-1's own client path.

Starts the server on libvla_hip.so, then does what eval_robocasa/main.py's
EvalClient does for each gate set under tests/data/xr1_gate: HF processor ->
pickled request -> length-prefixed socket -> reply -> processor.decode_action.
The decoded chunk must stay within the gate's bar of ref.f32 (the u8 views are
rebuilt from pixel_values; the set's own noise goes in a test-only "noise" key).

Needs torch and transformers 4.57.1 (.cache/xr1/ref-venv):
    .cache/xr1/ref-venv/bin/python tests/test_xr1_server.py [--gguf G] [--model DIR]
"""

import argparse
import pickle
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "python"))
import xr1_reference as R  # noqa: E402


def call(sock, data):
    body = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">I", len(body)) + body)
    head = b""
    while len(head) < 4:
        head += sock.recv(4 - len(head))
    n = struct.unpack(">I", head)[0]
    buf = b""
    while len(buf) < n:
        buf += sock.recv(n - len(buf))
    return pickle.loads(buf)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", default="/home/amd/HF-MODELS/xr1/xr1.gguf")
    ap.add_argument("--model", default="/home/amd/HF-MODELS/xr1/hf")
    ap.add_argument("--port", type=int, default=10186)
    ap.add_argument("--sets", type=Path, nargs="*", default=sorted((ROOT / "tests/data/xr1_gate").glob("syn[0-2]")))
    a = ap.parse_args()

    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True, use_fast=False)
    server = subprocess.Popen([sys.executable, str(ROOT / "python/xr1_server.py"), "--gguf", a.gguf,
                               "--model", a.model, "--port", str(a.port)],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    fail = 0
    try:
        for _ in range(240):
            try:
                sock = socket.create_connection(("localhost", a.port), timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    raise SystemExit("server exited:\n" + server.stdout.read())
                time.sleep(1)
        else:
            raise SystemExit("server did not come up")
        sock.settimeout(120)
        for d in a.sets:
            images, instruction, state, noise = R.load_set(d)
            padded = np.zeros(R.STATE_DIM, np.float32)
            padded[: state.size] = state
            data = proc.apply_chat_template(
                R.messages(instruction, images), tokenize=True, return_dict=True, return_tensors="pt",
                state=padded.reshape(1, 1, R.STATE_DIM), robot_type=R.ROBOT)
            req = dict(data)
            req["task_id"], req["seed"] = R.ROBOT, 42
            req["noise"] = torch.from_numpy(noise)  # the set's own noise, so ref.f32 applies
            got = proc.decode_action(call(sock, req), robot_type=R.ROBOT)[0].numpy()
            ids = req["input_ids"][0].numpy().astype(np.int32)
            ref = np.fromfile(d / "ref.f32", np.float32).reshape(R.CHUNK, R.STATE_DIM)
            err = np.abs(got[:, :7] - ref[:, :7]).max()
            print(f"{d.name}: {ids.size} tokens, max|server - ref| {err:.3e}")
            if err > 3e-2:
                fail = 1
            if not np.isfinite(got).all() or np.abs(got[:, :7]).max() > 5:
                fail = 1
    finally:
        server.terminate()
        server.wait(timeout=30)
    print("xr1 server: " + ("FAIL" if fail else "ok"))
    sys.exit(fail)


if __name__ == "__main__":
    main()
