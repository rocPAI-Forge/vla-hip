#!/usr/bin/env python3
"""GR00T N1.7 on the GEAR-SONIC checkpoint, measured the way the PyTorch ROCm baseline measures its VLA (docs/gr00t-sonic.md).

    gr00t_sonic.py inputs   [--out tests/data/gr00t_sonic]
    gr00t_sonic.py openloop --gguf G [--seeds 0,1] [--per-episode 5]
    gr00t_sonic.py timing   --gguf G [--hz 0,2.5,5] [--seconds 60] [--phase]
                            [--keepalive US] [--busy-cores C,...]

Model: wsagi/GR00T-N1.7-G1-SONIC-BonesSeed-V2 through vla.cpp's
scripts/convert_gr00t_n1_7_to_gguf.py, embodiment unitree_g1_sonic (this script
sets VLA_GR00T_EMBODIMENT; the vla-hip and vla-oracle CLIs need it set by hand).
Data: wsagi/SONIC-VLA-BonesSeed-V2, 54 episodes, one 640x480 ego view at 50 fps.
Paths: SONIC_CKPT (the checkpoint directory), SONIC_DS (the dataset) and
GR00T_SONIC_GGUF (default $SONIC_CKPT/gr00t-sonic.gguf), or --stats / --ds /
--gguf.
Observations follow the eval path of Isaac-GR00T 3df8b38, the commit that added
the embodiment and the one the PyTorch ROCm baseline pins; vla.cpp's client does the same:

- image: letterbox to square, shortest edge 256 (INTER_AREA), centre crop of
  0.95, shortest edge 256;
- prompt: lower case without punctuation in the Qwen3-VL chat template, one
  view of 64 image tokens, 72-76 tokens in all;
- state: the eight groups of meta/modality.json in the processor's order, each
  mapped from [q01, q99] to [-1, 1] and clipped (0 where q01 = q99), zero-padded
  to 132;
- actions: the first 78 of the 132 output dims (motion token 64, hands 2 x 7)
  from [-1, 1] back to [q01, q99].

inputs writes one input set per prompt, from its first episode, halfway through
the frames that leave 40 ahead; ref.f32 comes from ./vla-oracle (REGEN=1
tests/run_gate_gr00t_sonic.sh). openloop predicts --per-episode frames of every
episode that leave a full 40-frame horizon and compares the motion tokens with
the recorded ones: MSE before snapping, and the share of the 40 x 64 values that
equal the recorded value once snapped to the 1/16 grid. timing runs one
observation to its unnormalised chunk (preprocessing, noise, vla_hip_predict,
unnormalising) back to back (--hz 0) and at fixed rates, next to the engine's
own time for the call. --phase makes the calls eager with events at the phase
boundaries and adds the engine's vision, prefix and denoise times and the rest
of the call. Side loads for paced calls: --keepalive US runs bench/gpu_keepalive
(make HIP_ARCH=gfx1151 bench/gpu_keepalive), a one-wave kernel every US
microseconds, so the GPU does not idle between calls; --busy-cores spins a
process on each of those cores, the PyTorch ROCm baseline's way to keep the CPU
package awake without root, and moves this process off them.
"""

import argparse
import functools
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

CKPT = Path(os.environ.get("SONIC_CKPT", "/home/amd/HF-MODELS/gr00t-sonic"))
DS = Path(os.environ.get("SONIC_DS", "/home/amd/HF-MODELS/sonic-vla-ds"))
STATS = CKPT / "experiment_cfg/dataset_statistics.json"
GGUF = Path(os.environ.get("GR00T_SONIC_GGUF", CKPT / "gr00t-sonic.gguf"))
EMB = "unitree_g1_sonic"
EDGE, CROP = 256, 0.95
CHUNK, MAX_DIM, ACT = 40, 132, 78
STATE_KEYS = ("left_leg", "right_leg", "waist", "left_arm", "right_arm",
              "left_hand", "right_hand", "projected_gravity")
ACTION_KEYS = ("motion_token", "left_hand_joints", "right_hand_joints")
HEAD, TAIL = [151644, 872, 198], [151645, 198]  # <|im_start|>user\n, <|im_end|>\n
VIEW = [151652] + [151655] * 64 + [151653]
TEXT = {  # Qwen3-VL ids of the prompts, checked against apply_chat_template
    "dance": [98875],
    "do a forward lunge": [2982, 264, 4637, 326, 13884],
    "dance the macarena": [98875, 279, 8978, 30527],
    "kick": [55793],
    "squat": [82, 72983],
    "stand": [2685],
    "jump on one leg": [43296, 389, 825, 2472],
    "walk and turn around": [19059, 323, 2484, 2163],
}


def tokens(task):
    return np.asarray(HEAD + VIEW + TEXT[re.sub(r"[^\w\s]", "", task.lower())] + TAIL, np.int32)


def _smallest_edge(img, edge):
    import cv2
    h, w = img.shape[:2]
    s = edge / min(h, w)
    if s == 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def image(rgb):
    """[H, W, 3] uint8 -> [256, 256, 3] uint8, Isaac-GR00T's eval transform."""
    import cv2
    h, w = rgb.shape[:2]
    if h != w:
        s = max(h, w)
        top, left = (s - h) // 2, (s - w) // 2
        rgb = cv2.copyMakeBorder(rgb, top, s - h - top, left, s - w - left,
                                 cv2.BORDER_CONSTANT, value=0)
    rgb = _smallest_edge(rgb, EDGE)
    h, w = rgb.shape[:2]
    ch, cw = int(h * CROP), int(w * CROP)
    y, x = (h - ch) // 2, (w - cw) // 2
    return np.ascontiguousarray(_smallest_edge(rgb[y:y + ch, x:x + cw], EDGE))


class Norm:
    def __init__(self, path):
        s = json.load(open(path))[EMB]

        def cat(group, keys, f):
            return np.concatenate([np.asarray(s[group][k][f], np.float64).ravel() for k in keys])

        self.s_lo, self.s_hi = cat("state", STATE_KEYS, "q01"), cat("state", STATE_KEYS, "q99")
        self.a_lo, self.a_hi = cat("action", ACTION_KEYS, "q01"), cat("action", ACTION_KEYS, "q99")
        self.mask = ~np.isclose(self.s_hi, self.s_lo)

    def state(self, raw):
        out = np.zeros(MAX_DIM, np.float64)
        m, lo, hi = self.mask, self.s_lo, self.s_hi
        out[:raw.size][m] = 2 * (raw[m] - lo[m]) / (hi[m] - lo[m]) - 1
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def action(self, chunk):
        a = np.clip(chunk[:, :ACT].astype(np.float64), -1.0, 1.0)
        return ((a + 1) / 2 * (self.a_hi - self.a_lo) + self.a_lo).astype(np.float32)


def episodes(ds):
    """(episode, task, columns, video path) of every episode, in order."""
    import pyarrow.parquet as pq
    tasks = {}
    for line in open(ds / "meta/tasks.jsonl"):
        t = json.loads(line)
        tasks[t["task_index"]] = t["task"]
    for f in sorted((ds / "data").glob("chunk-*/episode_*.parquet")):
        cols = pq.read_table(f).to_pydict()
        video = ds / "videos" / f.parent.name / "observation.images.ego_view" / (f.stem + ".mp4")
        yield int(cols["episode_index"][0]), tasks[cols["task_index"][0]], cols, video


def frames(video, want):
    import av
    want, out = set(want), {}
    with av.open(str(video)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = fr.to_ndarray(format="rgb24")
            if len(out) == len(want):
                break
    return out


@functools.lru_cache(maxsize=None)
def _state_layout(ds):
    return json.load(open(ds / "meta/modality.json"))["state"]


def raw_state(ds, cols, i):
    mod = _state_layout(ds)
    parts = []
    for k in STATE_KEYS:
        m = mod[k]
        v = np.asarray(cols[m.get("original_key", "observation.state")][i], np.float64)
        parts.append(v[m["start"]:m["end"]])
    return np.concatenate(parts)


def samples(ds, per_episode):
    """(episode, frame, task, rgb, raw state, recorded tokens [40, 64]) per sample."""
    for ep, task, cols, video in episodes(ds):
        n = len(cols["frame_index"])
        idx = np.unique(np.linspace(0, n - CHUNK, per_episode).round().astype(int))
        img = frames(video, idx)
        tok = np.asarray(cols["action.motion_token"], np.float64)
        for i in idx:
            yield ep, int(i), task, img[i], raw_state(ds, cols, i), tok[i:i + CHUNK]


def load_model(gguf, phase=False):
    os.environ.setdefault("VLA_GR00T_EMBODIMENT", EMB)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    import vla_hip
    return vla_hip.Model(gguf, max_views=1, use_graph=not phase, phase_timing=phase)


def observe(m, norm, task, rgb, raw, rng):
    """One observation to its unnormalised [40, 78] chunk."""
    noise = rng.standard_normal((CHUNK, MAX_DIM)).astype(np.float32)
    return norm.action(m.predict([image(rgb)], tokens(task), noise, norm.state(raw)))


def cmd_inputs(a):
    norm = Norm(a.stats)
    seen = set()
    for k, (ep, task, cols, video) in enumerate(episodes(a.ds)):
        if task in seen:
            continue
        seen.add(task)
        i = (len(cols["frame_index"]) - CHUNK) // 2
        d = a.out / re.sub(r"\W+", "_", task)
        d.mkdir(parents=True, exist_ok=True)
        image(frames(video, [i])[i]).tofile(d / "image0.rgb")
        tokens(task).tofile(d / "tokens.i32")
        norm.state(raw_state(a.ds, cols, i))[:len(norm.s_lo)].tofile(d / "state.f32")
        rng = np.random.default_rng(1000 + k)
        rng.standard_normal((CHUNK, MAX_DIM)).astype(np.float32).tofile(d / "noise.f32")
        print(f"{d}: episode {ep} frame {i}, {tokens(task).size} tokens")


def cmd_openloop(a):
    m, norm = load_model(a.gguf), Norm(a.stats)
    data = list(samples(a.ds, a.per_episode))
    print(f"{len(data)} samples from {len({s[0] for s in data})} episodes")
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        mse, hit = [], []
        for ep, i, task, rgb, raw, rec in data:
            tok = observe(m, norm, task, rgb, raw, rng)[:, :64].astype(np.float64)
            mse.append(((tok - rec) ** 2).mean())
            hit.append((np.round(tok * 16) == np.round(rec * 16)).mean())
        print(f"seed {seed}: token MSE {np.mean(mse):.5f}, FSQ match {100 * np.mean(hit):.1f}%")


SPIN = """import os
os.sched_setaffinity(0, {{{core}}})
parent = os.getppid()
while os.getppid() == parent:
    for _ in range(1 << 20):
        pass
"""


def side_loads(a):
    """The --keepalive and --busy-cores processes; each ends when this one does."""
    procs = []
    if a.keepalive:
        exe = Path(__file__).with_name("gpu_keepalive")
        if not exe.exists():
            sys.exit(f"{exe} is missing: make HIP_ARCH=gfx1151 bench/gpu_keepalive")
        procs.append(subprocess.Popen([str(exe), str(a.keepalive)]))
    for c in a.busy_cores:
        procs.append(subprocess.Popen([sys.executable, "-c", SPIN.format(core=c)]))
    if a.busy_cores:
        keep = os.sched_getaffinity(0) - set(a.busy_cores)
        for t in os.listdir("/proc/self/task"):
            os.sched_setaffinity(int(t), keep)
    return procs


def cmd_timing(a):
    procs = side_loads(a)
    try:
        timing(a)
    finally:
        for p in procs:
            p.terminate()
            p.wait()


def timing(a):
    m, norm = load_model(a.gguf, a.phase), Norm(a.stats)
    ep, i, task, rgb, raw, _ = next(s for s in samples(a.ds, 3) if s[2] == a.task)
    rng = np.random.default_rng(0)
    for _ in range(10):
        observe(m, norm, task, rgb, raw, rng)
    side = ["eager with phase events" if a.phase else "HIP graph"]
    if a.keepalive:
        side.append(f"keepalive kernel every {a.keepalive} us")
    if a.busy_cores:
        side.append(f"busy cores {','.join(map(str, a.busy_cores))}")
    print(f"{task!r}: episode {ep} frame {i}, {rgb.shape[1]}x{rgb.shape[0]} view, "
          f"{tokens(task).size} tokens, {m.num_steps} steps, {', '.join(side)}")
    for hz in a.hz:
        n = int(a.seconds * hz) if hz else a.calls
        period, nxt = (1.0 / hz if hz else 0.0), time.perf_counter()
        obs, eng, ph = [], [], []
        for _ in range(n):
            if period:
                nxt += period
                time.sleep(max(0.0, nxt - time.perf_counter()))
            t0 = time.perf_counter()
            observe(m, norm, task, rgb, raw, rng)
            obs.append(1e3 * (time.perf_counter() - t0))
            s = m.last_stats
            eng.append(s.ms_total)
            ph.append((s.ms_vision, s.ms_prefix, s.ms_denoise))
        p = lambda x, q: float(np.percentile(x, q))
        rate = f"{hz:g} Hz" if hz else "back to back"
        line = (f"{rate:>12}: {n} calls, observation to action p50 {p(obs, 50):.1f} p99 {p(obs, 99):.1f} "
                f"max {max(obs):.1f} ms; engine p50 {p(eng, 50):.1f} p99 {p(eng, 99):.1f} ms")
        if a.phase:
            ph = np.asarray(ph)
            rest = np.asarray(eng) - ph.sum(1)
            line += (f"; vision {p(ph[:, 0], 50):.2f} prefix {p(ph[:, 1], 50):.2f} "
                     f"denoise {p(ph[:, 2], 50):.2f} rest {p(rest, 50):.2f} ms")
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("inputs", "openloop", "timing"))
    ap.add_argument("--ds", type=Path, default=DS)
    ap.add_argument("--stats", type=Path, default=STATS)
    ap.add_argument("--gguf", type=Path, default=GGUF)
    ap.add_argument("--out", type=Path, default=Path("tests/data/gr00t_sonic"))
    ap.add_argument("--per-episode", type=int, default=5)
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")], default=[0, 1])
    ap.add_argument("--hz", type=lambda s: [float(x) for x in s.split(",")], default=[0.0, 2.5, 5.0])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--calls", type=int, default=100)
    ap.add_argument("--task", default="squat")
    ap.add_argument("--phase", action="store_true")
    ap.add_argument("--keepalive", type=int, default=0, metavar="US")
    ap.add_argument("--busy-cores", type=lambda s: [int(x) for x in s.split(",")], default=[])
    a = ap.parse_args()
    {"inputs": cmd_inputs, "openloop": cmd_openloop, "timing": cmd_timing}[a.cmd](a)


if __name__ == "__main__":
    main()
