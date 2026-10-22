#!/usr/bin/env python3
"""Record a synchronous and an asynchronous control loop and draw both timelines.

    PYTHONPATH=python ~/Repo/FlashRT/.venv-xr1-runtime/bin/python \\
        python/examples/async_timeline.py --gguf /home/amd/HF-MODELS/pi05/pi05-libero.gguf \\
        --svg docs/img/pi05_async_timeline.svg

Both loops run pi0.5 with 10-action chunks at --hz on the tests/data/pi05_2v
views and record when each inference ran and when each action was sent.
Synchronous: infer, send the 10 actions, repeat. Asynchronous: FlashRT's
temporal-fusion runner starts the next inference after --start-next-at actions
of the active chunk.
"""

import argparse
import os
import time
from pathlib import Path

os.environ["VLA_HIP_CHUNK"] = "10"  # read when the model loads

import numpy as np  # noqa: E402
from flash_rt.runtime import AsyncTemporalFusionRunner, TemporalFusionConfig  # noqa: E402

import vla_hip  # noqa: E402

COLORS = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756", "#72B7B2"]


class Timed:
    def __init__(self, policy):
        self.policy, self.events = policy, []

    def infer_actions(self, observation):
        s = time.perf_counter()
        actions = self.policy.infer_actions(observation)
        self.events.append((s, time.perf_counter()))
        return actions


def run_sync(policy, obs, hz, seconds):
    period, t0 = 1.0 / hz, time.perf_counter()
    infer, ticks, k = [], [], 0
    while time.perf_counter() - t0 < seconds:
        s = time.perf_counter()
        actions = policy.infer_actions(obs)
        e = time.perf_counter()
        infer.append((s - t0, e - t0, k))
        t_next = e
        for _ in range(len(actions)):
            ticks.append((time.perf_counter() - t0, k))
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
        k += 1
    return infer, ticks, []


def run_async(policy, obs, hz, seconds, start_next_at):
    timed = Timed(policy)
    runner = AsyncTemporalFusionRunner(
        timed, TemporalFusionConfig(action_hz=hz, start_next_at=start_next_at))
    period, ticks, switches, waits = 1.0 / hz, [], [], []
    t0 = time.perf_counter()
    t_next, last = None, None
    try:
        while time.perf_counter() - t0 < seconds:
            a = time.perf_counter()
            runner.next_action(obs)
            now = time.perf_counter()
            waits.append(now - a)
            if t_next is None:  # like the synchronous loop: the clock starts with the first action
                t_next = now
            chunk = runner.active_chunk
            if chunk.prediction_id != last:
                switches.append((now - t0, chunk.prediction_id, chunk.switch_index))
                last = chunk.prediction_id
            ticks.append((now - t0, chunk.prediction_id))
            t_next += period
            time.sleep(max(0.0, t_next - time.perf_counter()))
    finally:
        runner.close()
    infer = [(s - t0, e - t0, i) for i, (s, e) in enumerate(timed.events)]
    return infer, ticks, switches, waits


def svg(sync, asyn, hz, start_next_at, path, t_max=2.0):
    W, L, R = 960, 150, 940
    x = lambda t: L + (R - L) * min(t, t_max) / t_max  # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="390" '
           f'viewBox="0 0 {W} 390" font-family="sans-serif" font-size="12" role="img" '
           f'aria-label="Measured control-loop timelines, synchronous vs asynchronous">',
           f'<rect width="{W}" height="390" fill="white"/>',
           f'<text x="{L}" y="24" font-size="14" font-weight="bold">pi0.5 on gfx1151, '
           f'10-action chunks at {hz:g} Hz (measured)</text>']

    def lane(y, label):
        out.append(f'<text x="{L - 10}" y="{y + 15}" text-anchor="end">{label}</text>')
        out.append(f'<line x1="{L}" y1="{y + 22}" x2="{R}" y2="{y + 22}" stroke="#ccc"/>')

    def panel(y, title, infer, ticks, holds):
        out.append(f'<text x="{L}" y="{y}" font-weight="bold">{title}</text>')
        lane(y + 10, "model (GPU)")
        lane(y + 48, "robot actions")
        for s, e, k in infer:
            if e > t_max:
                continue
            c = COLORS[k % len(COLORS)]
            out.append(f'<rect x="{x(s):.1f}" y="{y + 12}" width="{x(e) - x(s):.1f}" height="18" '
                       f'fill="{c}" fill-opacity="0.35" stroke="{c}"/>')
            out.append(f'<text x="{(x(s) + x(e)) / 2:.1f}" y="{y + 25}" text-anchor="middle" '
                       f'font-size="10">#{k + 1} {1e3 * (e - s):.0f} ms</text>')
        if holds:
            for s, e, _ in infer[1:]:
                if e <= t_max:
                    out.append(f'<rect x="{x(s):.1f}" y="{y + 50}" width="{x(e) - x(s):.1f}" '
                               f'height="18" fill="#E45756" fill-opacity="0.15"/>')
                    out.append(f'<text x="{(x(s) + x(e)) / 2:.1f}" y="{y + 63}" '
                               f'text-anchor="middle" font-size="10" fill="#B22222">arm holds</text>')
        for t, k in ticks:
            if t + 0.01 < t_max:
                out.append(f'<rect x="{x(t):.1f}" y="{y + 50}" width="10" height="18" '
                           f'fill="{COLORS[k % len(COLORS)]}"/>')

    s_inf, s_ticks, _ = sync
    a_inf, a_ticks, a_sw, _ = asyn
    panel(56, "Synchronous: run inference, then send its 10 actions", s_inf, s_ticks, True)
    panel(176, f"Asynchronous (FlashRT temporal fusion): the next inference starts when the "
               f"active chunk reaches its action {start_next_at}", a_inf, a_ticks, False)
    if len(a_sw) > 1:
        t, k, idx = a_sw[1]
        out.append(f'<line x1="{x(t) + 5:.1f}" y1="{176 + 70}" x2="{x(t) + 5:.1f}" y2="{176 + 86}" '
                   f'stroke="#333"/>')
        out.append(f'<text x="{x(t) + 9:.1f}" y="{176 + 98}">chunk #{k + 1} takes over at its '
                   f'action {idx}: actions 0-{idx - 1} belonged to the steps that passed while it '
                   f'was computed</text>')
    y = 300
    out.append(f'<line x1="{L}" y1="{y}" x2="{R}" y2="{y}" stroke="#333"/>')
    for ms in range(0, int(t_max * 1000) + 1, 250):
        out.append(f'<line x1="{x(ms / 1e3):.1f}" y1="{y}" x2="{x(ms / 1e3):.1f}" y2="{y + 5}" '
                   f'stroke="#333"/>')
        out.append(f'<text x="{x(ms / 1e3):.1f}" y="{y + 18}" text-anchor="middle">{ms} ms</text>')
    out.append(f'<text x="{L}" y="{y + 44}">Same color: one inference and the actions taken '
               f'from its chunk (asynchronous: the newest chunk; overlapping steps are blended '
               f'with older chunks).</text>')
    out.append(f'<text x="{L}" y="{y + 62}">Each small block is one action sent to the arm, one '
               f'every {1e3 / hz:.0f} ms.</text>')
    out.append('</svg>')
    Path(path).write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--svg", required=True)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--start-next-at", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=2.5)
    ap.add_argument("--task", default="pick up the black bowl and place it on the plate")
    args = ap.parse_args()

    data = Path(__file__).resolve().parents[2] / "tests/data/pi05_2v"
    model = vla_hip.Model(args.gguf, max_views=2)
    side = model.image_side
    obs = {"images": [np.fromfile(data / f"image{v}.rgb", np.uint8).reshape(side, side, 3)
                      for v in range(2)],
           "state": np.fromfile(data / "state.f32", np.float32)}
    policy = vla_hip.Pi05Policy(model, vla_hip.Pi05Tokenizer.from_model(model), args.task, seed=0)
    policy.infer_actions(obs)  # warm up

    sync = run_sync(policy, obs, args.hz, args.seconds)
    asyn = run_async(policy, obs, args.hz, args.seconds, args.start_next_at)
    model.close()
    svg(sync, asyn, args.hz, args.start_next_at, args.svg)

    s_inf, s_ticks, _ = sync
    a_inf, a_ticks, a_sw, a_wait = asyn
    lat = lambda inf: np.median([1e3 * (e - s) for s, e, _ in inf])  # noqa: E731
    print(f"synchronous: {len(s_inf)} inferences (p50 {lat(s_inf):.0f} ms), {len(s_ticks)} actions; "
          f"the arm holds during every inference after the first")
    print(f"asynchronous: {len(a_inf)} inferences (p50 {lat(a_inf):.0f} ms), {len(a_ticks)} actions; "
          f"longest next_action wait after the first chunk {1e3 * max(a_wait[1:]):.2f} ms; "
          f"switch indices {[i for _, _, i in a_sw[1:]]}")
    print(f"wrote {args.svg}")


if __name__ == "__main__":
    main()
