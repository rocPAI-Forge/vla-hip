#!/usr/bin/env python3
"""Record a synchronous and an asynchronous control loop and draw both timelines.

    PYTHONPATH=python ~/Repo/FlashRT/.venv-xr1-runtime/bin/python \\
        python/examples/async_timeline.py --gguf /home/amd/HF-MODELS/pi05/pi05-libero.gguf \\
        --svg docs/img/pi05_async_timeline.svg --png docs/img/pi05_async_timeline.png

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


W, H = 960, 410
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans"


def draw(sync, asyn, hz, start_next_at, t_max=2.0):
    """The figure as primitives: ("rect", x, y, w, h, fill, opacity, stroke),
    ("line", x1, y1, x2, y2, color), ("text", x, y, string, size, anchor, bold, color)."""
    L, R = 150, 915
    x = lambda t: L + (R - L) * min(t, t_max) / t_max  # noqa: E731
    out = [("text", L, 24, f"pi0.5 on gfx1151, 10-action chunks at {hz:g} Hz (measured)",
            14, "start", True, "#000")]

    def text(px, py, string, size=12, anchor="start", bold=False, color="#000"):
        out.append(("text", px, py, string, size, anchor, bold, color))

    def lane(y, label):
        text(L - 10, y + 15, label, anchor="end")
        out.append(("line", L, y + 22, R, y + 22, "#ccc"))

    def panel(y, title, infer, ticks, holds):
        text(L, y, title, bold=True)
        lane(y + 10, "model (GPU)")
        lane(y + 48, "robot actions")
        for s, e, k in infer:
            if e <= t_max:
                c = COLORS[k % len(COLORS)]
                out.append(("rect", x(s), y + 12, x(e) - x(s), 18, c, 0.35, c))
                text((x(s) + x(e)) / 2, y + 25, f"#{k + 1} {1e3 * (e - s):.0f} ms", 10, "middle")
        if holds:
            for s, e, _ in infer[1:]:
                if e <= t_max:
                    out.append(("rect", x(s), y + 50, x(e) - x(s), 18, "#E45756", 0.15, None))
                    text((x(s) + x(e)) / 2, y + 63, "arm holds", 10, "middle", color="#B22222")
        for t, k in ticks:
            if t + 0.01 < t_max:
                out.append(("rect", x(t), y + 50, 10, 18, COLORS[k % len(COLORS)], 1.0, None))

    s_inf, s_ticks, _ = sync
    a_inf, a_ticks, a_sw, _ = asyn
    panel(56, "Synchronous: run inference, then send its 10 actions", s_inf, s_ticks, True)
    panel(176, f"Asynchronous (FlashRT temporal fusion): next inference when the active chunk "
               f"reaches action {start_next_at}", a_inf, a_ticks, False)
    if len(a_sw) > 1:
        t, k, idx = a_sw[1]
        out.append(("line", x(t) + 5, 246, x(t) + 5, 262, "#333"))
        text(x(t) + 9, 274, f"chunk #{k + 1} takes over at its action {idx}:")
        text(x(t) + 9, 290, f"actions 0-{idx - 1} were for steps that passed while it was computed")
    y = 315
    out.append(("line", L, y, R, y, "#333"))
    last = int(t_max * 1000)
    for ms in range(0, last + 1, 250):
        out.append(("line", x(ms / 1e3), y, x(ms / 1e3), y + 5, "#333"))
        text(x(ms / 1e3), y + 18, f"{ms} ms", anchor="end" if ms == last else "middle")
    text(L, y + 44, f"Each small block is one action sent to the arm, one every {1e3 / hz:.0f} ms.")
    text(L, y + 62, "Same color: one inference and the actions taken from its chunk.")
    text(L, y + 80, "Asynchronous: the color is the newest chunk; where chunks overlap, its actions "
                    "are blended with older ones.")
    return out


def write_svg(prims, path):
    anchor = {"start": "start", "middle": "middle", "end": "end"}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Verdana, sans-serif" font-size="12" '
           f'role="img" aria-label="Measured control-loop timelines, synchronous vs asynchronous">',
           f'<rect width="{W}" height="{H}" fill="white"/>']
    for p in prims:
        if p[0] == "rect":
            _, px, py, w, h, fill, op, stroke = p
            extra = f' stroke="{stroke}"' if stroke else ""
            out.append(f'<rect x="{px:.1f}" y="{py}" width="{w:.1f}" height="{h}" fill="{fill}" '
                       f'fill-opacity="{op:g}"{extra}/>')
        elif p[0] == "line":
            _, x1, y1, x2, y2, c = p
            out.append(f'<line x1="{x1:.1f}" y1="{y1}" x2="{x2:.1f}" y2="{y2}" stroke="{c}"/>')
        else:
            _, px, py, string, size, anc, bold, c = p
            weight = ' font-weight="bold"' if bold else ""
            out.append(f'<text x="{px:.1f}" y="{py}" font-size="{size}" text-anchor="{anchor[anc]}" '
                       f'fill="{c}"{weight}>{string}</text>')
    out.append("</svg>")
    Path(path).write_text("\n".join(out) + "\n")


def write_png(prims, path, scale=2):
    from PIL import Image, ImageDraw, ImageFont

    def rgb(c):
        if len(c) == 4:  # #rgb
            c = "#" + "".join(ch * 2 for ch in c[1:])
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))

    def over_white(c, a):
        return tuple(round(255 * (1 - a) + v * a) for v in rgb(c))

    fonts = {}

    def font(size, bold):
        key = (size, bold)
        if key not in fonts:
            fonts[key] = ImageFont.truetype(FONTS + ("-Bold" if bold else "") + ".ttf", size * scale)
        return fonts[key]

    im = Image.new("RGB", (W * scale, H * scale), "white")
    d = ImageDraw.Draw(im)
    for p in prims:
        if p[0] == "rect":
            _, px, py, w, h, fill, op, stroke = p
            box = [px * scale, py * scale, (px + w) * scale, (py + h) * scale]
            d.rectangle(box, fill=over_white(fill, op),
                        outline=rgb(stroke) if stroke else None, width=scale if stroke else 0)
        elif p[0] == "line":
            _, x1, y1, x2, y2, c = p
            d.line([x1 * scale, y1 * scale, x2 * scale, y2 * scale], fill=rgb(c), width=scale)
        else:
            _, px, py, string, size, anc, bold, c = p
            d.text((px * scale, py * scale), string, font=font(size, bold), fill=rgb(c),
                   anchor={"start": "ls", "middle": "ms", "end": "rs"}[anc])
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--svg", required=True)
    ap.add_argument("--png", help="also write a 2x PNG (needs Pillow and DejaVu Sans)")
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
    prims = draw(sync, asyn, args.hz, args.start_next_at)
    write_svg(prims, args.svg)
    if args.png:
        write_png(prims, args.png)

    s_inf, s_ticks, _ = sync
    a_inf, a_ticks, a_sw, a_wait = asyn
    lat = lambda inf: np.median([1e3 * (e - s) for s, e, _ in inf])  # noqa: E731
    print(f"synchronous: {len(s_inf)} inferences (p50 {lat(s_inf):.0f} ms), {len(s_ticks)} actions; "
          f"the arm holds during every inference after the first")
    print(f"asynchronous: {len(a_inf)} inferences (p50 {lat(a_inf):.0f} ms), {len(a_ticks)} actions; "
          f"longest next_action wait after the first chunk {1e3 * max(a_wait[1:]):.2f} ms; "
          f"switch indices {[i for _, _, i in a_sw[1:]]}")
    print(f"wrote {args.svg}" + (f" and {args.png}" if args.png else ""))


if __name__ == "__main__":
    main()
