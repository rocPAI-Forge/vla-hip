#!/usr/bin/env python3
"""Side-by-side LIBERO episodes on a wall-clock timeline: one row per model, one
column per engine (vla.cpp CPU / vla-hip BF16 / vla-hip INT8), all on one scene.

    grid.py --task 3 --episode 12 --seeds pi05=3,smolvla=0,gr00t_n1_7=0 --out grid.mp4
    grid.py --task 5 --episode 0 --models pi05 --seeds pi05=1 --out pi05_t5.mp4

Each panel reads RUNS/<model>_t<task>_e<episode>_s<seed>_<engine>/ from
bench/libero_video/run_scene.sh: the episode video, the server's timing.jsonl and
episode.json. The frame holds for each request's measured time (ms_total), then the
chunk's actions play at LIBERO's 20 Hz control rate, as with vla.cpp's synchronous
client where the robot waits for the policy. The clock stops at LIBERO's success
check (the object's position inside the goal region) and the panel plays the
recorded steps past it; the last line says whether the check still held then.
Needs numpy, Pillow and imageio with ffmpeg (LIBERO's python has them).
"""
import argparse
import json
import math
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path(__file__).resolve().parents[2]
STEP_S, FPS, HOLD_S = 1 / 20, 30, 2.5
MODELS = {"pi05": "pi0.5", "smolvla": "SmolVLA", "gr00t_n1_7": "GR00T N1.7"}
ENGINES = {"cpu": ("vla.cpp CPU", "16 CPU threads", (230, 145, 56)),
           "bf16": ("vla-hip.c BF16", "Radeon 8060S", (237, 28, 36)),
           "int8": ("vla-hip.c INT8", "Radeon 8060S", (170, 90, 220))}
SUITE = {"libero_10": "LIBERO-10", "libero_spatial": "LIBERO-Spatial", "libero_goal": "LIBERO-Goal",
         "libero_object": "LIBERO-Object"}
W, HEAD, COLH, LEFT = 1920, 58, 30, 72
CORES = 16  # the CPU bar's full scale: the Ryzen AI Max+ 395's 16 cores (vla.cpp's CPU engine runs 16 threads)
PH, LBL, IMG_W, IMG_H = 330, 20, 512, 256  # panel height, label line, the 512x256 views
FONTS = {"Bold": "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
         "Regular": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
         "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"}
BADGE = {"infer": ((250, 190, 40), "INFERENCE"), "exec": ((60, 200, 110), "EXECUTING"),
         "success": ((80, 160, 255), "SUCCESS"), "fail": ((210, 70, 70), "NOT DONE")}


def font(size, kind="Bold"):
    try:
        return ImageFont.truetype(FONTS[kind], size)
    except OSError:
        return ImageFont.load_default(size)


class Panel:
    def __init__(self, d):
        self.ep = ep = json.loads((d / "episode.json").read_text())
        n = ep["replay"]
        self.frames = imageio.mimread(d / "episode_000000.mp4", memtest=False)
        self.steps = len(self.frames) - 1
        ms = [json.loads(line)["ms_total"] / 1e3 for line in open(d / "timing.jsonl")]
        self.nreq = math.ceil(self.steps / n)
        assert len(ms) >= self.nreq, f"{d}: {len(ms)} requests for {self.steps} steps"
        self.lat = ms[:self.nreq]
        self.median = float(np.median(self.lat))
        self.S = ep["success_step"]
        self.segs, t, self.t_success = [], 0.0, None
        for k, L in enumerate(self.lat):
            self.segs.append((t, t + L, "infer", k, k * n, k * n))
            t += L
            m = min(n, self.steps - k * n)
            if self.S is not None and k * n < self.S <= k * n + m:
                self.t_success = t + (self.S - k * n) * STEP_S
            self.segs.append((t, t + m * STEP_S, "exec", k, k * n + 1, k * n + m))
            t += m * STEP_S
        self.end = t
        self.wait = sum(L for k, L in enumerate(self.lat) if self.S is None or k * n < self.S)
        # with a real-time recording (record_episode.py --realtime): each segment's wall-clock window,
        # from the steps' monotonic times, and the CPU / GPU samples of sample_usage.py
        self.real, self.use = None, None
        if (d / "clock.json").exists() and (d / "usage.jsonl").exists():
            clk = json.loads((d / "clock.json").read_text())["steps"]
            u = [json.loads(line) for line in open(d / "usage.jsonl")]
            self.use = (np.array([x["t"] for x in u]), np.array([x["gpu"] or 0.0 for x in u]),
                        np.array([x["cores"]["server"] for x in u]))
            self.real = []
            for k in range(self.nreq):
                i = k * n
                t0, t1 = clk[min(i, len(clk) - 1)]
                nxt = clk[(k + 1) * n][0] if (k + 1) * n < len(clk) else clk[-1][1] + STEP_S
                self.real += [(t0, t1), (t1, nxt)]

    def usage(self, tau, window=0.5):
        """GPU busy % and the engine's CPU cores, averaged over the last WINDOW s of wall time at tau."""
        if self.real is None:
            return None
        rt = self.real[-1][1]
        for (s, e, *_), (r0, r1) in zip(self.segs, self.real):
            if tau < e:
                rt = r0 + (r1 - r0) * max(0.0, tau - s) / max(e - s, 1e-9)
                break
        t, gpu, cores = self.use
        m = (t > rt - window) & (t <= rt)
        if not m.any():
            m = np.abs(t - rt) == np.abs(t - rt).min()
        return float(gpu[m].mean()), float(cores[m].mean())

    def done_by(self, tau):
        """Requests answered by time tau, and the policy rate 1 / median latency over them."""
        n = sum(1 for s, e, kind, *_ in self.segs if kind == "infer" and e <= tau)
        return n, (1.0 / float(np.median(self.lat[:n])) if n else None)

    def at(self, tau):
        """frame index, phase, (chunk, elapsed, length) of the current request."""
        for s, e, kind, k, f0, f1 in self.segs:
            if tau < e:
                if kind == "infer":
                    return f0, "infer", (k, tau - s, e - s)
                return min(f1, f0 + int((tau - s) / STEP_S)), "exec", (k, 0, 0)
        return self.steps, "end", None


def mmss(t):
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def rotated(text, fnt, fill, bg):
    box = fnt.getbbox(text)
    im = Image.new("RGB", (box[2] + 8, box[3] + 8), bg)
    ImageDraw.Draw(im).text((4, 2), text, font=fnt, fill=fill)
    return im.rotate(90, expand=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", type=int, required=True)
    ap.add_argument("--episode", type=int, required=True, help="initial state")
    ap.add_argument("--seeds", required=True, help="noise seed per model, e.g. pi05=1,smolvla=0")
    ap.add_argument("--models", default="pi05,smolvla,gr00t_n1_7")
    ap.add_argument("--engines", default="cpu,bf16,int8")
    ap.add_argument("--runs", default=str(R / "outputs/libero_video/runs"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = dict(kv.split("=") for kv in a.seeds.split(","))
    models, engines = a.models.split(","), a.engines.split(",")
    P = {(m, e): Panel(Path(a.runs) / f"{m}_t{a.task}_e{a.episode}_s{seeds[m]}_{e}")
         for m in models for e in engines}
    first = P[(models[0], engines[0])].ep
    PW = (W - LEFT) // len(engines)
    H = -(-(HEAD + COLH + len(models) * PH) // 8) * 8
    extra_s = first["extra_steps"] * STEP_S

    bg, panel_bg = (16, 16, 20), (26, 26, 32)
    base = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(base)
    mm = re.match(r"[A-Z_]*SCENE\d+", first["scene"])
    suite = first.get("suite", "libero_10")
    d.text((14, 4), f"{SUITE.get(suite, suite)} · task {a.task} "
           f"({mm.group(0) if mm else first['scene']}): {first['task']} · initial state {a.episode}",
           font=font(23), fill=(240, 240, 240))
    d.text((14, 34), "Rows share the scene and noise seed. The robot waits for each inference (timed per "
           "request) and acts at 20 Hz. Hz = policy rate, 1 / median inference time so far; GPU busy and "
           f"the engine's CPU over the last 0.5 s. The clock stops at LIBERO's success check, then runs "
           f"{extra_s:.1f} s on.",
           font=font(13, "Regular"), fill=(165, 165, 175))
    for j, e in enumerate(engines):
        name, hw, col = ENGINES[e]
        txt = f"{name}  ({hw})"
        d.text((LEFT + j * PW + (PW - d.textlength(txt, font=font(19))) / 2, HEAD + 3), txt,
               font=font(19), fill=col)
    for i, m in enumerate(models):
        y = HEAD + COLH + i * PH
        lab = rotated(f"{MODELS[m]}  ·  seed {seeds[m]}", font(19), (235, 235, 240), (34, 34, 42))
        base.paste(lab, (LEFT // 2 - lab.width // 2, y + PH // 2 - lab.height // 2))
        for j, e in enumerate(engines):
            x, p, (name, _, col) = LEFT + j * PW, P[(m, e)], ENGINES[e]
            d.rectangle([x + 4, y + 2, x + PW - 4, y + PH - 4], fill=panel_bg)
            d.rectangle([x + 4, y + 2, x + 9, y + PH - 4], fill=col)
            d.text((x + 52, y + 3), f"{MODELS[m]} · {name} · median {p.median * 1e3:.0f} ms per "
                   f"{p.ep['replay']}-action chunk", font=font(13, "Regular"), fill=(200, 200, 210))

    f_timer, f_badge, f_info = font(28, "mono"), font(15), font(13, "Regular")
    f_hz, f_hzu, f_hzs = font(30), font(15), font(11, "Regular")
    total = max(p.end for p in P.values()) + HOLD_S
    w = imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p",
                           macro_block_size=8)
    for fno in range(int(total * FPS) + 1):
        tau = fno / FPS
        im = base.copy()
        d = ImageDraw.Draw(im)
        for i, m in enumerate(models):
            y = HEAD + COLH + i * PH
            for j, e in enumerate(engines):
                x, p = LEFT + j * PW, P[(m, e)]
                fi, phase, info = p.at(tau)
                im.paste(Image.fromarray(p.frames[fi]), (x + (PW - IMG_W) // 2, y + LBL + 2))
                fy, ix = y + LBL + 2 + IMG_H, x + (PW - IMG_W) // 2
                # the policy rate so far, in the image's bottom right corner (as FlashRT's demos show it)
                nd, hz = p.done_by(tau)
                bx0, by0, bx1, by1 = ix + IMG_W - 150, fy - 56, ix + IMG_W - 6, fy - 6
                im.paste(Image.eval(im.crop((bx0, by0, bx1, by1)), lambda v: v * 35 // 100), (bx0, by0))
                val = f"{hz:.1f}" if hz else "--"
                d.text((bx0 + 8, by0 + 2), val, font=f_hz, fill=ENGINES[e][2])
                d.text((bx0 + 14 + d.textlength(val, font=f_hz), by0 + 16), "Hz", font=f_hzu, fill=(235, 235, 240))
                d.text((bx0 + 8, by0 + 36), f"{1e3 / hz:.0f} ms median · {nd} decisions" if hz
                       else "first inference", font=f_hzs, fill=(200, 200, 210))
                use = p.usage(tau)
                if use:  # the GPU and the engine's CPU, bottom left
                    gpu, cores = use
                    ux0, uy0, ux1, uy1 = ix + 6, fy - 56, ix + 196, fy - 6
                    im.paste(Image.eval(im.crop((ux0, uy0, ux1, uy1)), lambda v: v * 35 // 100), (ux0, uy0))
                    for row, (lab, frac, txt, colb) in enumerate((
                            ("GPU", gpu / 100, f"{gpu:.0f}%", (90, 170, 255)),
                            ("CPU", cores / CORES, f"{cores:.1f} cores", (255, 170, 80)))):
                        yy = uy0 + 7 + row * 22
                        d.text((ux0 + 7, yy - 2), lab, font=f_hzu, fill=(235, 235, 240))
                        d.rectangle([ux0 + 44, yy + 3, ux0 + 114, yy + 13], fill=(70, 70, 80))
                        d.rectangle([ux0 + 44, yy + 3, ux0 + 44 + int(70 * min(1.0, frac)), yy + 13], fill=colb)
                        d.text((ux0 + 120, yy), txt, font=f_hzs, fill=(235, 235, 240))
                done = p.t_success is not None and tau >= p.t_success
                shown = p.t_success if done else min(tau, p.end)
                colr, word = BADGE["success" if done else ("fail" if phase == "end" else phase)]
                d.text((ix, fy + 4), mmss(shown), font=f_timer, fill=(245, 245, 245))
                d.rounded_rectangle([ix + 148, fy + 9, ix + 258, fy + 33], 5, fill=colr)
                d.text((ix + 157, fy + 11), word, font=f_badge, fill=(15, 15, 15))
                tcol = (200, 200, 210)
                if done:
                    txt = (f"LIBERO check passed at step {p.S} · waited {p.wait:.1f} s for the policy · "
                           f"now +{min(tau, p.end) - p.t_success:.1f} s")
                    if phase == "end":
                        kept = p.ep["success_at_end"]
                        txt = (f"passed at step {p.S} · waited {p.wait:.1f} s · {extra_s:.1f} s later "
                               + ("still in the goal region" if kept else "OUT of the goal region"))
                        tcol = tcol if kept else (255, 110, 110)
                elif phase == "infer":
                    k, el, dur = info
                    txt = f"inference {k + 1}/{p.nreq}: {el:.2f} / {dur:.2f} s"
                    d.rectangle([ix + 268, fy + 18, ix + 268 + int(240 * el / dur), fy + 24], fill=colr)
                elif phase == "end":
                    txt = f"no success in {p.steps} steps"
                else:
                    txt = f"chunk {info[0] + 1}/{p.nreq} · step {fi}"
                d.text((ix, fy + 36), txt, font=f_info, fill=tcol)
        w.append_data(np.asarray(im))
    w.close()
    for (m, e), p in P.items():
        when = f"success at {p.t_success:6.1f} s (step {p.S})" if p.S else "no success"
        print(f"{m:11s} {e:5s} {when}, waited {p.wait:5.1f} s, median {p.median * 1e3:6.0f} ms "
              f"({1 / p.median:4.1f} Hz), still in after: {p.ep['success_at_end']}")


if __name__ == "__main__":
    main()
