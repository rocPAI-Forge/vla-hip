#!/usr/bin/env python3
"""The G1 demo's engines side by side on one clock: one column per run of bench/gr00t_sonic_demo.py
(the same script behind the same Isaac-GR00T server), each its clean video (render --clean) with
what the run logged at that moment drawn on it.

    gr00t_sonic_grid.py OUT.mp4 RUN [RUN ...]       RUN = path without extension: RUN.npz and RUN.mp4
    gr00t_sonic_grid.py outputs/sonic_demo/g1_grid.mp4 \
        outputs/sonic_demo/hip outputs/sonic_demo/vlacpp_rocm outputs/sonic_demo/vlacpp_cpu

Each panel: the instruction; the policy rate (answers in the last 2 s; the client asks at 5 Hz at
most) and the median round trip so far; the GPU's busy percent, the server's CPU cores and the
package power over the last 0.5 s (all from the run's 50 ms samples; each run had the machine to
itself); how old the controller's plan is (its token index x 20 ms, of the 800 ms a 40-token chunk
lasts), PLAN USED UP when it acts on the last token; FALLEN once the pelvis is below 0.30 m.
Needs numpy, Pillow and ffmpeg (no MuJoCo: the videos are rendered already).
bench/libero_video/preview.sh makes the docs' WebP of the result.
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS, PW, IH = 25, 640, 360
W, HEAD, COLH, FOOT = 1920, 58, 30, 64
H = -(-(HEAD + COLH + IH + FOOT) // 8) * 8
CORES, MAX_W, TOKENS, TOKEN_MS = 16, 100.0, 40, 20.0
FALLEN = 0.30  # as bench/gr00t_sonic_demo.py
COLORS = {"vla-hip": (237, 28, 36), "vla.cpp ROCm": (90, 170, 255), "vla.cpp CPU": (230, 145, 56)}
HW = {"vla-hip": "Radeon 8060S", "vla.cpp ROCm": "Radeon 8060S", "vla.cpp CPU": "8 CPU threads"}
FONTS = {"Bold": "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
         "Regular": "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
         "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"}
BADGE = {"held": ((150, 150, 160), "HELD"), "act": ((60, 200, 110), "ACTING"),
         "old": ((250, 190, 40), "PLAN USED UP"), "fall": ((210, 70, 70), "FALLEN")}


def font(size, kind="Bold"):
    try:
        return ImageFont.truetype(FONTS[kind], size)
    except OSError:
        return ImageFont.load_default(size)


def task_at(script, t):
    task = script[0][1]
    for t0, name in script:
        if t >= t0:
            task = name
    return task


class Run:
    def __init__(self, base):
        g = np.load(f"{base}.npz")
        self.label = str(g["label"])
        self.t, self.z, self.idx = g["t"], g["qpos"][:, 2], g["wbc_idx"]
        self.hold = float(g["hold"])
        self.script = sorted((float(a), b.strip()) for a, b in
                             (p.split(":", 1) for p in str(g["script"]).split(",")))
        self.done = g["call_t"] + g["call_rt"] / 1e3  # when each answer reached the client
        self.rt = g["call_rt"]
        self.u_t, self.gpu, self.watts = g["u_t"], g["u_gpu"], g["u_watts"]
        self.server = g["u_proc"][:, [str(r) for r in g["u_roles"]].index("server")] / 100
        fell = np.where((self.t >= self.hold) & (self.z < FALLEN))[0]
        self.fell_at = float(self.t[fell[0]]) if len(fell) else None
        self.video = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-i", f"{base}.mp4", "-vf", f"fps={FPS},scale={PW}:{IH}:flags=area",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.frame = None

    def next_frame(self):
        buf = self.video.stdout.read(PW * IH * 3)
        if len(buf) == PW * IH * 3:
            self.frame = Image.frombytes("RGB", (PW, IH), buf)
        return self.frame

    def at(self, t):
        i = min(int(np.searchsorted(self.t, t)), len(self.t) - 1)
        m = (self.u_t > t - 0.5) & (self.u_t <= t)
        if not m.any():
            m = np.abs(self.u_t - t) == np.abs(self.u_t - t).min()
        n = int(np.sum(self.done <= t))
        return {"i": i, "rate": np.sum((self.done > t - 2) & (self.done <= t)) / 2.0 if t >= 2 else None,
                "n": n, "rt50": float(np.median(self.rt[:n])) if n else None,
                "gpu": float(np.nanmean(self.gpu[m])), "cores": float(self.server[m].mean()),
                "watts": float(np.nanmean(self.watts[m])), "tok": int(self.idx[i])}


def shade(im, box):
    im.paste(Image.eval(im.crop(box), lambda v: v * 35 // 100), box[:2])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    R = [Run(b) for b in a.runs]
    assert len({str(r.script) for r in R}) == 1, "the runs must share the script"
    cw = W // len(R)
    bg, panel_bg, fg, dim = (16, 16, 20), (26, 26, 32), (235, 235, 240), (200, 200, 210)
    base = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(base)
    d.text((14, 4), "GR00T N1.7 (GEAR-SONIC) drives a simulated Unitree G1 in real time: three engines behind "
           "the same Isaac-GR00T policy server, same scripted instructions", font=font(23), fill=(240, 240, 240))
    d.text((14, 34), "VLA asked at 5 Hz at most, whole-body controller 50 Hz, robot 1 kHz (MuJoCo). Hz = answers "
           "in the last 2 s; GPU busy, the engine's CPU cores and package power over the last 0.5 s; plan age = "
           f"how far into its 800 ms chunk the controller is. Each run alone on the Ryzen AI Max+ 395.",
           font=font(13, "Regular"), fill=(165, 165, 175))
    for j, r in enumerate(R):
        x, col = j * cw, COLORS.get(r.label, fg)
        txt = f"{r.label}  ({HW.get(r.label, '')})"
        d.text((x + (cw - d.textlength(txt, font=font(19))) / 2, HEAD + 3), txt, font=font(19), fill=col)
        d.rectangle([x + 2, HEAD + COLH, x + cw - 2, H - 4], fill=panel_bg)
    f_task, f_timer, f_badge, f_info = font(20), font(28, "mono"), font(15), font(13, "Regular")
    f_hz, f_hzu, f_hzs = font(30), font(15), font(11, "Regular")
    w = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                          "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-preset", "slow",
                          "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(a.out)], stdin=subprocess.PIPE)
    total = max(r.t[-1] for r in R)
    for fno in range(int(total * FPS) + 1):
        t = fno / FPS
        im = base.copy()
        d = ImageDraw.Draw(im)
        for j, r in enumerate(R):
            x, y, col = j * cw + (cw - PW) // 2, HEAD + COLH, COLORS.get(r.label, fg)
            fr = r.next_frame()
            if fr is not None:
                im.paste(fr, (x, y))
            s = r.at(t)
            task = f'"{task_at(r.script, t)}"'
            shade(im, (x, y, x + int(d.textlength(task, font=f_task)) + 20, y + 34))
            d.text((x + 10, y + 3), task, font=f_task, fill=(250, 250, 250))
            fy = y + IH
            # the policy rate, bottom right
            bx0, by0, bx1, by1 = x + PW - 170, fy - 56, x + PW - 6, fy - 6
            shade(im, (bx0, by0, bx1, by1))
            val = f"{s['rate']:.1f}" if s["rate"] is not None else "--"
            d.text((bx0 + 8, by0 + 2), val, font=f_hz, fill=col)
            d.text((bx0 + 14 + d.textlength(val, font=f_hz), by0 + 16), "Hz", font=f_hzu, fill=fg)
            d.text((bx0 + 8, by0 + 36), f"{s['rt50']:.0f} ms round trip (median)" if s["rt50"] else "first call",
                   font=f_hzs, fill=dim)
            # the GPU, the engine's CPU and the package power, bottom left
            ux0, uy0 = x + 6, fy - 76
            shade(im, (ux0, uy0, ux0 + 196, fy - 6))
            for row, (lab, frac, txt, cb) in enumerate((
                    ("GPU", s["gpu"] / 100, f"{s['gpu']:.0f}%", (90, 170, 255)),
                    ("CPU", s["cores"] / CORES, f"{s['cores']:.1f} cores", (255, 170, 80)),
                    ("PWR", s["watts"] / MAX_W, f"{s['watts']:.0f} W", (240, 90, 90)))):
                yy = uy0 + 7 + row * 22
                d.text((ux0 + 7, yy - 2), lab, font=f_hzu, fill=fg)
                d.rectangle([ux0 + 50, yy + 3, ux0 + 120, yy + 13], fill=(70, 70, 80))
                d.rectangle([ux0 + 50, yy + 3, ux0 + 50 + int(70 * min(1.0, frac)), yy + 13], fill=cb)
                d.text((ux0 + 126, yy), txt, font=f_hzs, fill=fg)
            fallen = r.fell_at is not None and t >= r.fell_at
            if fallen:
                msg = f"FELL AT {r.fell_at:.1f} s"
                tw = d.textlength(msg, font=font(34))
                shade(im, (int(x + PW / 2 - tw / 2 - 16), y + 150, int(x + PW / 2 + tw / 2 + 16), y + 204))
                d.text((x + PW / 2 - tw / 2, y + 154), msg, font=font(34), fill=(255, 90, 90))
            kind = "fall" if fallen else "held" if t < r.hold else "old" if s["tok"] >= TOKENS - 1 else "act"
            colr, word = BADGE[kind]
            d.text((x, fy + 4), f"{min(t, r.t[-1]):5.1f} s", font=f_timer, fill=(245, 245, 245))
            bw = d.textlength(word, font=f_badge) + 18
            d.rounded_rectangle([x + 150, fy + 9, x + 150 + bw, fy + 33], 5, fill=colr)
            d.text((x + 159, fy + 11), word, font=f_badge, fill=(15, 15, 15))
            age = max(s["tok"], 0) * TOKEN_MS
            gx = x + 170 + int(bw)
            d.text((gx, fy + 6), "plan age", font=f_info, fill=dim)
            d.rectangle([gx + 62, fy + 13, gx + 262, fy + 23], fill=(70, 70, 80))
            d.rectangle([gx + 62, fy + 13, gx + 62 + int(200 * min(1.0, age / (TOKENS * TOKEN_MS))), fy + 23],
                        fill=BADGE["old"][0] if kind == "old" else (60, 200, 110))
            d.text((gx + 268, fy + 6), f"{age:.0f} ms", font=f_info, fill=dim)
            d.text((x, fy + 38), f"{s['n']} answers · pelvis {r.z[s['i']]:.2f} m"
                   + (" · the band holds the robot" if t < r.hold else ""), font=f_info, fill=dim)
        w.stdin.write(im.tobytes())
    w.stdin.close()
    w.wait()
    for r in R:
        r.video.kill()
        print(f"{r.label:13s} {len(r.rt)} answers, median round trip {np.median(r.rt):.0f} ms, "
              + (f"fell at {r.fell_at:.1f} s" if r.fell_at else "no fall"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
