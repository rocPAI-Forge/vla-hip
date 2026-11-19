#!/usr/bin/env python3
"""How often to call the VLA in the G1 demo (docs/gr00t-sonic.md, "How often to call the VLA"):
the runs of bench/gr00t_sonic_hz.sh, one bench/gr00t_sonic_demo.py run per setting and round
(DIR/<setting>_r<k>.npz, with DIR/<setting>_r1.mp4 rendered clean for the grid).

    gr00t_sonic_hz.py summary DIR              # the table; DIR/../summary.json
    gr00t_sonic_hz.py grid DIR OUT.mp4         # round 1 of each setting, 3 x 2, on one clock
    gr00t_sonic_hz.py chart DIR OUT.png        # four panels from summary.json (needs matplotlib)

Per run: the policy rate, round trip, plan age (the controller's token index x 20 ms, median),
the share of ticks with the plan used up, the joint acceleration RMS of the 29 body joints (the 50 Hz
log's second difference, while free and up: lower is smoother), the pelvis tilt p95, GPU busy,
package power, a fall (pelvis below 0.30 m) and a walk (more than 1 m in the walk's segment).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gr00t_sonic_demo as G  # noqa: E402
import gr00t_sonic_loop as L  # noqa: E402

ORDER = ["bf16_5", "bf16_7.5", "bf16_10", "bf16_14", "i8s2_10", "i8s2_15"]


def tilt(q):
    x, y = q[:, 4], q[:, 5]
    return np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))


def metrics(g):
    s = G.summarize(g)
    t, q = g["t"], g["qpos"]
    up = (t >= float(g["hold"])) & (q[:, 2] > G.FALLEN)
    acc = np.diff(q[:, 7:][:, L.BODY], 2, axis=0) / 0.02 ** 2
    m = {k: s[k] for k in ("label", "rate", "rt50", "eng50", "age50", "exhausted", "gpu", "watts",
                            "idle_watts", "falls", "fell_at", "dist")}
    m["accel_rms"] = float(np.sqrt(np.mean(acc[up[1:-1]] ** 2)))
    m["tilt95"] = float(np.percentile(tilt(q)[up], 95))
    m["walked"] = int(s["dist"] > 1.0)
    return m


def setting(path):
    return re.sub(r"_r\d+$", "", Path(path).stem)


def cmd_summary(d):
    runs = {}
    for f in sorted(d.glob("*_r*.npz")):
        runs.setdefault(setting(f), []).append(metrics(np.load(f)))
    out = {}
    print(f"{'setting':26s} runs calls/s  rt p50  age p50 used up  accel tilt95   GPU  power falls walked")
    for k in [c for c in ORDER if c in runs] + sorted(c for c in runs if c not in ORDER):
        rs = runs[k]
        o = {"label": rs[0]["label"], "runs": len(rs), "falls": sum(r["falls"] for r in rs),
             "walked": sum(r["walked"] for r in rs), "fell_at": [r["fell_at"] for r in rs if r["falls"]]}
        for m in ("rate", "rt50", "eng50", "age50", "exhausted", "accel_rms", "tilt95", "gpu", "watts",
                  "idle_watts", "dist"):
            v = [r[m] for r in rs]
            o[m], o[m + "_range"] = float(np.mean(v)), [float(min(v)), float(max(v))]
        out[k] = o
        print(f"{o['label']:26s} {len(rs):4d} {o['rate']:7.1f} {o['rt50']:7.1f} {o['age50']:8.0f} "
              f"{o['exhausted']:6.1f}% {o['accel_rms']:6.1f} {o['tilt95']:6.1f} {o['gpu']:4.0f}% "
              f"{o['watts']:5.1f}W {o['falls']:2d}/{len(rs)} {o['walked']:3d}/{len(rs)}")
    (d.parent / "summary.json").write_text(json.dumps(out, indent=1))
    print("wrote", d.parent / "summary.json")


def cmd_grid(d, out):
    import av
    import cv2
    tw, th, cap, head, font = 640, 360, 92, 64, cv2.FONT_HERSHEY_SIMPLEX
    tally = json.loads((d.parent / "summary.json").read_text())
    runs = []
    for k in [c for c in ORDER if (d / f"{c}_r1.mp4").exists()]:
        g = np.load(d / f"{k}_r1.npz")
        s = G.summarize(g)
        s["accel"] = metrics(g)["accel_rms"]
        t = tally[k]
        c = av.open(str(d / f"{k}_r1.mp4"))
        runs.append({"s": s, "box": c, "frames": c.decode(video=0), "last": None,
                     "col": (218, 105, 9) if k.startswith("bf16") else (36, 127, 26),  # BGR
                     "tally": f"falls {t['falls']}/{t['runs']}, accel {t['accel_rms']:.0f} over {t['runs']} runs",
                     "script": G.parse_script(str(g["script"])), "hold": float(g["hold"]),
                     "end": round(float(g["t"][-1]) * 50)})
    rows = -(-len(runs) // 3)
    W, H = tw * 3, head + (th + cap) * rows
    box = av.open(str(out), "w")
    st = box.add_stream("libx264", rate=25)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.options = {"crf": "23"}
    k, end = 0, max(r["end"] for r in runs)
    while k < end:
        canvas = np.full((H, W, 3), 255, np.uint8)
        t, alive = k / 50.0, 0
        for i, r in enumerate(runs):
            for _ in range(2):  # the 50 fps renders at 25 fps
                try:
                    r["last"] = next(r["frames"]).to_ndarray(format="bgr24")
                    alive += 1
                except StopIteration:
                    pass
            if r["last"] is None:
                continue
            x, y, s = (i % 3) * tw, head + (i // 3) * (th + cap), r["s"]
            canvas[y:y + th, x:x + tw] = cv2.resize(r["last"], (tw, th), interpolation=cv2.INTER_AREA)
            cv2.putText(canvas, s["label"], (x + 12, y + th + 26), font, 0.75, r["col"], 2, cv2.LINE_AA)
            line = (f"{s['rate']:.1f} calls/s   plan age {s['age50']:.0f} ms   GPU {s['gpu']:.0f}%   "
                    f"{s['watts']:.0f} W   joint accel {s['accel']:.0f}")
            cv2.putText(canvas, line, (x + 12, y + th + 52), font, 0.5, (70, 70, 70), 1, cv2.LINE_AA)
            cv2.putText(canvas, r["tally"], (x + 12, y + th + 76), font, 0.5, (120, 120, 120), 1, cv2.LINE_AA)
            if s["falls"] and t >= s["fell_at"]:
                cv2.putText(canvas, "FELL", (x + tw - 80, y + th + 26), font, 0.75, (40, 40, 210), 2, cv2.LINE_AA)
        if not alive:
            break
        cv2.putText(canvas, "GR00T N1.7 (G1) on vla-hip: how often the VLA is called", (16, 28), font, 0.8,
                    (31, 35, 40), 2, cv2.LINE_AA)
        cv2.putText(canvas, f't = {t:5.1f} s   "{G.task_at(runs[0]["script"], t)}"'
                    + ("   (held)" if t < runs[0]["hold"] else ""), (16, 54), font, 0.6, (87, 96, 106), 1, cv2.LINE_AA)
        for pkt in st.encode(av.VideoFrame.from_ndarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), format="rgb24")):
            box.mux(pkt)
        k += 2
    for pkt in st.encode():
        box.mux(pkt)
    box.close()
    for r in runs:
        r["box"].close()
    print("wrote", out)


def cmd_chart(d, out):
    try:
        import matplotlib
    except ImportError:
        sys.exit("chart needs matplotlib (uv pip install matplotlib into a venv of its own)")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = json.loads((d.parent / "summary.json").read_text())
    keys = [c for c in ORDER if c in D]
    names = [D[c]["label"].replace(" steps, ", "-step\n").replace("int8 DiT ", "int8\n").replace("BF16 ", "BF16\n")
             for c in keys]
    col = ["#0969da" if c.startswith("bf16") else "#1a7f37" for c in keys]
    panels = [("age50", "plan age when used, p50 (ms)", "lower: fresher plans"),
              ("accel_rms", "joint acceleration RMS (rad/s²)", "lower: smoother motion"),
              ("watts", "package power (W)", "whole APU"),
              ("gpu", "GPU busy (%)", "the rest is headroom")]
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, (k, title, sub) in zip(axs, panels):
        v = [D[c][k] for c in keys]
        err = [[D[c][k] - D[c][k + "_range"][0] for c in keys], [D[c][k + "_range"][1] - D[c][k] for c in keys]]
        ax.bar(range(len(keys)), v, color=col, yerr=err, capsize=3, ecolor="#57606a")
        ax.set_xticks(range(len(keys)), names, fontsize=8)
        ax.set_title(title, fontsize=10.5)
        ax.text(0.5, 1.07, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="#57606a")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eaeef2")
        ax.set_axisbelow(True)
        if k == "accel_rms":
            for i, c in enumerate(keys):
                if D[c]["falls"]:
                    ax.text(i, v[i] + err[1][i] + 1, f"fell {D[c]['falls']}/{D[c]['runs']}", ha="center",
                            fontsize=8, color="#cf222e")
    fig.suptitle("GR00T N1.7 (G1) on vla-hip: how often to call the VLA "
                 f"({D[keys[0]]['runs']} runs of 40 s per setting; bars the mean, whiskers the range)", fontsize=11, y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("wrote", out)


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("summary", "grid", "chart"):
        sys.exit(__doc__)
    d = Path(sys.argv[2])
    if sys.argv[1] == "summary":
        cmd_summary(d)
    elif sys.argv[1] == "grid":
        cmd_grid(d, Path(sys.argv[3]))
    else:
        cmd_chart(d, Path(sys.argv[3]))


if __name__ == "__main__":
    main()
