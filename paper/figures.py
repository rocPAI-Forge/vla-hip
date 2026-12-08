#!/usr/bin/env python3
"""Figures and table numbers of the report, from the logs in paper/data.

vla-hip's latencies come from the v0.4.0 bench/ab.sh session
(data/ab_v0.4.0-20261206.log), the ablation and energy from their logs. The
reference engines' times are the README's (vla.cpp CPU and ROCm from
bench/vlacpp.sh; Embodied.cpp CPU; the checkpoint's PyTorch on the CPU) and
the PyTorch-on-this-GPU times are VLA-HWBench's and ours (docs/perf/external.csv).

    python3 paper/figures.py      # writes paper/fig_*.pdf and prints the tables
"""
import re
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


def ab_medians(path):
    runs = defaultdict(list)
    for line in open(path):
        m = re.match(r"(\S+) A r\d+ p50=([0-9.]+)", line)
        if m:
            runs[m.group(1)].append(float(m.group(2)))
    return {k: statistics.median(v) for k, v in runs.items()}


def ablation_medians(path):
    runs = defaultdict(list)
    for line in open(path):
        m = re.match(r"(\S+) r\d+ p50=([0-9.]+)", line)
        if m:
            runs[m.group(1)].append(float(m.group(2)))
    return {k: statistics.median(v) for k, v in runs.items()}


def energy_rows(path):
    rows = {}
    for line in open(path):
        m = re.match(r"(\S+)\s+([0-9.]+) ms\s+([0-9.]+) W\s+([0-9.]+) W\s+([0-9.]+) J\s+([0-9.]+) J", line)
        if m:
            rows[m.group(1)] = dict(ms=float(m.group(2)), idle=float(m.group(3)), run=float(m.group(4)),
                                    j=float(m.group(5)), j_above=float(m.group(6)))
    return rows


AB = ab_medians(DATA / "ab_v0.4.0-20261206.log")

# model, views, vla-hip case, int8 case, CPU reference (ms, engine), vla.cpp ROCm ms, best PyTorch on this GPU
MODELS = [
    ("SmolVLA", 2, "smol_2v", "smol_2v_i8", (511.2, "vla.cpp CPU"), 378.5, (78.17, "LeRobot compile, ours")),
    ("pi0.5", 2, "pi05_10x50", "pi05_10x50_i8", (1585.6, "vla.cpp CPU"), 375.9, (442.0, "LeRobot compile, VLA-HWBench")),
    ("GR00T N1.7", 2, "gr00t_2v", "gr00t_2v_i8", (547.9, "vla.cpp CPU"), 210.1, (258.0, "Isaac-GR00T compile, VLA-HWBench; 16 actions")),
    ("VLA-JEPA", 2, "vlajepa_2v", "vlajepa_2v_i8", (544.4, "vla.cpp CPU"), 164.5, None),
    ("TurboVLA", 2, "turbovla_2v", None, (123.0, "vla.cpp CPU"), 33.9, None),
    ("VLA-Adapter", 2, "vla_adapter_2v", None, (935.9, "vla.cpp CPU"), 153.8, (114.0, "authors' PyTorch, VLA-HWBench")),
    ("Xiaomi-Robotics-0", 2, "xr0_2v", "xr0_2v_i8", (1174.7, "Embodied.cpp CPU"), None, None),
    ("Xiaomi-Robotics-1", 3, "xr1_3v", "xr1_3v_i8", (3089.2, "PyTorch f32 CPU"), None, None),
    ("LingBot-VLA-V2", 3, "lingbot_vla2_3v", "lingbot_vla2_3v_i8", (2964.9, "PyTorch bf16 CPU"), None, None),
    ("X-VLA", 2, "xvla_2v", "xvla_2v_i8", (2120.8, "Embodied.cpp CPU"), None, (206.0, "authors' PyTorch bf16, VLA-HWBench")),
]


def latency_table():
    print("% model & views & vla-hip BF16 & int8 & CPU ref & x & ROCm & x & PyTorch GPU & x")
    for name, v, c, ci, (cpu, eng), rocm, pt in MODELS:
        b = AB[c]
        i8 = AB.get(ci) if ci else None
        cells = [name, str(v), f"{b:.1f}", f"{i8:.1f}" if i8 else "--", f"{cpu:.0f}", f"{cpu / b:.1f}",
                 f"{rocm:.1f}" if rocm else "--", f"{rocm / b:.1f}" if rocm else "--",
                 f"{pt[0]:.0f}" if pt else "--", f"{pt[0] / b:.1f}" if pt else "--"]
        print(" & ".join(cells) + r" \\")


def fig_latency():
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    names = [m[0] for m in MODELS]
    x = range(len(MODELS))
    w = 0.21
    series = [
        ("CPU reference engine", [m[4][0] for m in MODELS], "#9e9e9e"),
        ("vla.cpp ROCm backend", [m[5] or 0 for m in MODELS], "#f4a261"),
        ("PyTorch on this GPU (best)", [m[6][0] if m[6] else 0 for m in MODELS], "#2a9d8f"),
        ("vla-hip BF16", [AB[m[2]] for m in MODELS], "#c1121f"),
    ]
    for k, (label, vals, col) in enumerate(series):
        xs = [i + (k - 1.5) * w for i in x]
        ax.bar([a for a, v in zip(xs, vals) if v], [v for v in vals if v], w, label=label, color=col)
    ax.set_yscale("log")
    ax.set_ylabel("latency per call (ms, log)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.grid(axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "fig_latency.pdf")


ABL = ablation_medians(DATA / "ablation_v0.4.0-20261207.log")
LADDERS = {
    "SmolVLA (2 views)": [("hipBLAS,\nf32 attn.", "smol_2v.1_blas_f32attn_eager"),
                          ("+ WMMA\nGEMMs", "smol_2v.2_packed_gemm"),
                          ("+ fused\nattn.", "smol_2v.3_fused_attn"),
                          ("+ HIP\ngraph", "smol_2v.4_graph"),
                          ("+ int8\nexpert", "smol_2v.5_int8")],
    "pi0.5 (10 steps x 50)": [("hipBLAS,\nf32 attn.", "pi05_10x50.1_blas_f32attn"),
                              ("+ WMMA\nGEMMs", "pi05_10x50.2_packed_gemm"),
                              ("+ fused\nattn.", "pi05_10x50.3_fused_attn"),
                              ("+ int8\nexpert", "pi05_10x50.4_int8")],
}


def fig_ablation():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, (title, steps) in zip(axes, LADDERS.items()):
        vals = [ABL[k] for _, k in steps]
        ax.bar(range(len(vals)), vals, color=["#9e9e9e"] + ["#c1121f"] * (len(vals) - 1))
        for i, v in enumerate(vals):
            ax.text(i, v * 1.02, f"{v:.0f}", ha="center", fontsize=7)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels([s for s, _ in steps], fontsize=7)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("ms", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "fig_ablation.pdf")


EN = energy_rows(DATA / "energy_v0.4.0-20261207.log")


def fig_energy():
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    groups = [("SmolVLA", "smol_2v"), ("pi0.5", "pi05_10x50"), ("GR00T N1.7", "gr00t_2v")]
    engines = [("vla.cpp CPU", "vlacpp-cpu", "#9e9e9e"), ("vla.cpp ROCm", "vlacpp-rocm", "#f4a261"),
               ("vla-hip BF16", "vla-hip", "#c1121f"), ("vla-hip int8", "vla-hip-int8", "#780000")]
    w = 0.2
    for k, (label, e, col) in enumerate(engines):
        vals = [EN[f"{g}.{e}"]["j"] for _, g in groups]
        ax.bar([i + (k - 1.5) * w for i in range(len(groups))], vals, w, label=label, color=col)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g for g, _ in groups])
    ax.set_ylabel("J per inference (socket)")
    ax.set_yscale("log")
    ax.set_ylim(2, 800)
    ax.legend(fontsize=7, ncol=4, frameon=False)
    ax.grid(axis="y", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "fig_energy.pdf")


def fig_sonic_stack():
    """Deployment stack: rates and core partition on one APU."""
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.25, 4.3)
    ax.axis("off")
    dark = ("#c1121f", "#1d3557", "#457b9d", "#2a9d8f")
    boxes = {
        "obs": (0.1, 2.75, 2.1, 1.25, "Observation\nego view 640×480\n+ prompt + 46-d state", "#e9ecef"),
        "vla": (2.75, 2.75, 2.2, 1.25, "GR00T N1.7 VLA\ncores 0–7 · 5 Hz\n(vla-hip or PyTorch)", "#c1121f"),
        "tok": (5.5, 2.75, 1.7, 1.25, "40 × (64-d token\n+ 14 hand joints)", "#f4a261"),
        "dec": (7.75, 2.75, 2.15, 1.25, "GEAR-SONIC\ndecoder (ONNX)\ncore 14 · 50 Hz", "#457b9d"),
        "bus": (7.75, 0.35, 2.15, 1.25, "EtherCAT emu.\n+ PD drives\ncore 15 · 1 kHz", "#1d3557"),
        "g1": (4.15, 0.35, 2.2, 1.25, "Unitree G1\n(MuJoCo)", "#2a9d8f"),
    }
    for x, y, w, h, text, col in boxes.values():
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=col, edgecolor="black",
                                   linewidth=0.8, alpha=0.9, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5,
                color="white" if col in dark else "black", zorder=3)

    def arrow(p0, p1, label=None, lxy=None, dashed=False, rad=0.0):
        ax.annotate("", xy=p1, xytext=p0, zorder=1,
                    arrowprops=dict(arrowstyle="->", color="black", lw=1.0,
                                    linestyle="--" if dashed else "-",
                                    connectionstyle=f"arc3,rad={rad}"))
        if label:
            ax.text(*lxy, label, fontsize=6.8, ha="center", va="center", color="#333")

    ym = 2.75 + 1.25 / 2
    arrow((2.2, ym), (2.75, ym))
    arrow((4.95, ym), (5.5, ym))
    arrow((7.2, ym), (7.75, ym))
    arrow((8.55, 2.75), (8.55, 1.6), "joint\ntargets", (8.05, 2.17))
    arrow((9.35, 1.6), (9.35, 2.75), "robot\nstate", (9.72, 2.17), dashed=True)
    arrow((7.75, 0.97), (6.35, 0.97), "torques", (7.05, 1.18))
    arrow((4.15, 0.97), (1.15, 2.75), "render + state", (2.1, 1.55), dashed=True, rad=-0.25)
    ax.text(5.0, -0.12, "One Ryzen AI Max+ 395 package: CPU cores and GPU share LPDDR5X",
            ha="center", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(HERE / "fig_sonic_stack.pdf")


def fig_sonic_headroom():
    """200 ms policy period: latency vs headroom at 5 Hz under full load."""
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    period = 200.0
    rows = [
        ("PyTorch ROCm BF16, 4 steps\np50 (p99 30 min)", 123.0, 177.0, "#9e9e9e"),
        ("vla-hip BF16, 4 steps\np50 (p99 30 min)", 64.7, 66.0, "#c1121f"),
        ("vla-hip int8 FFN, 2 steps\np50 (p99)", 40.9, 41.6, "#780000"),
    ]
    y = list(range(len(rows)))[::-1]
    for i, (label, p50, p99, col) in enumerate(rows):
        yi = y[i]
        ax.barh(yi, period, height=0.55, color="#e9ecef", edgecolor="none", zorder=1)
        ax.barh(yi, p50, height=0.55, color=col, edgecolor="none", zorder=2, label=None)
        # p99 tick
        ax.plot([p99, p99], [yi - 0.28, yi + 0.28], color="black", lw=1.2, zorder=3)
        ax.text(p50 / 2, yi, f"{p50:.0f} ms", ha="center", va="center", fontsize=8,
                color="white", zorder=4)
        spare = period - p50
        if spare > 25:
            ax.text(p50 + spare / 2, yi, f"{spare:.0f} ms free", ha="center", va="center",
                    fontsize=7.5, color="black", zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, period)
    ax.set_xlabel("one 5 Hz policy period (200 ms)")
    ax.axvline(period, color="black", lw=0.8)
    ax.text(period, max(y) + 0.55, "period end", ha="right", fontsize=7)
    ax.set_title("Observation-to-action latency under the full bus/decoder load", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_sonic_headroom.pdf")


if __name__ == "__main__":
    latency_table()
    print()
    for t, steps in LADDERS.items():
        print(t, [round(ABL[k], 1) for _, k in steps])
    for k in ("gr00t_2v.1_eager", "gr00t_2v.2_graph", "gr00t_2v.3_int8", "vlajepa_2v.1_f32vit_eager",
              "vlajepa_2v.2_graph", "vlajepa_2v.3_fp16_vit", "vlajepa_2v.4_int8"):
        print(k, round(ABL[k], 1))
    print()
    for k, r in EN.items():
        print(f"{k:28s} {r['ms']:8.1f} ms {r['run']:5.1f} W {r['j']:7.2f} J {r['j_above']:7.2f} J")
    fig_latency()
    fig_ablation()
    fig_energy()
    fig_sonic_stack()
    fig_sonic_headroom()
    print("wrote fig_sonic_stack.pdf, fig_sonic_headroom.pdf")
