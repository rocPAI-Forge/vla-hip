#!/usr/bin/env python3
"""CPU and GPU use during one LIBERO episode, for bench/libero_video/grid.py: every PERIOD s
until the first of the given processes ends, one JSON line with time.monotonic(), the GPU's busy
percent (amdgpu's gpu_busy_percent, a running average) and each process's CPU use in cores (the
scheduler's run time of all its threads, /proc/PID/task/*/schedstat; /proc/stat's per-CPU shares
come from the tick and alias with short periodic work). Standard library only.

    sample_usage.py OUT.jsonl NAME=PID [NAME=PID ...] [--period 0.05]
"""
import argparse
import json
import time
from pathlib import Path

GPU_BUSY = Path("/sys/class/drm/card0/device/gpu_busy_percent")


def run_ns(pid):
    total = 0
    for p in Path(f"/proc/{pid}/task").glob("*/schedstat"):
        try:
            total += int(p.read_text().split()[0])
        except (OSError, ValueError, IndexError):
            pass
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("pids", nargs="+", metavar="NAME=PID")
    ap.add_argument("--period", type=float, default=0.05)
    a = ap.parse_args()
    out, period, pids = a.out, a.period, dict(kv.split("=") for kv in a.pids)
    with open(out, "w") as f:
        r0, w0 = {k: run_ns(p) for k, p in pids.items()}, time.monotonic()
        while all(Path(f"/proc/{p}").exists() for p in pids.values()):
            time.sleep(period)
            r1, w1 = {k: run_ns(p) for k, p in pids.items()}, time.monotonic()
            dw = max(w1 - w0, 1e-6) * 1e9
            gpu = float(GPU_BUSY.read_text()) if GPU_BUSY.exists() else None
            f.write(json.dumps({"t": round(w1, 4), "gpu": gpu,
                                "cores": {k: round((r1[k] - r0[k]) / dw, 3) for k in pids}}) + "\n")
            f.flush()
            r0, w0 = r1, w1


if __name__ == "__main__":
    main()
