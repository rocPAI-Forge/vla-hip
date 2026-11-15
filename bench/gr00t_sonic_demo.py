#!/usr/bin/env python3
"""A G1 demo of vla-hip behind Isaac-GR00T's policy-server protocol, in the rebuilt SONIC closed
loop of bench/gr00t_sonic_loop.py (docs/gr00t-sonic.md, "Simulation demo").

    gr00t_sonic_demo.py run [--script "0:stand,3:squat,11:stand,15:do a forward lunge,23:stand,..."]
                            [--seconds 40] [--hz 5] [--hold 2] [--log outputs/sonic_demo/run.npz]
    gr00t_sonic_demo.py render LOG.npz OUT.mp4

run starts python/vla_hip_gr00t_server.py and three processes:
- bus, core 15: the loop's 1 kHz MuJoCo G1 with the drives' PD law. The band holds the pelvis
  for --hold s after the scripted run starts, then lets go; the qpos is logged at 50 Hz.
- wbc, core 14: the loop's 50 Hz GEAR-SONIC decoder, unchanged.
- client, cores 0-7 (the server's too): an Isaac-GR00T policy client. Every 1/HZ s it renders
  the pelvis camera, builds the observation from the sim (bench/gr00t_sonic_loop.py's
  raw_state) with the script's instruction for that time, calls get_action over ZeroMQ
  (msgpack-numpy, as Isaac-GR00T's PolicyClient does) and hands the 40-step chunk to the wbc.
  Each instruction is called once before the run, so no HIP graph capture falls inside it.

The log holds the 50 Hz qpos and every call's instruction, round trip, engine time and camera
frame. render draws it afterwards (a third-person view, the camera frame inset, the instruction
and the latency on top), so the loop's timing does not pay for the video.
Needs the venv of bench/gr00t_sonic_loop.py plus tokenizers (the server's).
"""

import argparse
import os
import subprocess
import sys
import threading
import time
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import gr00t_sonic_loop as L  # noqa: E402

# "stand" between the motions: each training episode starts from standing, and a lunge asked for
# in the middle of a squat felled the G1 (2026-11-13)
SCRIPT = "0:stand,3:squat,11:stand,15:do a forward lunge,23:stand,27:walk and turn around"
INSET = (240, 320)


def parse_script(s):
    out = []
    for part in s.split(","):
        t, task = part.split(":", 1)
        out.append((float(t), task.strip()))
    return sorted(out)


def task_at(script, t):
    task = script[0][1]
    for t0, name in script:
        if t >= t0:
            task = name
    return task


def bus(name, hold, out):
    os.sched_setaffinity(0, {15})
    import mujoco
    shm, tx, rx, ctrl = L.attach(name)
    m = L.build_scene(False)
    d = mujoco.MjData(m)
    L.standing(m, d)
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    anchor = d.xpos[pel] - [0.0, 0.0, 0.02]
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    L.put(tx, np.concatenate(([d.time], d.qpos, d.qvel)))
    exe, late, log_t, log_q = [], [], [], []
    t_start, k = None, 0
    ctrl[1] = 1
    nxt = time.monotonic_ns()
    while not ctrl[0]:
        nxt += 1_000_000
        L.sleep_until(nxt)
        t0 = time.monotonic_ns()
        if t_start is None and ctrl[3] >= 2:
            t_start = d.time
        held = t_start is None or d.time < t_start + hold
        r = L.get(rx, 129)
        qt, kp, kd = r[:43], r[43:86], r[86:]
        for _ in range(2):
            d.ctrl[:] = np.clip(kp * (qt - d.qpos[7:]) - kd * d.qvel[6:], lo, hi)
            if held:
                rot = d.xmat[pel].reshape(3, 3)
                d.xfrc_applied[pel, :3] = 1000.0 * (anchor - d.xpos[pel]) - 100.0 * d.qvel[0:3]
                d.xfrc_applied[pel, 3:] = 200.0 * np.cross(rot[:, 2], [0, 0, 1]) - 20.0 * (rot @ d.qvel[3:6])
            else:
                d.xfrc_applied[pel] = 0
            mujoco.mj_step(m, d)
        L.put(tx, np.concatenate(([d.time], d.qpos, d.qvel)))
        if t_start is not None:
            exe.append(time.monotonic_ns() - t0)
            late.append(t0 - nxt)
            if k % 20 == 0:
                log_t.append(d.time - t_start)
                log_q.append(d.qpos.copy())
            k += 1
    out.put(("bus", np.array(exe) * 1e-6, np.array(late) * 1e-6, np.array(log_t), np.array(log_q)))
    del tx, rx, ctrl
    shm.close()


def client(name, a, out):
    os.sched_setaffinity(0, set(range(8)))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import cv2
    import msgpack_numpy as mnp
    import mujoco
    import zmq
    import gr00t_sonic as gs

    shm, tx, rx, ctrl = L.attach(name)
    m = L.build_scene(True)
    d = mujoco.MjData(m)
    L.standing(m, d)
    ren = mujoco.Renderer(m, 480, 640)
    zc = zmq.Context()
    sock = zc.socket(zmq.REQ)
    sock.setsockopt(zmq.RCVTIMEO, 120000)
    sock.connect(f"tcp://127.0.0.1:{a.port}")
    push = zc.socket(zmq.PUSH)
    push.connect(L.IPC)

    def call(endpoint, data=None):
        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        sock.send(mnp.packb(req, default=mnp.encode))
        res = mnp.unpackb(sock.recv(), object_hook=mnp.decode, raw=False)
        if isinstance(res, dict) and "error" in res:
            raise RuntimeError(res["error"])
        return res

    cfg = {k: c["as_json"] for k, c in call("get_modality_config").items()}
    vkey, lkey = cfg["video"]["modality_keys"][0], cfg["language"]["modality_keys"][0]
    lay = gs._state_layout(gs.DS)
    widths = [(k, lay[k]["end"] - lay[k]["start"]) for k in cfg["state"]["modality_keys"]]
    assert sum(w for _, w in widths) == 46, widths

    def observe(task):
        st = L.get(tx, 100)
        d.qpos[:] = st[1:51]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)
        ren.update_scene(d, camera="ego")
        rgb = ren.render()
        raw, states, off = L.raw_state(st[1:51]), {}, 0
        for k, w in widths:
            states[k] = raw[off:off + w].astype(np.float32)[None, None]
            off += w
        obs = {"video": {vkey: rgb[None, None]}, "state": states, "language": {lkey: [[task]]}}
        t0 = time.perf_counter()
        action, info = call("get_action", {"observation": obs, "options": None})
        rt = 1e3 * (time.perf_counter() - t0)
        tok = np.asarray(action["motion_token"][0], np.float64)
        hands = np.concatenate([np.asarray(action[k][0], np.float64)
                                for k in ("left_hand_joints", "right_hand_joints")], axis=-1)
        push.send(np.concatenate(([st[0]], tok.ravel(), hands.ravel())).tobytes())
        return st[0], rt, info["vla_hip_ms"][0], rgb

    while not (ctrl[1] and ctrl[2]):
        time.sleep(0.01)
    script = parse_script(a.script)
    for task in [t for _, t in script] + ["stand"]:
        observe(task)
    ctrl[3] = 2  # the bus takes its next step as t = 0: the band and its log count from there
    t_start = L.get(tx, 1)[0]
    rec = []
    nxt = time.monotonic_ns()
    while True:
        nxt += int(1e9 / a.hz)
        L.sleep_until(nxt)
        t_rel = L.get(tx, 1)[0] - t_start
        if t_rel >= a.seconds:
            break
        task = task_at(script, t_rel)
        t_obs, rt, eng, rgb = observe(task)
        small = cv2.resize(rgb, (INSET[1], INSET[0]), interpolation=cv2.INTER_AREA)
        rec.append((t_obs - t_start, task, rt, eng, small))
    ctrl[0] = 1
    call("kill")
    out.put(("client", rec, t_start))
    ren.close()
    del tx, rx, ctrl
    shm.close()


GPU_BUSY = Path("/sys/class/drm/card0/device/gpu_busy_percent")


def cpu_ticks():
    """(busy, total) jiffies of every logical CPU, from /proc/stat."""
    busy, total = [], []
    for line in open("/proc/stat"):
        if line.startswith("cpu") and line[3].isdigit():
            f = [int(x) for x in line.split()[1:]]
            total.append(sum(f[:8]))
            busy.append(total[-1] - f[3] - f[4])
    return np.array(busy), np.array(total)


def gfx_ns(pid):
    """GPU graphics-engine time of a process (DRM fdinfo), each DRM client once."""
    seen = {}
    for p in Path(f"/proc/{pid}/fdinfo").glob("*"):
        try:
            lines = p.read_text().splitlines()
        except OSError:
            continue
        kv = dict(line.split(":", 1) for line in lines if ":" in line)
        if "drm-engine-gfx" in kv:
            seen[kv.get("drm-client-id", p.name).strip()] = int(kv["drm-engine-gfx"].split()[0])
    return sum(seen.values())


def sample(arr, pid, stop, rows, period=0.05):
    """Every period s: the sim time, each logical CPU's busy share over the period, the GPU's
    busy percent (amdgpu's own running average) and the share of the period the client spent
    on the graphics engine (rendering); the engine's compute is not in DRM fdinfo."""
    b0, t0 = cpu_ticks()
    g0, w0 = gfx_ns(pid), time.monotonic_ns()
    while not stop.wait(period):
        b1, t1 = cpu_ticks()
        g1, w1 = gfx_ns(pid), time.monotonic_ns()
        cpu = 100.0 * (b1 - b0) / np.maximum(t1 - t0, 1)
        gpu = float(GPU_BUSY.read_text()) if GPU_BUSY.exists() else float("nan")
        rows.append((L.get(arr[L.TX], 1)[0], gpu, 100.0 * (g1 - g0) / max(w1 - w0, 1), *cpu))
        b0, t0, g0, w0 = b1, t1, g1, w1


def start_server(a, log):
    cmd = [sys.executable, str(ROOT / "python/vla_hip_gr00t_server.py"), "--gguf", str(a.gguf),
           "--embodiment-tag", "unitree_g1_sonic", "--tokenizer", str(a.tokenizer),
           "--host", "127.0.0.1", "--port", str(a.port)]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         preexec_fn=lambda: os.sched_setaffinity(0, set(range(8))))
    f = open(log, "w")
    for line in p.stdout:
        f.write(line)
        f.flush()
        if "listening" in line:
            break
    else:
        raise RuntimeError(f"server did not start, see {log}")

    def drain():
        for line in p.stdout:
            f.write(line)
            f.flush()

    threading.Thread(target=drain, daemon=True).start()
    return p


def cmd_run(a):
    import gr00t_sonic as gs
    a.log.parent.mkdir(parents=True, exist_ok=True)
    os.sched_setaffinity(0, set(range(8, 14)))
    stand = next(s for s in gs.samples(gs.DS, 1) if s[2] == "stand")[5][0]
    server = start_server(a, a.log.with_suffix(".server.log"))
    shm = shared_memory.SharedMemory(create=True, size=235 * 8)
    arr = np.ndarray((235,), np.float64, shm.buf)
    arr[:] = 0
    kp, kd = np.full(43, L.HAND_KP), np.full(43, L.HAND_KD)
    kp[L.BODY], kd[L.BODY] = L.KP, L.KD
    qt = np.zeros(43)
    qt[L.BODY] = L.DEFAULT
    L.put(arr[L.RX], np.concatenate((qt, kp, kd)))
    ctx = get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=client, args=(shm.name, a, out)),
             ctx.Process(target=bus, args=(shm.name, a.hold, out)),
             ctx.Process(target=L.wbc, args=(shm.name, a.seconds + 600, stand, out))]
    for p in procs:
        p.start()
    stop, rows = threading.Event(), []
    sampler = threading.Thread(target=sample, args=(arr, procs[0].pid, stop, rows), daemon=True)
    sampler.start()
    res = {}
    for _ in procs:
        r = out.get()
        res[r[0]] = r[1:]
    stop.set()
    sampler.join()
    for p in procs:
        p.join()
    server.wait(timeout=60)
    del arr
    shm.close()
    shm.unlink()

    rec, t_start = res["client"]
    b_exe, b_late, log_t, log_q = res["bus"]
    dec, w_exe, w_late, idx = res["wbc"]
    u = np.array(rows)
    keep = (u[:, 0] >= t_start) & (u[:, 0] - t_start <= a.seconds)
    u = u[keep]
    np.savez_compressed(
        a.log, t=log_t, qpos=log_q, hold=a.hold, script=a.script, hz=a.hz,
        call_t=np.array([r[0] for r in rec]), call_task=np.array([r[1] for r in rec]),
        call_rt=np.array([r[2] for r in rec]), call_ms=np.array([r[3] for r in rec]),
        frames=np.stack([r[4] for r in rec]),
        u_t=u[:, 0] - t_start, u_gpu=u[:, 1], u_render=u[:, 2], u_cpu=u[:, 3:],
        wbc_dec=dec, wbc_miss=int(np.sum(w_exe + w_late > 20.0)), wbc_ticks=len(w_exe),
        bus_over=int(np.sum(b_exe + b_late > 1.0)), bus_cycles=len(b_exe),
        bus_exe=float(np.percentile(b_exe, 50)))
    rt, eng = np.array([r[2] for r in rec]), np.array([r[3] for r in rec])
    z = log_q[:, 2]
    free = log_t >= a.hold
    fell = np.where(free & (z < 0.45))[0]
    print(f"{len(rec)} get_action calls at {a.hz:g} Hz over {a.seconds:g} s: round trip p50 "
          f"{np.percentile(rt, 50):.1f} p99 {np.percentile(rt, 99):.1f} ms, engine p50 "
          f"{np.percentile(eng, 50):.1f} p99 {np.percentile(eng, 99):.1f} ms")
    print(f"pelvis height free: min {z[free].min():.2f} max {z[free].max():.2f} m; "
          f"fell: {'at %.1f s' % log_t[fell[0]] if len(fell) else 'no'}; "
          f"base moved {np.linalg.norm(log_q[-1, :2] - log_q[0, :2]):.1f} m")
    print(f"wbc: {int(np.sum(w_exe + w_late > 20.0))} of {len(w_exe)} ticks past 20 ms; bus: "
          f"{int(np.sum(b_exe + b_late > 1.0))} of {len(b_exe)} cycles past 1 ms")
    cpu = u[:, 3:]
    print(f"GPU busy mean {np.nanmean(u[:, 1]):.1f}% (rendering {u[:, 2].mean():.1f}%); CPU mean: "
          f"cores 0-7 {cpu[:, 0:8].mean():.1f}%, core 14 {cpu[:, 14].mean():.1f}%, "
          f"core 15 {cpu[:, 15].mean():.1f}%, others {np.delete(cpu, [*range(8), 14, 15], 1).mean():.1f}%")
    print("log", a.log)


def cmd_render(a):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import av
    import cv2
    import mujoco

    g = np.load(a.log)
    m = L.build_scene(False)
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 720
    m.site_rgba[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "com_marker"), 3] = 0
    d = mujoco.MjData(m)
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    ren = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = 3.2, 135.0, -15.0
    box = av.open(str(a.out), "w")
    st = box.add_stream("libx264", rate=50)
    st.width, st.height, st.pix_fmt = 1280, 720, "yuv420p"
    st.options = {"crf": "22"}
    ct, frames = g["call_t"], g["frames"]
    hold, font = float(g["hold"]), cv2.FONT_HERSHEY_SIMPLEX
    look = None

    def shade(img, x0, y0, x1, y1):
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.45).astype(np.uint8)

    def text(img, s, xy, scale, thick=1):
        cv2.putText(img, s, xy, font, scale, (255, 255, 255), thick, cv2.LINE_AA)

    for t, q in zip(g["t"], g["qpos"]):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        p = d.xpos[pel].copy()
        look = p if look is None else 0.92 * look + 0.08 * p
        cam.lookat[:] = [look[0], look[1], 0.7]
        ren.update_scene(d, camera=cam)
        img = ren.render().copy()
        i = int(np.searchsorted(ct, t, side="right")) - 1
        if i >= 0:
            h, w = INSET
            img[16:16 + h, 1280 - 16 - w:1280 - 16] = frames[i]
            cv2.rectangle(img, (1280 - 17 - w, 15), (1280 - 16, 16 + h), (255, 255, 255), 1)
            text(img, "robot camera (VLA input)", (1280 - 16 - w, 16 + h + 22), 0.55)
        if a.clean:
            for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                box.mux(pkt)
            continue
        shade(img, 0, 0, 760, 140)
        shade(img, 0, 680, 1280, 720)
        if i >= 0:
            task = str(g["call_task"][i])
            text(img, f'"{task}"', (24, 56), 1.3, 2)
            text(img, f"vla-hip: {g['call_ms'][i]:.1f} ms engine, {g['call_rt'][i]:.1f} ms round trip",
                 (24, 92), 0.7)
        text(img, f"t = {t:5.1f} s" + ("   (held)" if t < hold else ""), (24, 124), 0.7)
        text(img, "GR00T N1.7 (GEAR-SONIC G1) on vla-hip, Radeon 8060S (Strix Halo)  |  "
             "Isaac-GR00T policy-server protocol  |  MuJoCo, real time", (24, 700), 0.55)
        for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            box.mux(pkt)
    for pkt in st.encode():
        box.mux(pkt)
    box.close()
    print("wrote", a.out)


def cmd_web(a):
    import datetime
    import json
    import shutil
    g = np.load(a.log)
    t, q = g["t"], g["qpos"]
    hold = float(g["hold"])
    script = parse_script(str(g["script"]))
    seconds = float(np.ceil(t[-1]))
    free = t >= hold
    walk = np.array([task_at(script, x).startswith("walk") for x in t])
    xy = q[walk][::25, :2]  # every 0.5 s, so the stride's sway does not count as distance
    rt, ms, u_cpu = g["call_rt"], g["call_ms"], g["u_cpu"]
    summary = {
        "rt50": np.percentile(rt, 50), "rt99": np.percentile(rt, 99),
        "eng50": np.percentile(ms, 50), "eng99": np.percentile(ms, 99),
        "gpu": np.nanmean(g["u_gpu"]), "render": g["u_render"].mean(),
        "falls": int(np.any(free & (q[:, 2] < 0.45))), "zmin": q[free, 2].min(),
        "dist": np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() if len(xy) > 1 else 0.0,
        "wbc_miss": int(g["wbc_miss"]), "wbc_ticks": int(g["wbc_ticks"]),
        "bus_over": int(g["bus_over"]), "bus_cycles": int(g["bus_cycles"]), "bus_exe": float(g["bus_exe"]),
        "wbc_dec": float(np.percentile(g["wbc_dec"], 50)),
        "cpu_vla": u_cpu[:, 0:8].mean(), "cpu_wbc": u_cpu[:, 14].mean(), "cpu_bus": u_cpu[:, 15].mean(),
    }
    r = lambda x, n=2: [round(float(v), n) for v in x]  # noqa: E731
    data = {
        "date": datetime.date.fromtimestamp(a.log.stat().st_mtime).isoformat(),
        "seconds": seconds, "hold": hold, "script": script,
        "call_t": r(g["call_t"], 3), "call_task": [str(s) for s in g["call_task"]],
        "call_rt": r(rt), "call_ms": r(ms),
        "u_t": r(g["u_t"], 3), "u_gpu": r(g["u_gpu"], 1), "u_render": r(g["u_render"], 2),
        "u_cpu": [r(u_cpu[:, c], 1) for c in range(u_cpu.shape[1])],
        "summary": {k: float(v) for k, v in summary.items()},
    }
    a.outdir.mkdir(parents=True, exist_ok=True)
    page = (HERE / "gr00t_sonic_demo.html").read_text().replace("/*DATA*/null", json.dumps(data))
    (a.outdir / "index.html").write_text(page)
    shutil.copyfile(a.video, a.outdir / "demo.mp4")
    print(f"wrote {a.outdir / 'index.html'} and demo.mp4 ({len(page) // 1024} KB page)")


def main():
    import gr00t_sonic as gs
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--script", default=SCRIPT, help="comma-separated SECONDS:INSTRUCTION")
    r.add_argument("--seconds", type=float, default=40.0)
    r.add_argument("--hz", type=float, default=5.0)
    r.add_argument("--hold", type=float, default=2.0, help="band on for this long after the start")
    r.add_argument("--gguf", type=Path, default=gs.GGUF)
    r.add_argument("--tokenizer", type=Path,
                   default=Path(os.environ.get("SONIC_TOKENIZER", ROOT / ".cache/cosmos_r2_tok")))
    r.add_argument("--port", type=int, default=5597)
    r.add_argument("--log", type=Path, default=ROOT / "outputs/sonic_demo/run.npz")
    v = sub.add_parser("render")
    v.add_argument("log", type=Path)
    v.add_argument("out", type=Path)
    v.add_argument("--clean", action="store_true",
                   help="only the robot camera inset: the instruction and latency are left to the web page")
    w = sub.add_parser("web", help="a three-tab page replaying a run: the video with its CPU and GPU "
                                   "use, the architecture, the numbers (bench/gr00t_sonic_demo.html)")
    w.add_argument("log", type=Path)
    w.add_argument("video", type=Path)
    w.add_argument("outdir", type=Path)
    a = ap.parse_args()
    {"run": cmd_run, "render": cmd_render, "web": cmd_web}[a.cmd](a)


if __name__ == "__main__":
    main()
