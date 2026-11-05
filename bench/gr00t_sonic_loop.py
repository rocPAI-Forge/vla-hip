#!/usr/bin/env python3
"""vla-hip inside a rebuilt SONIC closed loop (docs/gr00t-sonic.md,
"Next to the closed loop's load").

    gr00t_sonic_loop.py [--hz 5] [--seconds 45] [--load full|render|none] [--task squat]

the PyTorch ROCm baseline times its VLA inside a closed loop of three processes. This
rebuilds the loop from public parts, with the PyTorch ROCm baseline's rates and core
placement, to time vla-hip beside the same kind of load:

- bus, core 15: the 1 kHz EtherCAT master emulation. Every 1 ms: read the
  RxPDO image, two 0.5 ms MuJoCo steps of the G1 (gear_sonic's
  g1_29dof_with_hand MJCF) with the PD law in the drives (CSP), write the TxPDO
  image.
- wbc, core 14: the 50 Hz whole-body controller. Every 20 ms: read TxPDO, take
  the newest chunk's token for the sim time (snapped to the 1/16 grid), build
  the decoder observation as gear_sonic_deploy does (994 values: token, then 10
  frames each of base angular velocity, joint positions and velocities, last
  actions and gravity direction, oldest first, IsaacLab order), run GEAR-SONIC's
  release decoder on ONNX Runtime's CPU EP (one thread), write RxPDO.
- vla, cores 0-7: every 1/HZ s: snapshot TxPDO, render the 640x480 pelvis view
  with EGL from its own model, run bench/gr00t_sonic.py's observation-to-action
  path, push the chunk (sim time, 40 x 78) over ZMQ.

The parent (cores 8-13) holds the robot in an elastic band for the whole run and
prints the timings. --load render keeps only the vla process and its rendering
(the robot stands still); --load none feeds it a recorded frame instead.
What the PyTorch ROCm baseline has and this does not: SCHED_FIFO, isolated cores and the PM
QoS request (root on this machine), and its own observation building and scene.
Needs mujoco >= 3.2 (MjSpec), onnxruntime, pyzmq, pyopengl, opencv, pyarrow, av.
"""

import argparse
import gc
import os
import sys
import time
from multiprocessing import get_context, shared_memory
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("SONIC_ASSETS", "/home/amd/HF-MODELS/gear-sonic"))
SCENE = ASSETS / "g1/scene_43dof.xml"
DECODER = ASSETS / "model_decoder.release.onnx"
IPC = "ipc:///tmp/vla_hip_sonic_chunks"

# gear_sonic_deploy policy_parameters.hpp, the 29 body joints in its MuJoCo order
ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
EFFORT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
LEG = ["7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020"]
ARM = ["5020"] * 5 + ["4010"] * 2
MOTOR = LEG + LEG + ["7520_14", "5020", "5020"] + ARM + ARM
DOUBLE = {4, 5, 10, 11, 13, 14}  # ankles, waist roll and pitch: twice the gains
WN = 10 * 2.0 * 3.1415926535
KP = np.array([ARMATURE[t] * WN * WN * (2 if i in DOUBLE else 1) for i, t in enumerate(MOTOR)])
KD = np.array([4.0 * ARMATURE[t] * WN * (2 if i in DOUBLE else 1) for i, t in enumerate(MOTOR)])
SCALE = np.array([0.25 * EFFORT[t] / (ARMATURE[t] * WN * WN) for t in MOTOR])
DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0] * 2 + [0, 0, 0]
                   + [0.2, 0.2, 0, 0.6, 0, 0, 0] + [0.2, -0.2, 0, 0.6, 0, 0, 0])
ISAAC_TO_MJ = [0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12,
               16, 20, 22, 24, 26, 28]
MJ_TO_ISAAC = [0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25,
               19, 26, 20, 27, 21, 28]
# the 43 actuated joints of the MJCF: left leg, right leg, waist, left arm, left hand, right arm,
# right hand; the deploy's 29 body joints skip the hands
BODY = list(range(22)) + list(range(29, 36))
LHAND, RHAND = list(range(22, 29)), list(range(36, 43))
HAND_KP, HAND_KD = 2.0, 0.05

# shared memory: TxPDO [seq, sim time, qpos 50, qvel 49], RxPDO [seq, q* 43, kp 43, kd 43],
# CTRL [stop, bus ready, wbc ready, vla ready]
TX, RX, CTRL = slice(0, 101), slice(101, 231), slice(231, 235)


def attach(name):
    shm = shared_memory.SharedMemory(name=name)
    a = np.ndarray((235,), np.float64, shm.buf)
    return shm, a[TX], a[RX], a[CTRL]


def put(buf, values):
    """Single-writer seqlock: odd while writing."""
    buf[0] += 1
    buf[1:1 + len(values)] = values
    buf[0] += 1


def get(buf, n):
    while True:
        s = buf[0]
        if int(s) % 2 == 0:
            out = buf[1:1 + n].copy()
            if buf[0] == s:
                return out


def sleep_until(t_ns):
    dt = t_ns - time.monotonic_ns()
    if dt > 0:
        time.sleep(dt * 1e-9)


def build_scene(camera):
    import mujoco
    spec = mujoco.MjSpec.from_file(str(SCENE))
    if camera:
        # the training views: a level, forward-looking pelvis camera over a grey scene
        spec.body("pelvis").add_camera(name="ego", pos=[0.15, 0, 0.0], xyaxes=[0, -1, 0, 0, 0, 1],
                                       fovy=60)
        for t in spec.textures:
            if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                t.rgb1, t.rgb2 = [0.42, 0.42, 0.42], [0.42, 0.42, 0.42]
            else:
                t.rgb1, t.rgb2, t.markrgb = [0.46, 0.46, 0.45], [0.40, 0.40, 0.39], [0.5, 0.5, 0.5]
    m = spec.compile()
    m.opt.timestep = 0.0005
    return m


def standing(m, d):
    import mujoco
    d.qpos[:7] = [0, 0, 1.0, 1, 0, 0, 0]
    d.qpos[7:] = 0
    d.qpos[7:][BODY] = DEFAULT
    mujoco.mj_forward(m, d)
    low = min(d.geom_xpos[g][2] - m.geom_rbound[g] for g in range(m.ngeom) if m.geom_bodyid[g] > 0)
    d.qpos[2] = 1.0 - low
    mujoco.mj_forward(m, d)


def quat_inv_rotate(q, v):
    w, x, y, z = q
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                  [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                  [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
    return r.T @ v


def bus(name, seconds, out):
    os.sched_setaffinity(0, {15})
    import mujoco
    shm, tx, rx, ctrl = attach(name)
    m = build_scene(False)
    d = mujoco.MjData(m)
    standing(m, d)
    pel = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    # standing() clears the floor by bounding spheres; 2 cm lower puts the feet on it
    anchor = d.xpos[pel] - [0.0, 0.0, 0.02]
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    put(tx, np.concatenate(([d.time], d.qpos, d.qvel)))
    n = int(seconds * 1000)
    exe, late, win, con = np.zeros(n), np.zeros(n), np.zeros(n, bool), np.zeros(n)
    k = 0
    gc.collect()
    gc.freeze()
    gc.disable()
    ctrl[1] = 1
    nxt = time.monotonic_ns()
    while not ctrl[0] and k < n:
        nxt += 1_000_000
        sleep_until(nxt)
        t0 = time.monotonic_ns()
        r = get(rx, 129)
        qt, kp, kd = r[:43], r[43:86], r[86:]
        for _ in range(2):
            d.ctrl[:] = np.clip(kp * (qt - d.qpos[7:]) - kd * d.qvel[6:], lo, hi)
            rot = d.xmat[pel].reshape(3, 3)
            d.xfrc_applied[pel, :3] = 1000.0 * (anchor - d.xpos[pel]) - 100.0 * d.qvel[0:3]
            d.xfrc_applied[pel, 3:] = 200.0 * np.cross(rot[:, 2], [0, 0, 1]) - 20.0 * (rot @ d.qvel[3:6])
            mujoco.mj_step(m, d)
        put(tx, np.concatenate(([d.time], d.qpos, d.qvel)))
        exe[k], late[k] = time.monotonic_ns() - t0, t0 - nxt
        win[k], con[k] = ctrl[3] >= 2, d.ncon
        k += 1
    w = win[:k]
    out.put(("bus", exe[:k][w] * 1e-6, late[:k][w] * 1e-6, con[:k][w], bool(np.isnan(d.qpos).any())))
    del tx, rx, ctrl
    shm.close()


def wbc(name, seconds, stand_token, out):
    os.sched_setaffinity(0, {14})
    import onnxruntime as ort
    import zmq
    shm, tx, rx, ctrl = attach(name)
    o = ort.SessionOptions()
    o.intra_op_num_threads = o.inter_op_num_threads = 1
    o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess = ort.InferenceSession(str(DECODER), o, providers=["CPUExecutionProvider"])
    pull = zmq.Context().socket(zmq.PULL)
    pull.bind(IPC)
    kp, kd = np.full(43, HAND_KP), np.full(43, HAND_KD)
    kp[BODY], kd[BODY] = KP, KD
    qt = np.zeros(43)
    hist = {k: np.zeros((10, w)) for k, w in (("w", 3), ("q", 29), ("dq", 29), ("a", 29), ("g", 3))}
    last = np.zeros(29)
    chunk = None
    n = int(seconds * 50)
    dec, exe, late, idx = np.zeros(n), np.zeros(n), np.zeros(n), np.full(n, -1.0)
    win = np.zeros(n, bool)
    k = 0
    gc.collect()
    gc.freeze()
    gc.disable()
    ctrl[2] = 1
    nxt = time.monotonic_ns()
    while not ctrl[0] and k < n:
        nxt += 20_000_000
        sleep_until(nxt)
        t0 = time.monotonic_ns()
        st = get(tx, 100)
        t_sim, qpos, qvel = st[0], st[1:51], st[51:100]
        while True:
            try:
                v = np.frombuffer(pull.recv(zmq.NOBLOCK), np.float64)
            except zmq.Again:
                break
            chunk = (v[0], v[1:2561].reshape(40, 64), v[2561:3121].reshape(40, 14))
        token, hands = stand_token, np.zeros(14)
        if chunk is not None:
            i = min(39, max(0, int((t_sim - chunk[0]) / 0.02)))
            token, hands, idx[k] = chunk[1][i], chunk[2][i], i
        token = np.round(token * 16) / 16
        qb, dqb = qpos[7:][BODY], qvel[6:][BODY]
        new = {"w": qvel[3:6], "q": (qb - DEFAULT)[MJ_TO_ISAAC], "dq": dqb[MJ_TO_ISAAC], "a": last,
               "g": quat_inv_rotate(qpos[3:7], np.array([0.0, 0.0, -1.0]))}
        for key, val in new.items():
            hist[key][:-1] = hist[key][1:]
            hist[key][-1] = val
        obs = np.concatenate([token] + [hist[key].ravel() for key in ("w", "q", "dq", "a", "g")])
        t1 = time.monotonic_ns()
        act = sess.run(None, {"obs_dict": obs[None].astype(np.float32)})[0][0].astype(np.float64)
        t2 = time.monotonic_ns()
        qt[BODY] = DEFAULT + act[ISAAC_TO_MJ] * SCALE
        qt[LHAND], qt[RHAND] = hands[:7], hands[7:]
        put(rx, np.concatenate((qt, kp, kd)))
        last = act
        dec[k], exe[k], late[k] = t2 - t1, time.monotonic_ns() - t0, t0 - nxt
        win[k] = ctrl[3] >= 2
        k += 1
    w = win[:k]
    out.put(("wbc", dec[:k][w] * 1e-6, exe[:k][w] * 1e-6, late[:k][w] * 1e-6, idx[:k][w]))
    del tx, rx, ctrl
    shm.close()


def vla(name, a, out):
    os.sched_setaffinity(0, set(range(8)))
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.path.insert(0, str(HERE))
    import gr00t_sonic as gs
    shm, tx, rx, ctrl = attach(name)
    model, norm = gs.load_model(a.gguf), gs.Norm(a.stats)
    rng = np.random.default_rng(0)
    push = None
    if a.load == "full":
        import zmq
        push = zmq.Context().socket(zmq.PUSH)
        push.connect(IPC)
    if a.load == "none":
        _, _, _, frame, frame_state, _ = next(s for s in gs.samples(a.ds, 3) if s[2] == a.task)
    else:
        import mujoco
        m = build_scene(True)
        d = mujoco.MjData(m)
        standing(m, d)
        ren = mujoco.Renderer(m, 480, 640)
        if a.load == "render":
            put(tx, np.concatenate(([d.time], d.qpos, d.qvel)))

    def observe():
        st = get(tx, 100)
        t0 = time.perf_counter()
        if a.load == "none":
            rgb, raw = frame, frame_state
        else:
            d.qpos[:] = st[1:51]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            ren.update_scene(d, camera="ego")
            rgb = ren.render()
            # the dataset's 43-d state: the 29 body joints in IsaacLab order, absolute, then zeros,
            # cut into the processor's groups by meta/modality.json; then the gravity direction
            v43 = np.concatenate((st[1:51][7:][BODY][MJ_TO_ISAAC], np.zeros(14)))
            grav = quat_inv_rotate(st[1:51][3:7], np.array([0.0, 0.0, -1.0]))
            raw = np.concatenate((v43[0:6], v43[6:12], v43[12:15], v43[15:22], v43[29:36],
                                  v43[22:29], v43[36:43], grav))
        t1 = time.perf_counter()
        act = gs.observe(model, norm, a.task, rgb, raw, rng)
        t2 = time.perf_counter()
        if push is not None:
            push.send(np.concatenate(([st[0]], act[:, :64].ravel(), act[:, 64:78].ravel())).tobytes())
        return 1e3 * (t1 - t0), 1e3 * (t2 - t1), model.last_stats.ms_total

    while a.load == "full" and not (ctrl[1] and ctrl[2]):
        time.sleep(0.01)
    for _ in range(10):
        observe()
    ctrl[3] = 1
    time.sleep(1.0)
    ctrl[3] = 2  # bus and wbc count from here
    n = int(a.seconds * a.hz)
    res = np.zeros((n, 3))
    nxt = time.monotonic_ns()
    for k in range(n):
        nxt += int(1e9 / a.hz)
        sleep_until(nxt)
        res[k] = observe()
    ctrl[0] = 1
    out.put(("vla", res))
    if a.load != "none":
        ren.close()
    del tx, rx, ctrl
    shm.close()


def pct(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--seconds", type=float, default=45.0)
    ap.add_argument("--load", choices=("full", "render", "none"), default="full")
    ap.add_argument("--task", default="squat")
    ap.add_argument("--gguf", type=Path, default=Path("/home/amd/HF-MODELS/gr00t-sonic/gr00t-sonic.gguf"))
    ap.add_argument("--stats", type=Path,
                    default=Path("/home/amd/HF-MODELS/gr00t-sonic/experiment_cfg/dataset_statistics.json"))
    ap.add_argument("--ds", type=Path, default=Path("/home/amd/HF-MODELS/sonic-vla-ds"))
    a = ap.parse_args()
    os.sched_setaffinity(0, set(range(8, 14)))
    sys.path.insert(0, str(HERE))
    import gr00t_sonic as gs
    stand = next(s for s in gs.samples(a.ds, 1) if s[2] == "stand")[5][0]
    shm = shared_memory.SharedMemory(create=True, size=235 * 8)
    arr = np.ndarray((235,), np.float64, shm.buf)
    arr[:] = 0
    kp, kd = np.full(43, HAND_KP), np.full(43, HAND_KD)
    kp[BODY], kd[BODY] = KP, KD
    qt = np.zeros(43)
    qt[BODY] = DEFAULT
    put(arr[RX], np.concatenate((qt, kp, kd)))
    ctx = get_context("spawn")
    out = ctx.Queue()
    procs = [ctx.Process(target=vla, args=(shm.name, a, out))]
    if a.load == "full":
        procs += [ctx.Process(target=bus, args=(shm.name, a.seconds + 120, out)),
                  ctx.Process(target=wbc, args=(shm.name, a.seconds + 120, stand, out))]
    for p in procs:
        p.start()
    res = {}
    for _ in procs:
        r = out.get()
        res[r[0]] = r[1:]
    for p in procs:
        p.join()
    del arr
    shm.close()
    shm.unlink()

    v = res["vla"][0]
    print(f"{a.load} load, {a.hz:g} Hz, {len(v)} VLA calls, {os.environ.get('VLA_HIP_STEPS', '4')} steps, "
          f"int8 DiT {os.environ.get('VLA_HIP_EXPERT_I8', '0')}, "
          f"FFN only {os.environ.get('VLA_HIP_GR00T_I8_FFN', '0')}")
    print(f"  vla: observation to action p50 {pct(v[:, 1], 50):.1f} p99 {pct(v[:, 1], 99):.1f} "
          f"max {v[:, 1].max():.1f} ms; engine p50 {pct(v[:, 2], 50):.1f} p99 {pct(v[:, 2], 99):.1f}; "
          f"render and state p50 {pct(v[:, 0], 50):.2f} p99 {pct(v[:, 0], 99):.2f}")
    if "wbc" in res:
        dec, exe, late, idx = res["wbc"]
        miss = int(np.sum(late + exe > 20.0))
        print(f"  wbc: {len(dec)} ticks, {miss} past 20 ms; decoder p50 {pct(dec, 50):.2f} p99.9 "
              f"{pct(dec, 99.9):.2f} max {dec.max():.2f} ms; wake-up late p99.9 {pct(late, 99.9):.2f} "
              f"max {late.max():.2f}; token index p50 {pct(idx[idx >= 0], 50):.0f} max {idx.max():.0f}")
    if "bus" in res:
        exe, late, con, nan = res["bus"]
        over = int(np.sum(late + exe > 1.0))
        print(f"  bus: {len(exe)} cycles, {over} past 1 ms; exec p50 {1e3 * pct(exe, 50):.0f} p99.9 "
              f"{1e3 * pct(exe, 99.9):.0f} max {1e3 * exe.max():.0f} us; wake-up late p99.9 "
              f"{1e3 * pct(late, 99.9):.0f} max {1e3 * late.max():.0f} us; contacts p50 "
              f"{pct(con, 50):.0f}; state finite: {not nan}")


if __name__ == "__main__":
    main()
