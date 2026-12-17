#!/usr/bin/env python3
"""Hand-eye calibration, driven from the Mac.

The Mac pairs D435 marker observations with robot poses from the NUC.
The camera pose in base_link is saved to ~/.hri/handeye.yaml.

    handeye.py plan                       print the poses, forward-kinematics checked
    handeye.py probe                      is the gripper marker visible right now?
    handeye.py run --execute --estop-confirmed
                                          move through the poses and capture

Nothing moves without BOTH flags. `--estop-confirmed` means a person is at the
E-stop right now; it is never implied by an earlier session.

The marker is ArUco DICT_4X4_50 id 9, stuck rigidly to the gripper. Where it sits
on the gripper does not matter, only that it never moves during the run.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import ur3e  # noqa: E402

TOOLS = Path(__file__).resolve().parent
OUT = Path.home() / ".hri" / "handeye.yaml"
MARKER_ID = 9
MARKER_MM = 80.0
MIN_PX = 45  # below this ArUco orientation is confidently wrong
MIN_SAMPLES = 8
MAX_SPREAD_MM = 10.0
SETTLE_S = 1.0  # s after arriving before the first frame (Mac camera)
WARMUP_FRAMES = 10  # dropped at the start of each capture (auto exposure)
SAMPLES_DUMP = Path("/tmp/hri-handeye-samples.json")
SPEED = ("4.0", "3.1416")  # joint acceleration, speed: full speed


def rotvec_to_matrix(rv: tuple[float, float, float]) -> np.ndarray:
    v = np.asarray(rv, float)
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx


def pose_to_matrix(pose: tuple[float, ...]) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rotvec_to_matrix(pose[3:6])  # type: ignore[arg-type]
    t[:3, 3] = pose[:3]
    return t


def pendant_to_base_link(t: np.ndarray) -> np.ndarray:
    """UR `base` to ROS `base_link`: a half turn about Z (see core/frames.py)."""
    rz = np.diag([-1.0, -1.0, 1.0, 1.0])
    return rz @ t


def _nearest_rotation(m: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r = u @ np.diag([1.0, 1.0, -1.0]) @ vt
    return r


def solve(
    samples: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, float, float]:
    """Camera pose in the base frame from (T_base_tool, T_cam_marker) pairs.

    The camera is fixed and the marker rides the tool, so for every sample
        T_base_tool * Y = X * T_cam_marker
    with X the camera in the base frame and Y the (constant) marker on the tool.
    Rotations first, as a linear least squares on the stacked equations; then
    translations. OpenCV's calibrateHandEye is not used: OpenCV 5 removed it.

    Returns (X, spread_mm, spread_deg). The spread is how much Y varies across
    the samples once X is applied. Y is physically constant, so that variation
    is the real residual.
    """
    eye = np.eye(3)
    rows = []
    for tb, tc in samples:
        rows.append(np.hstack([np.kron(eye, tb[:3, :3]), -np.kron(tc[:3, :3].T, eye)]))
    _, _, vt = np.linalg.svd(np.vstack(rows))
    v = vt[-1]
    y3, x3 = v[:9].reshape(3, 3, order="F"), v[9:].reshape(3, 3, order="F")
    scale = np.cbrt(np.linalg.det(y3))
    r_y, r_x = _nearest_rotation(y3 / scale), _nearest_rotation(x3 / scale)

    a = np.vstack([np.hstack([tb[:3, :3], -eye]) for tb, _ in samples])
    b = np.concatenate([r_x @ tc[:3, 3] - tb[:3, 3] for tb, tc in samples])
    t = np.linalg.lstsq(a, b, rcond=None)[0]
    x = np.eye(4)
    x[:3, :3], x[:3, 3] = r_x, t[3:]
    y = np.eye(4)
    y[:3, :3], y[:3, 3] = r_y, t[:3]

    mm, ang = sample_errors(samples, x)
    return x, float(max(mm)), float(max(ang))


def sample_errors(
    samples: list[tuple[np.ndarray, np.ndarray]], x: np.ndarray
) -> tuple[list[float], list[float]]:
    """Per sample: how far the marker sits from the mean position on the tool (mm)
    and how far its rotation is from the first sample's (degrees)."""
    offs = [np.linalg.inv(tb) @ x @ tc for tb, tc in samples]
    trans = np.array([o[:3, 3] for o in offs])
    mm = list(np.linalg.norm(trans - trans.mean(axis=0), axis=1) * 1000)
    ref = offs[0][:3, :3]
    ang = [
        math.degrees(
            math.acos(max(-1.0, min(1.0, (np.trace(ref.T @ o[:3, :3]) - 1) / 2)))
        )
        for o in offs
    ]
    return mm, ang


def _ssh(script: str, timeout: int = 60) -> str:
    # The NUC helper does not forward stdin.
    b64 = base64.b64encode(script.encode()).decode()
    cmd = f"echo {b64} | base64 -d > /tmp/kai_job.py; python3 /tmp/kai_job.py"
    res = subprocess.run(
        [str(TOOLS / "sshnuc"), cmd],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return res.stdout


def _json_line(text: str, what: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise SystemExit(
        f"{what}: no answer. Last output: {text.strip()[-200:] or 'nothing'} "
        "(is the Mac on the airobotics WiFi?)"
    )


READ_ROBOT = r"""
import socket, struct, json
s = socket.create_connection(("192.168.2.100", 30003), timeout=5)
def rd(k):
    b = b""
    while len(b) < k:
        c = s.recv(k - len(b))
        if not c: raise IOError("closed")
        b += c
    return b
n = struct.unpack(">i", rd(4))[0]; body = rd(n - 4)
print(json.dumps({"q": struct.unpack(">6d", body[248:296]), "tcp": struct.unpack(">6d", body[440:488])}))
"""

MOVE_ROBOT = r"""
import socket, struct, json, time, math, sys
target = __TARGET__
s30002 = socket.create_connection(("192.168.2.100", 30002), timeout=5)
s30002.sendall(("movej([%s], a=__A__, v=__V__)\n" % ", ".join("%.5f" % v for v in target)).encode())
s = socket.create_connection(("192.168.2.100", 30003), timeout=5)
def rd(k):
    b = b""
    while len(b) < k:
        c = s.recv(k - len(b))
        if not c: raise IOError("closed")
        b += c
    return b
t0 = time.time(); still = 0
while time.time() - t0 < 30:
    n = struct.unpack(">i", rd(4))[0]; body = rd(n - 4)
    q = struct.unpack(">6d", body[248:296])
    err = max(abs(a - b) for a, b in zip(q, target))
    still = still + 1 if err < math.radians(0.3) else 0
    if still >= 5:
        print(json.dumps({"ok": True, "q": q, "tcp": struct.unpack(">6d", body[440:488])})); sys.exit()
print(json.dumps({"ok": False}))
"""

def read_robot() -> tuple[tuple[float, ...], tuple[float, ...]]:
    d = _json_line(_ssh(READ_ROBOT, 30), "reading the robot")
    return tuple(d["q"]), tuple(d["tcp"])


def move_robot(q_deg: tuple[float, ...]) -> dict:
    target = [math.radians(v) for v in q_deg]
    script = (
        MOVE_ROBOT.replace("__TARGET__", repr(target))
        .replace("__A__", SPEED[0])
        .replace("__V__", SPEED[1])
    )
    return _json_line(_ssh(script, 60), "moving the robot")


# The D435 on this Mac, read through AVFoundation at 1280x720 with the factory
# intrinsics for that mode, the same as infra/tools/vision.py.
PROBE_MARKER = r"""
import json, time, numpy as np, cv2
ID, SIZE, MINPX = __ID__, __SIZE__, __MINPX__
cap = cv2.VideoCapture(__INDEX__, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
imgs = []
time.sleep(__SETTLE__)  # the arm rings after a full-speed stop
t0 = time.time()
while len(imgs) < 24 + __WARMUP__ and time.time() - t0 < 20:
    ok, f = cap.read()
    if ok and f.shape[1] == 1280:
        imgs.append(f)
cap.release()
imgs = imgs[__WARMUP__:]  # first frames: exposure still settling
if len(imgs) < 24:
    print(json.dumps({"ok": False, "why": "no camera frames"})); raise SystemExit
K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1]])
D = np.zeros(5)
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), cv2.aruco.DetectorParameters())
h = SIZE / 2.0
obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
poses, sides = [], []
for m in imgs[-20:]:
    img = m
    corners, ids, _ = det.detectMarkers(img)
    if ids is None or ID not in ids.flatten(): continue
    c = corners[int(np.where(ids.flatten() == ID)[0][0])][0].astype(float)
    ok, rv, tv = cv2.solvePnP(obj, c, K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok: continue
    R = cv2.Rodrigues(rv)[0]; T = np.eye(4); T[:3, :3] = R; T[:3, 3] = tv.reshape(3)
    poses.append(T); sides.append(float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)])))
if len(poses) < 12:
    print(json.dumps({"ok": False, "why": "marker seen in %d of 20 frames" % len(poses)})); raise SystemExit
def _mean_pose(ps):
    T = np.eye(4)
    u, _, vt = np.linalg.svd(np.mean([p[:3, :3] for p in ps], axis=0))
    T[:3, :3] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    T[:3, 3] = np.mean([p[:3, 3] for p in ps], axis=0)
    return T.tolist()


tr = np.array([p[:3, 3] for p in poses])
# Drift, not noise: single-marker depth noise averages out, an arm still moving does not.
half = len(tr) // 2
# Medians, so one flipped single-marker pose (IPPE ambiguity) is not "drift".
jitter = float(np.linalg.norm(np.median(tr[:half], 0) - np.median(tr[half:], 0)) * 1000)
noise = float(np.linalg.norm(tr - tr.mean(0), axis=1).std() * 1000)
side = float(np.mean(sides))
good = side >= MINPX and jitter < 2.5
print(json.dumps({"ok": good, "why": "" if good else "marker %.0f px, drift %.1f mm" % (side, jitter),
                  "side_px": side, "jitter_mm": jitter, "noise_mm": noise, "T": _mean_pose(poses)}))
"""


def mac_probe_script() -> str:
    return (
        PROBE_MARKER.replace("__ID__", str(MARKER_ID))
        .replace("__SETTLE__", str(SETTLE_S))
        .replace("__WARMUP__", str(WARMUP_FRAMES))
        .replace("__SIZE__", str(MARKER_MM / 1000))
        .replace("__MINPX__", str(MIN_PX))
        .replace("__INDEX__", os.environ.get("HRI_CAMERA_INDEX", "0"))
    )


def probe_marker() -> dict:
    script = mac_probe_script()
    res = subprocess.run([sys.executable, "-c", script], capture_output=True,
                         text=True, timeout=60, check=False)
    return _json_line(res.stdout + res.stderr, "probing the marker")


def safety_normal() -> bool:
    out = _ssh(
        (
            "import socket\ns=socket.create_connection(('192.168.2.100',29999),timeout=5)\n"
            "s.recv(200); s.sendall(b'safetystatus\\nis in remote control\\n')\n"
            "import time; time.sleep(0.5); print(s.recv(400).decode())\n"
        ),
        30,
    )
    return "NORMAL" in out and "true" in out


def poses(wrist: str | None) -> list[tuple[str, tuple[float, ...]]]:
    """The capture poses. With --wrist, each position keeps the arm exactly as
    in the default plan's 0-degree pose and only wrist 3 turns to the given
    angles: rotating about the tool axis leaves the tip in place, so the
    positions that saw the marker stay as they were."""
    default = ur3e.lookdown_poses()
    if not wrist:
        return default
    angles = sorted(float(v) for v in wrist.split(","))
    if any(abs(v) > 90 for v in angles):
        raise SystemExit("wrist angles must be within -90..90 degrees")
    base = {lbl.split("w")[0]: q for lbl, q in default if lbl.endswith("w0")}
    out = []
    for n, (pos, q) in enumerate(base.items()):
        for w in angles if n % 2 == 0 else angles[::-1]:
            out.append((f"{pos}w{w:g}", (*q[:5], w)))
    return out


def cmd_plan(args: argparse.Namespace) -> int:
    plan = poses(args.wrist)
    prev = ur3e.HOME_DEG
    print(
        f"{len(plan)} poses, tool pointing down, FK-checked. Pendant frame, +Y is the wall.\n"
    )
    for label, q in plan:
        bad = ur3e.violations(q) or ur3e.path_violations(prev, q)
        t = ur3e.tip(q)
        jump = max(abs(a - b) for a, b in zip(q, prev, strict=True))
        print(
            f"{label:8s} joints {[round(v) for v in q]}  tip x{t[0]:+.2f} y{t[1]:+.2f} "
            f"z{t[2]:.2f}  max joint move {jump:.0f} deg"
            + (f"  SKIPPED: {bad[0]}" if bad else "")
        )
        prev = q
    return 0


def cmd_probe() -> int:
    r = probe_marker()
    print(json.dumps({k: v for k, v in r.items() if k != "T"}))
    return 0 if r.get("ok") else 1


def cmd_run(args: argparse.Namespace) -> int:
    if not (args.execute and args.estop_confirmed):
        print(
            "refusing: this moves the real arm. Needs --execute AND --estop-confirmed."
        )
        return 2
    if not safety_normal():
        print("refusing: robot is not in Remote mode with safety NORMAL")
        return 2
    q0, _ = read_robot()
    here = tuple(math.degrees(v) for v in q0)
    if max(abs(a - b) for a, b in zip(here, ur3e.HOME_DEG, strict=True)) > 3:
        print(f"refusing: the arm is not at home ({[round(v) for v in here]}).")
        return 2
    samples: list[tuple[np.ndarray, np.ndarray]] = []
    labels: list[str] = []
    prev = ur3e.HOME_DEG
    for label, q in poses(args.wrist):
        if ur3e.violations(q) or ur3e.path_violations(prev, q):
            print(f"{label}: skipped, fails the limit check")
            continue
        res = move_robot(q)
        if not res.get("ok"):
            print(f"{label}: did not arrive, stopping")
            break
        prev = q
        if not safety_normal():
            print(f"{label}: safety status changed, stopping")
            break
        seen = probe_marker()
        if not seen.get("ok"):
            print(f"{label}: no usable marker ({seen.get('why')})")
            continue
        t_base_tool = pendant_to_base_link(pose_to_matrix(tuple(res["tcp"])))
        samples.append((t_base_tool, np.array(seen["T"])))
        labels.append(label)
        print(f"{label}: captured {len(samples)} ({seen['side_px']:.0f} px)")
    print("returning home")
    move_robot(ur3e.HOME_DEG)
    if len(samples) < args.min_samples:
        print(
            f"only {len(samples)} usable samples, need {args.min_samples}. Not solving."
        )
        return 1
    SAMPLES_DUMP.write_text(
        json.dumps(
            [
                {"label": lb, "tool": tb.tolist(), "marker": tc.tolist()}
                for lb, (tb, tc) in zip(labels, samples, strict=True)
            ]
        )
    )
    t, spread_mm, spread_deg = solve(samples)
    while spread_mm > MAX_SPREAD_MM and len(samples) > args.min_samples:
        mm, _ = sample_errors(samples, t)
        worst = int(np.argmax(mm))
        print(
            f"dropping {labels[worst]}: {mm[worst]:.1f} mm off (spread {spread_mm:.1f} mm)"
        )
        del samples[worst], labels[worst]
        t, spread_mm, spread_deg = solve(samples)
    print(f"camera in base_link (m): {t[0, 3]:+.3f} {t[1, 3]:+.3f} {t[2, 3]:+.3f}")
    print(
        f"spread: {spread_mm:.1f} mm, {spread_deg:.1f} deg over {len(samples)} samples"
    )
    if spread_mm > MAX_SPREAD_MM:
        print(f"spread above {MAX_SPREAD_MM} mm: NOT saved. Check the marker is rigid.")
        return 1
    import yaml

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        yaml.safe_dump(
            {
                "base_frame": "base_link",
                "samples": len(samples),
                "spread_mm": spread_mm,
                "matrix": [[float(v) for v in row] for row in t],
            },
            sort_keys=False,
        )
    )
    print(f"written {OUT}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--wrist", help="wrist-3 angles, e.g. -60,-45,-20,0,20")
    sub.add_parser("probe")
    r = sub.add_parser("run")
    r.add_argument("--execute", action="store_true")
    r.add_argument("--estop-confirmed", action="store_true")
    r.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    r.add_argument("--wrist", help="wrist-3 angles, e.g. -60,-45,-20,0,20")
    a = ap.parse_args()
    return {
        "plan": lambda: cmd_plan(a),
        "probe": lambda: cmd_probe(),
        "run": lambda: cmd_run(a),
    }[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
