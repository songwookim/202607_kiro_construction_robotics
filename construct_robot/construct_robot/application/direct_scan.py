"""Direct 1G scan (no Hongik server): lift, joint move to the taught scan start, constant TCP-speed line
to the taught scan end while recording sensor profiles with the robot pose, lift.

Runs on a worker thread of the GUI host. Motions use the existing runtime calls
(run_sequence_cartesian_motion / run_sequence_named_pose), so STOP / EMERGENCY STOP cancel them as usual.
Never touches the welder.
"""

from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import threading

from geometry_msgs.msg import Pose
import yaml

from construct_robot.core.precision_sensing_inspection import pose_from_mapping
from construct_robot.core.precision_sensing_inspection import MAX_1G_SEAM_TILT_DEG
from construct_robot.core.scan_motion import (
    MAX_SCAN_ORIENTATION_CHANGE_DEG,
    SCAN_GROUP,
    ScanPose,
    build_scan_steps,
    check_scan_line,
    pose_move_step,
)
from construct_robot.io.teaching_yaml import load_initial_state_yaml
from construct_robot.io.scan_cloud import recorded_world_points


def load_scan_pose(path):
    group, names, positions, tcp = load_initial_state_yaml(path)
    if group != SCAN_GROUP:
        raise ValueError(f"{path}: scan poses must be right-arm poses (got {group})")
    if tcp is None:
        raise ValueError(f"{path}: no TCP pose; re-teach it")
    return ScanPose(tuple(names), tuple(positions), tcp)


class DirectScanController:
    def __init__(self, host, session_factory):
        self.host = host
        # (sensor, meta) -> session with start() (sensor recording, returns when ready) and stop() -> result dict.
        # Production: nodes.scan_record_process.RecordSession (a separate process: the busy GUI process loses frames / TF).
        self.session_factory = session_factory
        self._lock = threading.Lock()
        self._busy = False
        self._cancelled = threading.Event()

    @property
    def busy(self):
        return self._busy

    def cancel(self):
        self._cancelled.set()
        self.host.node.cancel_active_motion()

    def run(self, *, start_path, end_path, clearance_m, tcp_speed_m_s, velocity_scale, sensor,
            on_progress, on_finished, return_pass=False, extra_meta=None, max_tilt_deg=MAX_1G_SEAM_TILT_DEG,
            resolve_start_ik=False, cancel_requested=None, plate_joint_path=False):
        """Worker thread. sensor: ip, port, calib_file, gain, backup_dir (1. CONNECTION settings)."""
        with self._lock:
            if self._busy:
                raise RuntimeError("A direct scan is already running")
            self._busy = True
            self._cancelled.clear()
        node = self.host.node
        live = node.scanner_live
        post = self.host.post
        result = {"status": "ERROR", "message": "", "folder": None, "stats": {}}
        session = None
        try:
            def cancelled():
                return self._cancelled.is_set() or (cancel_requested is not None and cancel_requested())

            if cancelled():
                raise RuntimeError("scan canceled")
            start, end = load_scan_pose(start_path), load_scan_pose(end_path)
            length, tilt, change = check_scan_line(start, end, max_tilt_deg)
            if change > MAX_SCAN_ORIENTATION_CHANGE_DEG:
                post(on_progress, f"Note: scan end orientation differs by {change:.1f}° · "
                                  "the line keeps the scan start orientation")
            sensing = getattr(node, "precision_sensing_test", None)
            if sensing is not None and sensing.busy:
                raise RuntimeError("A Hongik scan owns the sensor")
            if live.streaming:                       # the sensor accepts one client: the recorder process takes it
                post(on_progress, "Stopping the RViz live view (the scan recorder takes the sensor)...")
                live.stop()
            current = node._path_start_tcp_pose(SCAN_GROUP)
            steps = build_scan_steps(current, start, end, clearance_m=clearance_m, tcp_speed_m_s=tcp_speed_m_s,
                                     velocity_scale=velocity_scale, return_pass=return_pass,
                                     max_tilt_deg=max_tilt_deg)
            if plate_joint_path:
                from construct_robot.core.plate_motion import (
                    PLATE_WRIST_JOINT, check_plate_joint_path, wrist_path_bounds,
                )

                if change > MAX_SCAN_ORIENTATION_CHANGE_DEG:
                    raise ValueError("평판 스캔 C/D는 같은 토치 자세에서 홈 방향으로만 교시하세요.")
                approach = next(s.step for s in steps if s.step["type"] == "named_pose")
                scanning = next(s.step for s in steps if s.record)
                for scan_step in steps:
                    scan_step.step["plate_joint_path"] = True
                names = approach["joint_names"]
                measured = node.latest_joint_positions
                if any(name not in measured for name in names):
                    raise ValueError("평판 스캔에 필요한 현재 오른팔 관절값이 없습니다.")
                current_joints = tuple(measured[name] for name in names)
                wrist = measured[PLATE_WRIST_JOINT]
                try:
                    check_plate_joint_path(names, (current_joints,))
                except ValueError as error:
                    raise ValueError(f"스캔 C 접근 전 · 현재 J5 {math.degrees(wrist):+.1f}° · {error}") from error
                approach.update(plate_ik_seed=approach["positions"], positions=current_joints)
                try:
                    approach["positions"] = node._closest_corrected_joint_target(approach, approach["tcp_pose"])
                except RuntimeError as error:
                    raise RuntimeError(f"스캔 C 접근 IK · {error}") from error
                approach["plate_scan_wrist_bounds"] = wrist_path_bounds(wrist)
                points = scanning["points"]
                sweep_joints = [approach["positions"]]
                for index in sorted({(len(points) - 1) * i // 4 for i in range(1, 5)} - {0}):
                    if cancelled():
                        raise RuntimeError("scan canceled")
                    seed = dict(approach, positions=sweep_joints[-1], plate_ik_seed=None)
                    try:
                        sweep_joints.append(node._closest_corrected_joint_target(seed, points[index]))
                    except RuntimeError as error:
                        percent = 100 * index / (len(points) - 1)
                        raise RuntimeError(f"스캔 C→D {percent:.0f}% 지점 IK · {error}") from error
                check_plate_joint_path(names, sweep_joints)
            meta = self._meta(start, end, length, tilt, change, tcp_speed_m_s, sensor)
            meta["passes"] = 2 if return_pass else 1
            meta.update(extra_meta or {})
            session = None
            for index, scan_step in enumerate(steps, 1):
                if cancelled():
                    raise RuntimeError("scan canceled")
                # One recording spans consecutive recorded lines (forward + return pass).
                last_record = scan_step.record and (index == len(steps) or not steps[index].record)
                if scan_step.record and session is None:
                    post(on_progress, f"[{index}/{len(steps)}] starting the scan recorder (laser ON)...")
                    session = self.session_factory(sensor, meta)
                    session.start()
                if cancelled():
                    raise RuntimeError("scan canceled")
                post(on_progress, f"[{index}/{len(steps)}] {scan_step.name}"
                                  + (f" · recording at {tcp_speed_m_s * 1000.0:.1f} mm/s over "
                                     f"{length * 1000.0:.0f} mm" if scan_step.record else "") + " (ROBOT MOVES)")
                ok = False
                try:
                    step = scan_step.step
                    runner = node.run_sequence_cartesian_motion if step["type"] == "motion" else node.run_sequence_named_pose
                    if resolve_start_ik and not plate_joint_path and step["type"] == "named_pose":
                        joints = node._closest_corrected_joint_target(step, step["tcp_pose"])
                        step = dict(step, positions=joints)
                    if cancelled():
                        raise RuntimeError("scan canceled")
                    ok, message = runner(step, True)
                finally:
                    if session is not None and (last_record or not ok):
                        post(on_progress, f"[{index}/{len(steps)}] saving the scan (sensor parameters restored)...")
                        recorded = session.stop()
                        result["stats"] = dict(recorded.get("stats") or {})
                        result["folder"] = recorded.get("folder")
                        result["sensor"] = recorded.get("sensor")
                        result["postprocess_s"] = recorded.get("postprocess_s", {})
                        if recorded.get("status") != "OK":
                            result["message"] = f"recorder: {recorded.get('message')}"
                        stopped = session
                        session = None
                    else:
                        stopped = None
                if not ok:
                    partial = " (partial data saved)" if result["folder"] else ""
                    raise RuntimeError(f"{scan_step.name}: {message}{partial}")
                if stopped is not None and result["folder"] is None:
                    raise RuntimeError(f"scan not recorded: {result['message'] or 'no frames'}")
            stats = result["stats"]
            result.update(status="OK", message=(
                f"Scan done · {stats.get('frames', 0)} frames, {stats.get('points', 0)} points, "
                f"TF failures {stats.get('tf_failures', 0)}, sensor drops "
                f"{((result.get('sensor') or {}).get('driver_stats') or {}).get('queue_drops', 0)}"))
        except Exception as error:
            result["message"] = str(error)
            if session is not None:                   # e.g. canceled between the forward and the return pass
                recorded = session.stop()
                result["folder"] = recorded.get("folder") or result["folder"]
                result["stats"] = dict(recorded.get("stats") or result["stats"])
        finally:
            with self._lock:
                self._busy = False
            if on_finished is not None:
                post(on_finished, result)
        return result

    @staticmethod
    def _meta(start, end, length, tilt, change, speed, sensor):
        def pose(p):
            return {"position_m": [p.tcp.position.x, p.tcp.position.y, p.tcp.position.z],
                    "orientation_xyzw": [p.tcp.orientation.x, p.tcp.orientation.y,
                                         p.tcp.orientation.z, p.tcp.orientation.w],
                    "joints_rad": dict(zip(p.joint_names, p.positions))}
        return {"scan_start_tcp": pose(start), "scan_end_tcp": pose(end),
                "line_length_m": length, "line_tilt_deg": tilt, "end_orientation_change_deg": change,
                "tcp_speed_m_s": speed, "line_orientation": "scan start orientation (constant)",
                "sensor": {k: sensor.get(k) for k in ("ip", "port", "calib_file", "gain")},
                "stamp_source": "sensor frame receive time (no latency correction)",
                "recorder": "separate process (construct_robot.nodes.scan_record_process)"}


def latest_scan_dir(root=None):
    from pathlib import Path
    from construct_robot.io.scan_paths import scan_results_root
    root = Path(root).expanduser() if root else scan_results_root()
    folders = sorted(p for p in root.glob("*_scan") if (p / "scan.npz").is_file())
    if not folders:
        raise ValueError(f"no recorded scan in {root}")
    return folders[-1]


ESTIMATORS = ("kiro", "hongik")       # first = default (KIRO groove estimator; Hongik's 1G estimate optional)


def check_scan_coverage(scan_dir):
    """Fast (~1 s) check that the recording passed both plate ends; (True, margins) or (False, operator reason)."""
    import numpy as np
    with np.load(Path(scan_dir).expanduser() / "scan.npz") as data:
        from construct_robot.application.kiro_estimate import is_bare_plate_scan, specimen_spec
        from construct_robot.core.groove_estimate import GrooveEstimateError, bare_plate_surface
        index, optical = data["points_frame_index"], data["T_world_optical"]
        points = recorded_world_points(data, index=index, poses=optical)
        surface = None
        if len(points) >= 3 and is_bare_plate_scan(scan_dir):
            try:
                surface = bare_plate_surface(points, index, optical, specimen_spec()[0])
            except GrooveEstimateError as error:
                return False, str(error)
        return check_recorded_scan_coverage(points, index, optical, data, plate_surface=surface)


def check_recorded_scan_coverage(points, index, optical, data, *, depth_mm=None, up=None, plate_surface=None):
    """Run the coverage check on arrays that the caller has already loaded."""
    from construct_robot.core.groove_estimate import GrooveEstimateError, check_scan_covers_ends, plate_up
    if len(points) < 3:
        return False, (f"유효 레이저 점 {len(points)}개 ({len(optical)}프레임) · "
                       "실시간 프로파일에서 시편에 레이저가 닿는지와 측정 거리를 확인하세요.")
    if up is None:
        up = plate_up(optical[:, :3, 2], points)
    if depth_mm is None:
        from construct_robot.application.kiro_estimate import specimen_spec
        depth_mm = specimen_spec()[0]["thickness_mm"]
    try:
        return True, check_scan_covers_ends(points, index, optical[:, :3, 3], depth_mm=depth_mm, up=up,
                                           plate_surface=plate_surface)
    except GrooveEstimateError as error:
        hint = _scan_range_hint(data, optical[:, :3, 2], up, depth_mm)
        return False, f"{error} · {hint}" if hint else str(error)


def _scan_range_hint(data, axes, normal, depth_mm):
    """Explain when the depth needed for the groove exceeds the valid optical range."""
    import numpy as np
    try:
        from vc3dz_driver.valid import Z_VALID_MM
    except ImportError:
        return ""
    if "z_mm" not in data:
        return ""
    z = data["z_mm"]
    returns = z[np.isfinite(z) & (z > 0)]
    normal_cosine = float(np.median(np.abs(axes @ normal)))
    if not len(returns) or normal_cosine < 0.1:
        return ""
    median_mm = float(np.median(returns))
    bottom_mm = median_mm + depth_mm / normal_cosine
    far_mm = Z_VALID_MM[1]
    if bottom_mm < far_mm:
        return ""
    return (f"센서 거리 중앙 {median_mm:.1f} mm · 홈 바닥 예상 {bottom_mm:.1f} mm가 유효 상한 {far_mm:.0f} mm를 넘습니다. "
            "실시간 프로파일에서 판 표면과 홈 바닥을 같이 읽는 거리로 C/D를 교시하세요.")


def run_estimate(estimator, scan_dir, *, calib_file=None, job=None, on_line=None, weld_direction=None,
                 allow_surface_band=False, check_coverage=False, post_weld_reference=None, cap_pass=None,
                 bevel_reference=None, bevel_direction=None, post_weld_opening=False):
    """The selected estimator in its own process; both return the same RESULT dict shape and write the same files."""
    if estimator == "hongik":
        return run_hongik_estimate(scan_dir, calib_file=calib_file, job=job, on_line=on_line, weld_direction=weld_direction)
    if estimator != "kiro":
        raise ValueError(f"unknown estimator {estimator!r}")
    cmd = ["-m", "construct_robot.nodes.kiro_scan_estimate", str(scan_dir)]
    if allow_surface_band:
        cmd += ["--cap-surface-band"]
    if check_coverage:
        cmd += ["--check-coverage"]
    if post_weld_reference is not None:
        cmd += ["--post-weld-reference", str(post_weld_reference)]
    if post_weld_opening:
        cmd += ["--post-weld-opening"]
    if bevel_reference is not None:
        cmd += ["--bevel-reference", str(bevel_reference)]
    if bevel_direction is not None:
        cmd += [f"--bevel-direction={bevel_direction}"]
    if cap_pass is not None:
        cmd += ["--cap-pass", str(cap_pass)]
    if calib_file:
        cmd += ["--calib", str(calib_file)]
    if weld_direction:
        cmd += ["--weld-direction", weld_direction if weld_direction in ("E->S", "S->E") else "E->S"]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1"} if check_coverage else None
    return _run_estimator_process(cmd, env, on_line, 600.0)


def run_hongik_estimate(scan_dir, *, calib_file=None, job=None, timeout_s=1800.0, on_line=None, weld_direction=None):
    """Hongik 1G estimate of one recorded scan in a separate process (Hongik's numpy / scipy environment).
    on_line(text): each progress line of the tool as it runs. Returns the tool's RESULT dict
    (status OK | REFUSED | ERROR, ends, passes start / goal, out_dir)."""
    import sys
    from construct_robot.nodes.hongik_scan_estimate import hongik_env
    cmd = [sys.executable, "-m", "construct_robot.nodes.hongik_scan_estimate", str(scan_dir)]
    if calib_file:
        cmd += ["--calib", str(calib_file)]
    if job:
        cmd += ["--job", str(job)]
    if weld_direction:
        cmd += ["--weld-direction", str(weld_direction)]
    return _run_estimator_process(cmd[1:], hongik_env(), on_line, timeout_s)


def _run_estimator_process(args, env, on_line, timeout_s):
    import json
    import subprocess
    import sys
    import threading
    cmd = [sys.executable] + list(args)
    process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    progress = []

    def read_progress():
        for line in process.stderr:
            line = line.rstrip()
            if not line or line.lstrip().startswith(("Warning", "warnings.", "a = np.", "b = np.")) or "RuntimeWarning" in line:
                continue
            progress.append(line)
            if on_line is not None:
                on_line(line)
    reader = threading.Thread(target=read_progress, daemon=True)
    reader.start()
    try:
        stdout, _ = process.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        process.kill()
        return {"status": "ERROR", "message": f"estimator timed out after {timeout_s:.0f} s"}
    reader.join(timeout=2.0)
    result = next((json.loads(line[7:]) for line in reversed(stdout.splitlines()) if line.startswith("RESULT ")), None)
    if result is None:
        return {"status": "ERROR", "message": "estimator gave no result: " + " | ".join(progress[-3:])}
    result["log"] = progress[-8:]
    return result


def estimate_summary(result):
    """Operator text: ends and every pass start / goal TCP position (World mm)."""
    def mm(values, scale=1.0):
        return "(" + ", ".join(f"{float(v) * scale:.1f}" for v in values) + ")"
    who = "KIRO estimate" if result.get("estimator") == "kiro" else "Hongik estimate"
    lines = [f"{who}: {result.get('status')}" + (f" · {result['message']}" if result.get("message") else "")]
    groove = result.get("groove") or {}
    if groove:
        lines.append(f"  groove: length {groove.get('length_mm', float('nan')):.1f} mm · root gap "
                     f"{groove.get('root_gap_mm', float('nan')):.2f} mm · depth {groove.get('depth_mm', float('nan')):.2f} mm · "
                     f"bevel {groove.get('bevel_deg_from_vertical', float('nan')):.1f} deg · {groove.get('sections')} sections")
    qc = result.get("qc") or []
    if qc:
        bad = [r for r in qc if r.get("ok") is False]
        lines.append("  specimen check: " + ("all within tolerance" if not bad else "OUT OF TOLERANCE " + ", ".join(
            f"{r['name']} {r['measured']:.2f} (design {r['design']:.1f} ± {r['tol']:.1f})" for r in bad)))
    for name, end in (result.get("ends") or {}).items():
        if not end:
            lines.append(f"  end {name}: not found")
            continue
        point = end.get("point_mm") or [v * 1000.0 for v in (end.get("point_m") or [])]
        sigma = end.get("sigma_mm", None if end.get("sigma_m") is None else end["sigma_m"] * 1000.0)
        lines.append(f"  end {name}: {mm(point)} mm · sigma {'unknown' if sigma is None else f'{sigma:.2f} mm'}"
                     f" · {'two-sided' if end.get('two_sided') else 'NOT identified (one-sided)'}")
    for row in result.get("passes") or []:
        if "aim_start_mm" in row:
            lines.append(f"  pass {row['pass']}: start wire tip {mm(row['aim_start_mm'])} → goal wire tip {mm(row['aim_goal_mm'])} mm World")
            continue
        lines.append(f"  pass {row.get('k')} ({row.get('role')}): start TCP {mm(row['start_World_m'], 1000.0)} → "
                     f"goal TCP {mm(row['goal_World_m'], 1000.0)} mm World")
    if result.get("out_dir"):
        lines.append(f"  files: {result['out_dir']} (kiro/pass_<k>.yaml = start / goal TCP poses)")
    return "\n".join(lines)


def estimate_poses(scan_dir):
    """Pass start / goal TCP poses of <scan_dir>/hongik_estimate/kiro/pass_<k>.yaml -> [(label, Pose)]."""
    from pathlib import Path
    import yaml
    from geometry_msgs.msg import Pose
    poses = []
    for path in sorted((Path(scan_dir).expanduser() / "hongik_estimate" / "kiro").glob("pass_[0-9]*.yaml")):
        if path.stem.endswith("_info"):
            continue
        doc = yaml.safe_load(path.read_text())
        for end in ("start", "goal"):
            values = doc[f"current_{end}"]
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(values["position_m"][a]) for a in "xyz")
            (pose.orientation.x, pose.orientation.y,
             pose.orientation.z, pose.orientation.w) = (float(values["orientation_xyzw"][a]) for a in "xyzw")
            poses.append((f"Pass {doc['pass']} {end}", pose))
    return poses


@dataclass(frozen=True)
class HongikPass:
    source: str
    sha256: str
    number: int
    start: object
    goal: object

    def require_unchanged(self):
        if hashlib.sha256(Path(self.source).read_bytes()).hexdigest() != self.sha256:
            raise ValueError("Pass file changed after loading; load it again before planning or execution")


def latest_pass_file(root=None):
    root = Path(root) if root else Path.home() / "hongik" / "runs"
    return next((str(p.resolve()) for p in sorted(root.glob("*/kiro/pass_1.yaml"), reverse=True)), "")


def load_pass_file(path):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    doc = yaml.safe_load(raw)
    if not isinstance(doc, dict) or doc.get("schema") != "xy_endpoint_review_v1":
        raise ValueError("Expected a Hongik xy_endpoint_review_v1 pass YAML")
    if doc.get("frame_id") != "World":
        raise ValueError("Pass motion requires World coordinates; no implicit frame conversion")
    number = int(doc.get("pass", 0))
    if number < 1:
        raise ValueError("Pass number must be positive")
    start, goal = [pose_from_mapping(doc.get(f"current_{end}"), pass_number=number,
                                    point=end.upper(), kind="tcp", frame="World") for end in ("start", "goal")]
    return HongikPass(str(path), hashlib.sha256(raw).hexdigest(), number, start, goal)


def _ros_pose(value):
    pose = Pose()
    pose.position.x, pose.position.y, pose.position.z = value.position
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = value.quaternion
    return pose


def pass_motion_steps(loaded, current, mode, *, velocity_scale, tcp_speed_m_s):
    """Preserve file endpoints and orientations; no correction, weave, offsets or welder rows."""
    if mode not in ("START", "GOAL", "START → GOAL"):
        raise ValueError("Select START, GOAL or START → GOAL")
    if not math.isfinite(tcp_speed_m_s) or not 0.0001 <= tcp_speed_m_s <= 0.5:
        raise ValueError("TCP speed must be 0.1..500 mm/s")
    if not math.isfinite(velocity_scale) or not 0 < velocity_scale <= 1:
        raise ValueError("Velocity scale must be greater than 0 and at most 1")
    start, goal = _ros_pose(loaded.start), _ros_pose(loaded.goal)
    target = goal if mode == "GOAL" else start
    steps = [pose_move_step(current, target, velocity_scale=velocity_scale,
                            label=f"Hongik P{loaded.number} original {mode.split(' → ')[0]}", keep_orientation=False)]
    if mode == "START → GOAL":
        line = pose_move_step(start, goal, velocity_scale=velocity_scale,
                              label=f"Hongik P{loaded.number} original START → GOAL", keep_orientation=False)
        line.update(tcp_speed_m_s=tcp_speed_m_s, linear_motion_profile=True)
        steps.append(line)
    # pose_move_step defaults to slot 1 for a single move. These rows must be
    # sequential: approach START completely before traversing START -> GOAL.
    for slot, step in enumerate(steps, 1):
        step["parallel_slot"] = slot
    return steps


# Scan set-up guide (operator 2026-11-05): the 1G scan that estimated well had the sensor 367 mm from the root along the
# optical axis, the groove 49 mm off the laser-line centre, the laser footprint 41 / 29 mm past the plate ends, and
# the scan orientation of the hand-eye fix (the fix holds for that orientation only; ~0.3 mm per degree otherwise).
SETUP_LIMITS = {"standoff_mm": (320.0, 420.0), "groove_x_mm": 60.0, "end_margin_mm": 20.0,
                "line_across_deg": 80.0, "axis_tilt_deg": 10.0, "orientation_change_deg": 2.0}
CALIBRATED_SCAN_QUAT = (0.6978633750328884, -0.6859488933081803, -0.12577107414659988, -0.1632251894316568)


def scan_setup_check(scan_dir, calibrated=True):
    """Geometry of a recorded scan against its KIRO estimate (estimate.json) and SETUP_LIMITS:
    {"values": {...}, "warnings": [operator text]}. calibrated=False skips the comparison with the 1G hand-eye
    scan orientation (3G scans)."""
    import json
    import numpy as np
    from pathlib import Path
    scan_dir = Path(scan_dir)
    est = json.loads((scan_dir / "hongik_estimate" / "estimate.json").read_text())
    data = np.load(scan_dir / "scan.npz")
    T, xs = data["T_world_optical"], data["x_mm"]
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    S, E = (np.asarray(est["ends"][k]["point_m"], float) for k in ("S", "E"))
    length = float((E - S) @ u)
    o = T[:, :3, 3]
    along = (o - S) @ u
    k = int(np.argmin(np.abs(along - length / 2)))                 # the frame over the middle of the seam
    R, ok = T[k][:3, :3], T[k][:3, 3]
    root = S + u * ((ok - S) @ u)
    po = R.T @ (root - ok)
    foot = []
    for Tk in T:
        s = ((S - Tk[:3, 3]) @ n) / (Tk[:3, 2] @ n)
        foot.append(float(((Tk[:3, 3] + s * Tk[:3, 2]) - S) @ u))
    meta = json.loads((scan_dir / "scan.json").read_text())
    q = np.asarray((meta.get("scan_start_tcp") or {}).get("orientation_xyzw", CALIBRATED_SCAN_QUAT), float)
    change = float(np.degrees(2 * np.arccos(min(1.0, abs(q @ np.asarray(CALIBRATED_SCAN_QUAT)) / np.linalg.norm(q)))))
    values = {"standoff_mm": po[2] * 1e3, "groove_x_mm": po[0] * 1e3,
              "margin_start_mm": -min(foot) * 1e3, "margin_end_mm": (max(foot) - length) * 1e3,
              "line_across_deg": float(np.degrees(np.arccos(min(1.0, abs(R[:, 0] @ u))))),
              "axis_tilt_deg": float(np.degrees(np.arccos(min(1.0, abs(R[:, 2] @ n))))),
              "orientation_change_deg": change, "valid_points": int(np.isfinite(xs[k]).sum())}
    L, warn = SETUP_LIMITS, []
    lo, hi = L["standoff_mm"]
    if not lo <= values["standoff_mm"] <= hi:
        warn.append(f"센서-루트 거리 {values['standoff_mm']:.0f} mm (권장 {lo:.0f}-{hi:.0f}): C/D 높이 조정")
    if abs(values["groove_x_mm"]) > L["groove_x_mm"]:
        warn.append(f"홈이 레이저 선 중심에서 {values['groove_x_mm']:+.0f} mm (권장 ±{L['groove_x_mm']:.0f}): C/D 옆으로 이동")
    for name, label in (("margin_start_mm", "시작"), ("margin_end_mm", "끝")):
        if values[name] < L["end_margin_mm"]:
            warn.append(f"레이저가 판 {label} 끝을 {values[name]:.0f} mm만 지남 (권장 ≥{L['end_margin_mm']:.0f}): C/D 연장")
    if values["line_across_deg"] < L["line_across_deg"]:
        warn.append(f"레이저 선이 이음선과 {values['line_across_deg']:.0f}° (권장 ≥{L['line_across_deg']:.0f}°, 직각)")
    if values["axis_tilt_deg"] > L["axis_tilt_deg"]:
        warn.append(f"센서가 판에서 {values['axis_tilt_deg']:.0f}° 기울어짐 (권장 ≤{L['axis_tilt_deg']:.0f}°)")
    if calibrated and values["orientation_change_deg"] > L["orientation_change_deg"]:
        warn.append(f"스캔 자세가 캘리브레이션 자세에서 {values['orientation_change_deg']:.1f}° 다름 "
                    "(1°당 약 0.3 mm 오차): 각도는 그대로 두고 위치만 옮겨 C/D 저장")
    return {"values": values, "warnings": warn}
