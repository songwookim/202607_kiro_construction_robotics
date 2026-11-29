"""Automatic wire-tip (rotation) calibration on the scanned bevel top corner, and its application.

Flow (operator 2026-11-06):
  1. the bevel top corner at the weld-start end comes from the latest 1G scan (current hand-eye),
  2. per orientation (the 4-pass P1 attitude, then tool x / y tilts and a twist) the robot puts the modelled wire tip
     50 mm straight above the corner (Keyboard Teaching off), then switches Keyboard Teaching on,
  3. the operator jogs the wire onto the corner; the touch (Fastech DI0 rising edge) is the sample: the TCP is taken
     at the edge and Keyboard Teaching goes off, the robot lifts 50 mm and turns to the next orientation,
  4. the pivot solve gives the wire tip in the TCP frame (and the corner in World),
  5. applied together: the 1G hand-eye was fitted to wire-tip truths in one torch attitude (handeye_reference.yaml)
     with the old tip model, so its translation moves by R_att (new - old); the new tip becomes the active model.
     The corner seen by the scan (moved by the same shift) must agree with the touched corner.

3G (operator 2026-11-08): the same run on the bevel top corner at the weld-GOAL (upper) end of the latest 3G scan,
lifting along World +Y (toward the robot) instead of +Z, from the 3G torch posture. Since 2026-11-12 the 3G
orientations are random around the weld attitudes (core.tcp_calibration.random_pivot_plan). evaluate_and_apply_3g applies the
tip as above (the 1G hand-eye moves with it) and fits the 3G hand-eye (eoat_kiro_handeye_3g.yaml) to the touched
corner: the 3G scan keeps one orientation, so the corner difference in laser_link is its translation error.
"""

import copy
from datetime import datetime
from pathlib import Path
import threading
import time

import numpy as np
import yaml

from construct_robot.application import tcp_calibration
from construct_robot.io.scan_cloud import recorded_world_points
from construct_robot.core.tcp_calibration import (
    PIVOT_LIFT_M, handeye_shift_for_tip, pivot_calibration, pivot_rotation_plan, tip_vector,
)

MIN_PIVOT_SAMPLES = 5
MAX_PIVOT_RMS_M = 0.0008
# The URDF TCP (right_manipulator_ee_point) is not on the real torch axis: the wire tip measured from it is ~38 mm with a
# ~23 mm sideways part (pivots 2026-10-15 and 2026-11-06, wire stick-out 18 mm). The bounds only catch nonsense; the
# trust comes from the rms and the corner check (touched corner vs the scan corner of the I/J-fitted hand-eye).
TIP_LENGTH_RANGE_M = (0.010, 0.060)
MAX_HANDEYE_SHIFT_M = 0.040
MAX_CORNER_DISAGREEMENT_M = 0.002
SAFE_ABOVE_M = 0.100                      # approach height above the corner before coming down to 50 mm
WORLD_UP_1G = (0.0, 0.0, 1.0)
WORLD_UP_3G = (0.0, 1.0, 0.0)             # 3G: away from the standing plate = toward the robot
MAX_3G_HANDEYE_FIX_M = 0.015              # the 3G scan corner vs the touched corner: larger = wrong corner / moved
MAX_3G_TRUTH_DISAGREEMENT_M = 0.003       # I / J wire tips vs the 3G-fixed root ends, across the seam and normal
MAX_TURN_AWAY_M = 0.250
# H-beam 1G (operator 2026-11-22): the touched corner = top right (right-arm side) corner of the robot-side end tab of
# the 1G groove between the left H column and the middle beam. The torch turns toward the robot (World +Y), 150 mm
# from the corner, after 5 mm up off the tab top; the torch-axis limit stays measured from World +Z (the tab top).
HBEAM_1G_LIFT_DIR = (0.0, 1.0, 0.0)
HBEAM_1G_PLATE_UP = (0.0, 0.0, 1.0)
HBEAM_1G_TURN_AWAY_M = 0.150
HBEAM_1G_CLEAR = ((0.0, 0.0, 1.0), 0.005)
HBEAM_1G_ORIENTATIONS = 8                 # start + 7 random (one more than the specimen plan: any one may be skipped)
# 21:3x: the along-wire tip was weakly determined with 10..20 deg tilts (leave-one-out 21..30 mm): larger tilts
HBEAM_1G_TILT_DEG = (15.0, 25.0)
HBEAM_1G_MAX_FROM_UP_DEG = 45.0
# the touch scatter (robot accuracy / wire bend, ~2.5 mm on 11-22 with any tip model) is reported, not a failure,
# up to this rms (operator: consistent touches are not an error)
HBEAM_1G_MAX_RMS_M = 0.005
# 22:1x: while re-angling, the wire met the work 42 mm from the corner and that DI0 edge became a sample (rms 12.9 mm).
# A touch whose modelled tip is farther than this from the first touch's is ignored (Keyboard Teaching stays on), and
# a sample with a residual above HBEAM_1G_GROSS_M is dropped when that halves the rms.
HBEAM_1G_TOUCH_GUARD_M = 0.015
# 23:0x operator: the H-beam calibration moves may be faster - every move ends 50 mm or more from the work (the touch is
# by keyboard), touch-guarded; the specimen runs keep 0.15. The GUI velocity % still limits it.
HBEAM_1G_MAX_VELOCITY_SCALE = 0.30
HBEAM_1G_GROSS_M = 0.010


def reference_path():
    return tcp_calibration._teaching_dir() / "handeye_reference.yaml"


def load_reference():
    """{"tip_model_m": TCP-frame vector the 1G hand-eye fix assumed, "attitude_xyzw": torch attitude of its truths}."""
    doc = yaml.safe_load(reference_path().read_text())
    return {"tip_model_m": np.asarray(doc["tip_model_m"], float), "attitude_xyzw": np.asarray(doc["attitude_xyzw"], float),
            "doc": doc}


def _rebased_scan(scan_dir, calib_path=None):
    """(points, frame index, T_world_optical, calib used, R_world_laser) of a scan re-based to calib_path (default:
    the 1G hand-eye; a 3G scan: kiro_calib_path_3g())."""
    from construct_robot.core.scan_calib import calib_matrix, laser_rotation, rebase_optical, rebase_points, same_calib
    from construct_robot.io.scan_calib import default_calib_path, load_calib_pose, recorded_calib
    with np.load(Path(scan_dir) / "scan.npz") as data:
        index = np.asarray(data["points_frame_index"], int)
        T = np.asarray(data["T_world_optical"], float)
        points = np.asarray(recorded_world_points(data, index=index, poses=T), float)
    used = load_calib_pose(calib_path or default_calib_path())
    rec = recorded_calib(scan_dir)
    if rec is not None and not same_calib(rec, used):
        T_new = rebase_optical(T, calib_matrix(rec["xyz"], rec["rpy"]), calib_matrix(used["xyz"], used["rpy"]))
        points = rebase_points(points, index, T, T_new)
        T = T_new
    R_wl, _spread = laser_rotation(T, calib_matrix(used["xyz"], used["rpy"]))
    return points, index, T, used, R_wl


def scan_bevel_corner(scan_dir, weld_direction="E->S", calib_path=None, at="start", with_groove=False):
    """Bevel top corner (plate top x groove-opening edge x plate end) at the weld-start (at="start") or weld-goal
    (at="goal") end of a scan, World [m], with the scan's laser rotation and the calib used: (corner, R_world_laser,
    calib[, groove]). calib_path: the hand-eye to read the scan with (default the 1G one); with_groove: also the
    estimate_groove result of that reading (root ends corner1_S / corner1_E, u / w / n)."""
    from construct_robot.application.kiro_estimate import specimen_spec
    from construct_robot.core.groove_estimate import estimate_groove, plate_up
    from construct_robot.core.specimen_fit import specimen_features, specimen_frame
    if at not in ("start", "goal"):
        raise ValueError("at must be 'start' or 'goal'")
    points, index, T, used, R_wl = _rebased_scan(scan_dir, calib_path)
    spec, _tol, _job = specimen_spec()
    groove = estimate_groove(points, index, T[:, :3, 3], spec=spec, up=plate_up(T[:, :3, 2], points))
    features = specimen_features(points, index, specimen_frame(groove), search_mm=2.0)
    # S = the end scanned first; E->S welds from E (to S)
    start_is_e = weld_direction == "E->S"
    corner = features["end_end"] if start_is_e == (at == "start") else features["end_start"]
    if with_groove:
        return np.asarray(corner, float), R_wl, used, groove
    return np.asarray(corner, float), R_wl, used


class PivotRotationRun:
    """The guided run (worker thread). host: the GUI (node, _set_fastech_output_sync, _interruptible_wait,
    hicomm_client); keyboard(enable): blocking Keyboard Teaching switch."""

    POLL_S = 0.02

    def __init__(self, host):
        self.host = host
        self.cancelled = False
        self.waiting = None
        self._manual = threading.Event()

    def cancel(self):
        self.cancelled = True
        self._manual.set()
        self.host.node.cancel_active_motion()

    def sample(self):
        """Operator fallback (I key / button) while waiting: take the sample now (DI0 must be ON)."""
        if self.waiting is None:
            return False
        self._manual.set()
        return True

    def _check(self):
        # STOP NOW (sequence_stop_requested) also ends the run, e.g. while it waits for the touch
        if self.cancelled or getattr(self.host, "sequence_stop_requested", False):
            raise RuntimeError("회전 캘리브레이션 정지됨")

    def run(self, corner, start_quat, tip_model, velocity_scale, on_progress, keyboard, up=WORLD_UP_1G, plan=None,
            turn_away_m=None, clear=None, end_quat=None, touch_guard_m=None):
        """up: the lift direction away from the corner (1G World +Z; 3G World +Y, toward the robot). plan: the
        orientations (random_pivot_plan()["plan"], first = start attitude); None = the fixed pivot_rotation_plan.
        turn_away_m: turn to the next orientation this far from the corner along `up` (then straight in to the plan's
        50 mm) instead of on the way in - H-beam: away from the column / beam. clear: (direction, metres) moved
        first off the touched corner before every move along `up` (H-beam: 5 mm up, then toward the robot).
        end_quat: after the last touch, turn back to this orientation at the turn distance (H-beam: the 1G posture).
        touch_guard_m: a DI0 edge with the modelled tip farther than this from the first touch's is not a sample (the
        wire met the work elsewhere); Keyboard Teaching stays on for the real touch."""
        from construct_robot.core.scan_motion import pose_move_step
        from construct_robot.nodes.weld_runtime_node import FASTECH_TOUCH_OUTPUT_PORT
        host, node = self.host, self.host.node
        group = "right_manipulator"
        corner = np.asarray(corner, float)
        up = np.asarray(up, float) / np.linalg.norm(up)
        axis = "Z" if abs(up[2]) > 0.99 else "Y" if abs(up[1]) > 0.99 else "n"
        if plan is None:
            plan = pivot_rotation_plan(corner, start_quat, tip_model, up=up)
        start = node._current_tcp_pose(group)
        if start is None:
            raise RuntimeError("no measured TCP")

        def pose(position, quat):
            target = copy.deepcopy(start)
            target.position.x, target.position.y, target.position.z = (float(v) for v in position)
            target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w = (
                float(v) for v in quat)
            return target

        def move(target, label, **flags):
            step = pose_move_step(node._current_tcp_pose(group), target, velocity_scale=velocity_scale,
                                  label=label, keep_orientation=False)
            step.update(flags)
            done, text = node.run_sequence_cartesian_motion(step, True)
            self._check()
            return done, text

        def straight_up(height_m, label):
            high = copy.deepcopy(node._current_tcp_pose(group))
            high.position.x += up[0] * height_m
            high.position.y += up[1] * height_m
            high.position.z += up[2] * height_m
            done, text = move(high, label, touch_guard=False, allow_initial_touch_motion=True)
            if not done:
                raise RuntimeError(f"{label}: {text}")

        def leave(label):
            """Off the touched corner along `clear` first (H-beam: up off the end tab top), then along `up`."""
            if clear is None:
                return
            off = copy.deepcopy(node._current_tcp_pose(group))
            direction = np.asarray(clear[0], float) / np.linalg.norm(clear[0])
            off.position.x += direction[0] * float(clear[1])
            off.position.y += direction[1] * float(clear[1])
            off.position.z += direction[2] * float(clear[1])
            done, text = move(off, label, touch_guard=False, allow_initial_touch_motion=True)
            if not done:
                raise RuntimeError(f"{label}: {text}")

        away = PIVOT_LIFT_M if turn_away_m is None else float(turn_away_m)
        if not PIVOT_LIFT_M <= away <= MAX_TURN_AWAY_M:
            raise ValueError(f"turn distance {away * 1e3:.0f} mm: {PIVOT_LIFT_M * 1e3:.0f}..{MAX_TURN_AWAY_M * 1e3:.0f} mm")

        def touch():
            return node.node_touch_input_states.get("right")

        first_tip = []

        def touch_tip(tcp):
            q = (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w)
            return np.array([tcp.position.x, tcp.position.y, tcp.position.z]) + np.asarray(tip_vector(q, tip_model), float)

        def wait_touch(head):
            """Keyboard Teaching on until a fresh DI0 rising edge (or the I fallback with DI0 ON); the TCP at the edge."""
            if touch() is True:
                raise RuntimeError(f"{head}: DI0 is already ON 50 mm from the corner - check the touch sensor")
            self._manual.clear()
            keyboard(True)
            self.waiting = head
            on_progress(f"{head} · 키보드로 내려가 꼭짓점에 터치 (닿으면 자동으로 키보드 OFF)")
            try:
                previous = False                 # checked OFF before Keyboard Teaching went on
                while True:
                    self._check()
                    state = touch()
                    if state is None:
                        raise RuntimeError("Fastech DI0 상태를 알 수 없음 (Fastech 연결 확인)")
                    if state and (not previous or self._manual.is_set()):
                        tcp = copy.deepcopy(node._current_tcp_pose(group))
                        off = (float(np.linalg.norm(touch_tip(tcp) - first_tip[0]))
                               if touch_guard_m is not None and first_tip else 0.0)
                        if off <= (touch_guard_m or 0.0) or not first_tip:
                            break
                        on_progress(f"{head} · 터치 무시: 첫 터치 꼭짓점에서 {off * 1e3:.0f} mm - 떼었다가 같은 꼭짓점에 "
                                    "다시 터치")
                        self._manual.clear()
                    if self._manual.is_set() and not state:
                        on_progress(f"{head} · DI0 OFF: 아직 닿지 않음 - 꼭짓점에 터치")
                        self._manual.clear()
                    previous = state
                    time.sleep(self.POLL_S)
            finally:
                self.waiting = None
                keyboard(False)
            return tcp

        if getattr(host, "hicomm_client", None) is not None:
            host.hicomm_client.set_arc(False)
        keyboard(False)
        ok, message = host._set_fastech_output_sync(FASTECH_TOUCH_OUTPUT_PORT, True)
        if not ok:
            raise RuntimeError(f"cannot enable touch sensing (DO{FASTECH_TOUCH_OUTPUT_PORT}): {message}")
        samples, skipped, stopped = [], [], None

        def back_off(label):
            """Off the touched corner (clear, then along `up`) without raising: (done, text). A refused clear move
            falls back to the plain lift along `up`."""
            try:
                leave(f"{label} off the corner")
            except RuntimeError as error:
                if self.cancelled or getattr(host, "sequence_stop_requested", False):
                    raise
                on_progress(f"꼭짓점에서 위로 비키기 실패 ({error}) · +{axis}로만 물러남")
            try:
                straight_up(away, f"{label} lift")
            except RuntimeError as error:
                if self.cancelled or getattr(host, "sequence_stop_requested", False):
                    raise
                return False, str(error)
            return True, "ok"

        if not host._interruptible_wait(0.1):
            raise RuntimeError("회전 캘리브레이션 정지됨")
        on_progress(f"꼭짓점 ({', '.join(f'{v * 1e3:.1f}' for v in corner)}) mm에서 +{axis} 50 mm로 이동 (ROBOT MOVES)")
        # the start: the operator's wire is on (or near) the corner - off it first, then away along `up`
        approach = max(SAFE_ABOVE_M, away) - PIVOT_LIFT_M
        try:
            leave("pivot calibration off the corner")
        except RuntimeError as error:
            if self.cancelled or getattr(host, "sequence_stop_requested", False):
                raise
            on_progress(f"꼭짓점에서 위로 비키기 실패 ({error}) · +{axis}로만 물러남")
        now = node._current_tcp_pose(group)
        now_h = float(np.array([now.position.x, now.position.y, now.position.z]) @ up)
        safe = float(plan[0]["high"] @ up) + approach
        if now_h < safe:
            straight_up(safe - now_h, "pivot calibration rise")
        at_corner = False
        for index, target in enumerate(plan, 1):
            head = f"[{index}/{len(plan)}] {target['label']}"
            if at_corner:                            # after a touch: off the corner and away before turning
                on_progress(f"{head} · +{axis} {away * 1e3:.0f} mm 물러나 자세 회전 (ROBOT MOVES)")
                done, text = back_off("pivot calibration")
                if not done:                         # stuck at the corner: stop with the samples so far
                    stopped = f"{head}: 꼭짓점에서 물러나기 실패 ({text})"
                    break
                at_corner = False
            if index == 1:                           # over the corner in the start orientation, then in to 50 mm
                legs = ((target["high"] + up * approach, "pivot calibration over the corner"),
                        (target["high"], "pivot calibration down to 50 mm"))
            elif away > PIVOT_LIFT_M:                # turn far from the work, then straight in to 50 mm
                legs = ((target["high"] + up * (away - PIVOT_LIFT_M), "pivot calibration turn (away)"),
                        (target["high"], "pivot calibration in to 50 mm"))
            else:
                legs = ((target["high"], "pivot calibration turn"),)
            done, text = True, ""
            for position, label in legs:
                done, text = move(pose(position, target["quat"]), label, touch_guard=True)
                if not done:
                    break
            if not done:                             # IK / collision (torch cable): skip this orientation
                skipped.append(f"{target['label']}: {text}")
                on_progress(f"{head} · 건너뜀 ({text})")
                continue
            tcp = wait_touch(head)
            if not first_tip:
                first_tip.append(touch_tip(tcp))
            at_corner = True
            samples.append(((tcp.position.x, tcp.position.y, tcp.position.z),
                            (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w)))
            on_progress(f"{head} · 샘플 {len(samples)} 저장 (TCP {axis} "
                        f"{float(np.array([tcp.position.x, tcp.position.y, tcp.position.z]) @ up) * 1e3:.2f} mm)")
        self.waiting = None
        if at_corner:
            done, text = back_off("pivot calibration")
            if not done:
                stopped = stopped or f"마지막 물러나기 실패 ({text}) · 키보드로 빼세요"
            elif end_quat is not None:           # back to the start posture, still away from the work
                on_progress(f"끝 · +{axis} {away * 1e3:.0f} mm에서 시작 자세로 회전 (ROBOT MOVES)")
                end = corner + up * away - np.asarray(tip_vector(end_quat, tip_model), float)
                done, text = move(pose(end, end_quat), "pivot calibration back to the start posture", touch_guard=True)
                if not done:
                    skipped.append(f"시작 자세로 복귀 안 됨: {text}")
        # the touch output (DO0) stays ON: operator 2026-11-22 - never switch the touch sensing off here
        if stopped:
            skipped.append(f"중단: {stopped}")
        if len(samples) < MIN_PIVOT_SAMPLES:
            raise RuntimeError(f"샘플 {len(samples)}개 (최소 {MIN_PIVOT_SAMPLES}) · 건너뜀: {skipped}")
        tcp_calibration.clear_samples()
        for position, quat in samples:
            tcp_calibration.add_sample(position, quat, "automatic pivot calibration (DI0 edge)")
        result = pivot_calibration(samples)
        result.update(samples=samples, skipped=skipped, corner_scan_m=corner)
        return result


MAX_WELD_ATTITUDE_FROM_I_DEG = 30.0      # a posture farther from the taught I is from another setup: not a centre


def weld_attitudes_3g(start_quat):
    """[(label, quat)] torch attitudes the 3G welds used, as centres of the random pivot orientations: taught J and the
    weld_start of the newest root / fill / cap pass postures (within MAX_WELD_ATTITUDE_FROM_I_DEG of start_quat)."""
    from construct_robot.application import pass_postures, scan_four_pass
    from construct_robot.core.scan_reference import quat_matrix
    R0 = quat_matrix(start_quat)
    found = []
    taught_j = scan_four_pass.taught_3g_pose("weld_end")
    if taught_j is not None:
        found.append(("J", taught_j["quat"]))
    for name in pass_postures.POSTURE_NAMES_3G.values():
        try:
            posture = pass_postures.load_pass_posture("3G", name)
        except (OSError, ValueError):
            continue
        q = posture["orientations"].get("weld_start")
        if q is not None:
            found.append((f"{name} ({posture['source'].name})", q))
    keep = []
    for label, q in found:
        q = np.asarray(q, float) / np.linalg.norm(q)
        angle = np.degrees(np.arccos(np.clip((np.trace(R0.T @ quat_matrix(q)) - 1.0) / 2.0, -1.0, 1.0)))
        if angle <= MAX_WELD_ATTITUDE_FROM_I_DEG:
            keep.append((label, q))
    return keep


def evaluate_and_apply(result, R_world_laser, apply=True, now=None):
    """Quality gates, then: hand-eye translation shift + the new tip as the active model. Returns a report dict
    {"applied", "reasons", "tip_mm", "length_mm", "rms_mm", "shift_laser_mm", "corner_check_mm", ...}."""
    reference = load_reference()
    tip = np.asarray(result["tip_tcp_m"], float)
    shift_laser, shift_world = handeye_shift_for_tip(reference["tip_model_m"], tip, reference["attitude_xyzw"],
                                                    R_world_laser)
    corner_after = np.asarray(result["corner_scan_m"], float) + shift_world
    check = np.asarray(result["point_world_m"], float) - corner_after
    report = {"tip_mm": (tip * 1e3).tolist(), "length_mm": float(np.linalg.norm(tip) * 1e3),
              "rms_mm": result["rms_m"] * 1e3, "spread_deg": result["spread_deg"], "samples": len(result["samples"]),
              "skipped": result.get("skipped", []), "shift_laser_mm": (shift_laser * 1e3).tolist(),
              "corner_check_mm": (check * 1e3).tolist(), "reasons": []}
    reasons = report["reasons"]
    if result["rms_m"] > MAX_PIVOT_RMS_M:
        reasons.append(f"rms {result['rms_m'] * 1e3:.2f} mm > {MAX_PIVOT_RMS_M * 1e3:.1f} mm (터치가 일정하지 않음)")
    if not TIP_LENGTH_RANGE_M[0] <= np.linalg.norm(tip) <= TIP_LENGTH_RANGE_M[1]:
        reasons.append(f"와이어 길이 {np.linalg.norm(tip) * 1e3:.1f} mm 범위 밖")
    if np.linalg.norm(shift_laser) > MAX_HANDEYE_SHIFT_M:
        reasons.append(f"핸드아이 이동 {np.linalg.norm(shift_laser) * 1e3:.1f} mm > {MAX_HANDEYE_SHIFT_M * 1e3:.0f} mm")
    if np.linalg.norm(check) > MAX_CORNER_DISAGREEMENT_M:
        reasons.append(f"터치 꼭짓점 vs 스캔 꼭짓점 {np.linalg.norm(check) * 1e3:.1f} mm 차이 (스캔 후 시편이 움직였나?)")
    report["applied"] = bool(apply and not reasons)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    _write_side_report(stamp, tip, result, report)
    if not report["applied"]:
        return report
    _apply_tip_and_1g_shift(stamp, tip, shift_laser, check, result, reference)
    return report


def _write_side_report(stamp, tip, result, report, name="wire_tip_pivot.yaml"):
    side = tcp_calibration._teaching_dir() / name
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(yaml.safe_dump({"computed": stamp, "tip_tcp_m": tip.tolist(),
                                    "point_world_m": [float(v) for v in result["point_world_m"]],
                                    "report": report}, sort_keys=False, allow_unicode=True))


def _apply_tip_and_1g_shift(stamp, tip, shift_laser, check, result, reference):
    """The new tip as the active model, the 1G hand-eye shifted with it (its truths were taken with the old tip)."""
    from construct_robot.io.scan_calib import kiro_calib_path, load_calib_pose, write_handeye_calib
    history = tcp_calibration._teaching_dir() / "history"
    history.mkdir(parents=True, exist_ok=True)
    calib_path = kiro_calib_path()
    (history / f"eoat_kiro_handeye_before_pivot_{stamp}.yaml").write_text(calib_path.read_text())
    xyz_old = np.asarray(load_calib_pose(calib_path)["xyz"], float)
    xyz_new = xyz_old + shift_laser
    write_handeye_calib(calib_path, [float(v) for v in xyz_new], [
        f"KIRO wire-tip pivot calibration ({stamp}): translation shifted by {np.round(shift_laser * 1e3, 2).tolist()} mm "
        f"(laser_link) for the new wire tip {np.round(tip * 1e3, 2).tolist()} mm (TCP frame, rms {result['rms_m'] * 1e3:.2f} mm)",
        f"previous xyz {np.round(xyz_old, 6).tolist()} (backup scan_teaching/history/eoat_kiro_handeye_before_pivot_{stamp}.yaml)",
        ("touched bevel corner vs scan corner after the shift: " + (f"{np.round(check * 1e3, 2).tolist()} mm"
         if check is not None else "- (3G run: the corner fitted the 3G hand-eye; H-beam run: no scan corner)"))],
        calib_path)
    offset = tcp_calibration.offset_path()
    previous = tcp_calibration.load_offset_doc(offset) or {}
    stickout = previous.get("stickout_mm", previous.get("stickout_mm_at_calibration"))
    if offset.is_file():
        (history / f"wire_tip_offset_{stamp}.yaml").write_text(offset.read_text())
    offset.write_text(yaml.safe_dump({
        "format_version": 1, "frame": "right_manipulator_ee_point", "method": "automatic pivot on the bevel corner",
        "tip_tcp_m": tip.tolist(), "computed": stamp, "samples": len(result["samples"]), "rms_mm": result["rms_m"] * 1e3,
        "residuals_mm": [float(v) * 1e3 for v in result["residuals_m"]], "spread_deg": result["spread_deg"],
        "point_world_m": [float(v) for v in result["point_world_m"]],
        **({"stickout_mm_at_calibration": float(stickout), "stickout_mm": float(stickout),
            "wire_direction_tcp": previous.get("wire_direction_tcp", list(tcp_calibration.DEFAULT_WIRE_DIRECTION_TCP))}
           if stickout is not None else {}),
        "note": "active wire-tip model; the 1G hand-eye was shifted with it (handeye_reference.yaml)"}, sort_keys=False))
    doc = dict(reference["doc"])
    (history / f"handeye_reference_{stamp}.yaml").write_text(reference_path().read_text())
    doc.update(tip_model_m=tip.tolist(), updated=stamp,
               note=f"{doc.get('note', '')} · tip model updated by the pivot calibration {stamp}".strip(" ·"))
    reference_path().write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))


def groove_centre_ends(groove, default_gap_m=0.005):
    """{"S","E"}: the root-corner ends of an estimate_groove result moved across the seam (plate plane) by half the root
    gap toward the 90 deg face - the groove centre line, as kiro_estimate.to_groove_centre. The 3G I / J truths are
    taught there (operator 2026-11-08: the 04:00 I/J sat 2.2 mm bevel-side of the wall x backing corner)."""
    w = np.asarray(groove["w"], float)
    gap = float(groove.get("root_gap_mm") or default_gap_m * 1e3) * 1e-3
    toward_vertical = 1.0 if groove.get("bevel_side") == "left" else -1.0
    return {end: np.asarray(groove[f"corner1_{end}"], float) + w * (toward_vertical * gap / 2.0) for end in ("S", "E")}


def truth_check_3g(scan_ends_m, frame, truths_m):
    """I / J wire tips (truths_m {"S"/"E": World m}) vs the 3G root ends: {end: (along, across, normal) m}."""
    u, w, n = (np.asarray(frame[k], float) for k in ("u", "w", "n"))
    return {end: tuple(float(v) for v in (np.asarray(p, float) - np.asarray(scan_ends_m[end], float)) @ np.c_[u, w, n])
            for end, p in truths_m.items() if end in scan_ends_m}


def evaluate_and_apply_3g(result, R_world_laser_1g, R_world_laser_3g, base_3g, ends_3g_m=None, frame_3g=None,
                          truths_m=None, apply=True, now=None):
    """3G pivot on the goal-end bevel corner of a 3G scan (result["corner_scan_m"], read with the calib base_3g).
    Gates as evaluate_and_apply (rms, tip length, 1G shift) + the 3G fix size, and - when given - the I / J truths
    (truths_m {"S"/"E": wire tip World m} with the NEW tip) vs the root ends of that scan (ends_3g_m, seam frame_3g
    {"u","w","n"}) moved by the fix: across the seam and normal within MAX_3G_TRUTH_DISAGREEMENT_M (along: reported).
    Applies: tip + 1G hand-eye shift (as 1G), and writes eoat_kiro_handeye_3g.yaml = base_3g xyz + the laser fix."""
    reference = load_reference()
    tip = np.asarray(result["tip_tcp_m"], float)
    shift_laser, _shift_world = handeye_shift_for_tip(reference["tip_model_m"], tip, reference["attitude_xyzw"],
                                                     R_world_laser_1g)
    D = np.asarray(result["point_world_m"], float) - np.asarray(result["corner_scan_m"], float)
    fix_laser = np.asarray(R_world_laser_3g, float).T @ D
    report = {"tip_mm": (tip * 1e3).tolist(), "length_mm": float(np.linalg.norm(tip) * 1e3),
              "rms_mm": result["rms_m"] * 1e3, "spread_deg": result["spread_deg"], "samples": len(result["samples"]),
              "skipped": result.get("skipped", []), "shift_laser_mm": (shift_laser * 1e3).tolist(),
              "fix_3g_world_mm": (D * 1e3).tolist(), "fix_3g_laser_mm": (fix_laser * 1e3).tolist(), "reasons": []}
    if result.get("plan_info"):
        report["plan"] = result["plan_info"]
    reasons = report["reasons"]
    if result["rms_m"] > MAX_PIVOT_RMS_M:
        reasons.append(f"rms {result['rms_m'] * 1e3:.2f} mm > {MAX_PIVOT_RMS_M * 1e3:.1f} mm (터치가 일정하지 않음)")
    if not TIP_LENGTH_RANGE_M[0] <= np.linalg.norm(tip) <= TIP_LENGTH_RANGE_M[1]:
        reasons.append(f"와이어 길이 {np.linalg.norm(tip) * 1e3:.1f} mm 범위 밖")
    if np.linalg.norm(shift_laser) > MAX_HANDEYE_SHIFT_M:
        reasons.append(f"1G 핸드아이 이동 {np.linalg.norm(shift_laser) * 1e3:.1f} mm > {MAX_HANDEYE_SHIFT_M * 1e3:.0f} mm")
    if np.linalg.norm(D) > MAX_3G_HANDEYE_FIX_M:
        reasons.append(f"터치 꼭짓점 vs 3G 스캔 꼭짓점 {np.linalg.norm(D) * 1e3:.1f} mm > {MAX_3G_HANDEYE_FIX_M * 1e3:.0f} mm "
                       "(다른 꼭짓점을 찍었거나 스캔 후 시편이 움직임)")
    if truths_m and ends_3g_m is not None and frame_3g is not None:
        moved = {k: np.asarray(v, float) + D for k, v in ends_3g_m.items()}
        check = truth_check_3g(moved, frame_3g, truths_m)
        report["truth_check_mm"] = {k: [round(x * 1e3, 2) for x in v] for k, v in check.items()}
        for end, (_along, across, normal) in check.items():
            if max(abs(across), abs(normal)) > MAX_3G_TRUTH_DISAGREEMENT_M:
                reasons.append(f"{'I' if end == 'S' else 'J'} 정답 vs 보정 후 루트 끝 (가로 {across * 1e3:+.1f}, 법선 "
                               f"{normal * 1e3:+.1f} mm) > {MAX_3G_TRUTH_DISAGREEMENT_M * 1e3:.0f} mm")
    report["applied"] = bool(apply and not reasons)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    _write_side_report(stamp, tip, result, report, name="wire_tip_pivot_3g.yaml")
    if not report["applied"]:
        return report
    from construct_robot.io.scan_calib import KIRO_CALIB_NAME_3G, kiro_calib_path, write_handeye_calib
    out = kiro_calib_path().parent / KIRO_CALIB_NAME_3G
    history = tcp_calibration._teaching_dir() / "history"
    history.mkdir(parents=True, exist_ok=True)
    if out.is_file():
        (history / f"eoat_kiro_handeye_3g_before_pivot_{stamp}.yaml").write_text(out.read_text())
    # the 3G file first (its base may be the 1G file, which the tip apply below rewrites)
    xyz_3g = np.asarray(base_3g["xyz"], float) + fix_laser
    write_handeye_calib(base_3g["file"], [float(v) for v in xyz_3g], [
        f"KIRO 3G hand-eye ({stamp}): the 3G scan orientation's own translation, fitted to the touched bevel top corner "
        f"at the weld-goal end (pivot rms {result['rms_m'] * 1e3:.2f} mm): {np.round(fix_laser * 1e3, 2).tolist()} mm "
        f"(laser_link) = {np.round(D * 1e3, 2).tolist()} mm (World) on {Path(base_3g['file']).name} xyz "
        f"{np.round(base_3g['xyz'], 6).tolist()}",
        f"I/J truth check after the fix (along, across, normal mm): {report.get('truth_check_mm')}"], out)
    _apply_tip_and_1g_shift(stamp, tip, shift_laser, None, result, reference)
    return report


HBEAM_1G_REPORT = "wire_tip_pivot_hbeam_1g.yaml"


def evaluate_hbeam_1g(result, tip_model_old, now=None):
    """H-beam 1G pivot (no scan corner to check against): the quality gates and the report
    (scan_teaching/wire_tip_pivot_hbeam_1g.yaml). Nothing is applied here - apply_hbeam_1g does that on request.
    The old model's spread (each sample's modelled tip vs their mean) shows how far the old tip was off."""
    tip = np.asarray(result["tip_tcp_m"], float)
    old = np.asarray(tip_model_old, float)
    from construct_robot.core.scan_reference import quat_matrix
    old_tips = np.array([np.asarray(p, float) + quat_matrix(q) @ old for p, q in result["samples"]])
    runs = np.asarray(result.get("run_of_sample") or [0] * len(old_tips))
    old_spread = np.concatenate([np.linalg.norm(old_tips[runs == k] - old_tips[runs == k].mean(axis=0), axis=1)
                                 for k in sorted(set(runs.tolist()))])
    report = {"tip_mm": (tip * 1e3).tolist(), "length_mm": float(np.linalg.norm(tip) * 1e3),
              "tip_change_mm": ((tip - old) * 1e3).tolist() if old.shape == (3,) else None,
              "rms_mm": result["rms_m"] * 1e3, "residuals_mm": [float(v) * 1e3 for v in result["residuals_m"]],
              "old_model_rms_mm": float(np.sqrt(np.mean(old_spread ** 2)) * 1e3),
              "spread_deg": result["spread_deg"], "samples": len(result["samples"]),
              "skipped": result.get("skipped", []), "plan": result.get("plan_info"),
              "dropped_samples": result.get("dropped_samples", []),
              "stickout_mm": result.get("stickout_mm"), "pooled_runs": result.get("pooled_runs"),
              "tip_sigma_mm": result.get("tip_sigma_mm"),
              "corner_world_mm": [float(v) * 1e3 for v in result["point_world_m"]], "reasons": [], "applied": False}
    report["warnings"] = []
    if result["rms_m"] > HBEAM_1G_MAX_RMS_M:
        report["reasons"].append(f"rms {result['rms_m'] * 1e3:.2f} mm > {HBEAM_1G_MAX_RMS_M * 1e3:.0f} mm (다른 점을 찍음?)")
    elif result["rms_m"] > MAX_PIVOT_RMS_M:
        report["warnings"].append(f"rms {result['rms_m'] * 1e3:.2f} mm (로봇 정밀도 / 와이어 휨 수준)")
    if not TIP_LENGTH_RANGE_M[0] <= np.linalg.norm(tip) <= TIP_LENGTH_RANGE_M[1]:
        report["reasons"].append(f"와이어 길이 {np.linalg.norm(tip) * 1e3:.1f} mm 범위 밖")
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    report["computed"] = stamp
    side = tcp_calibration._teaching_dir() / HBEAM_1G_REPORT
    side.parent.mkdir(parents=True, exist_ok=True)
    if side.is_file():
        history = side.parent / "history"
        history.mkdir(parents=True, exist_ok=True)
        (history / f"wire_tip_pivot_hbeam_1g_{stamp}_previous.yaml").write_text(side.read_text())
    side.write_text(yaml.safe_dump({
        "computed": stamp, "tip_tcp_m": tip.tolist(), "point_world_m": [float(v) for v in result["point_world_m"]],
        "samples": [{"position_m": [float(v) for v in p], "orientation_xyzw": [float(v) for v in q]}
                    for p, q in result["samples"]],
        "report": report}, sort_keys=False, allow_unicode=True))
    return report


def apply_hbeam_1g(now=None):
    """Operator request after a passing H-beam run: the H-beam tip becomes the active wire-tip model (TCP frame of the
    running robot model, at the current stick-out). The 1G specimen hand-eye is NOT moved: the H-beam runs on the
    hongik_v5 model whose right_manipulator_ee_point is 129 mm from the v4 one the hand-eye truths were taken with,
    so the specimen shift rule (R_att (new - old)) would mix the two frames. Returns the report."""
    side = tcp_calibration._teaching_dir() / HBEAM_1G_REPORT
    doc = yaml.safe_load(side.read_text()) if side.is_file() else None
    if not doc:
        raise ValueError("H형강 1G 회전 캘리브레이션 결과 없음")
    report = doc["report"]
    if report.get("reasons"):
        raise ValueError("게이트 불통과 결과는 적용하지 않음: " + " / ".join(report["reasons"]))
    if report.get("applied"):
        raise ValueError(f"{report['computed']} 결과는 이미 적용됨")
    tip = np.asarray(doc["tip_tcp_m"], float)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    history = tcp_calibration._teaching_dir() / "history"
    history.mkdir(parents=True, exist_ok=True)
    offset = tcp_calibration.offset_path()
    previous = tcp_calibration.load_offset_doc(offset) or {}
    if offset.is_file():
        (history / f"wire_tip_offset_{stamp}.yaml").write_text(offset.read_text())
    stickout = previous.get("stickout_mm", previous.get("stickout_mm_at_calibration"))
    offset.write_text(yaml.safe_dump({
        "format_version": 1, "frame": "right_manipulator_ee_point", "method": "H-beam 1G pivot on the end-tab corner",
        "tip_tcp_m": tip.tolist(), "computed": report["computed"], "applied": stamp, "samples": report["samples"],
        "rms_mm": report["rms_mm"], "residuals_mm": report["residuals_mm"], "spread_deg": report["spread_deg"],
        "point_world_m": doc["point_world_m"],
        **({"stickout_mm_at_calibration": float(stickout), "stickout_mm": float(stickout),
            "wire_direction_tcp": previous.get("wire_direction_tcp", list(tcp_calibration.DEFAULT_WIRE_DIRECTION_TCP))}
           if stickout is not None else {}),
        "note": ("active wire-tip model from the H-beam 1G pivot (hongik_v5 ee_point); the 1G specimen hand-eye was "
                 f"not moved (previous model: scan_teaching/history/wire_tip_offset_{stamp}.yaml)")}, sort_keys=False))
    report.update(applied=True, applied_at=stamp, shift_laser_mm=None)
    side.write_text(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
    return report


# ---- IK pre-check of a pivot plan (operator 2026-11-22: no refused / flipped move during the run) ------------------
# The run's Cartesian legs are refused by the path-fidelity check when the IK branch changes (wrist flip). Before any
# motion every orientation is followed in run order through MoveIt IK, each pose seeded with the previous solution;
# a failed IK or a joint step above IK_MAX_STEP_DEG drops that orientation (the run then never tries it).
# 22:3x: the H-beam 1G posture sits near the wrist singularity (joint 5 about -14 deg): a 3 deg turn step can move
# joint 4 / 6 by 30-50 deg continuously. Finer turn steps and a 60 deg limit keep that; a branch change is 90-180 deg.
IK_MAX_STEP_DEG = 60.0
IK_TURN_STEPS = 8
IK_LINE_STEPS = 2
# poses whose modelled wire tip is this close to the corner are solved without collision checking (the wire meets the
# H-beam there); all others must be collision-free (2026-11-22 21:1x: link4 vs the torch cable model refused every move)
IK_CONTACT_ZONE_M = 0.010


def _slerp(q0, q1, t):
    q0 = np.asarray(q0, float) / np.linalg.norm(q0)
    q1 = np.asarray(q1, float) / np.linalg.norm(q1)
    dot = float(q0 @ q1)
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - t) * theta) * q0 + np.sin(t * theta) * q1) / np.sin(theta)
    return q / np.linalg.norm(q)


def pivot_leg_poses(prev_quat, quat, corner, tip_model, up, away_m, clear=None, first=False):
    """[(position, quat)] TCP poses one orientation passes through in the run, from the previous touch (prev_quat at the
    corner): off the corner (clear), away along `up`, the turn there in steps, straight in to 50 mm, the touch at the
    corner and off / away again. first: the start orientation (no turn; over the corner, then in)."""
    from construct_robot.core.tcp_calibration import tip_vector
    corner = np.asarray(corner, float)
    up = np.asarray(up, float) / np.linalg.norm(up)
    away_m = max(float(away_m), SAFE_ABOVE_M) if first else float(away_m)

    def tcp(tip_at, q):
        return (tip_at - tip_vector(q, tip_model), np.asarray(q, float))

    def line(a, b, q, steps=IK_LINE_STEPS):
        return [tcp(a + (b - a) * (i / steps), q) for i in range(1, steps + 1)]

    off = corner + (np.asarray(clear[0], float) / np.linalg.norm(clear[0]) * float(clear[1]) if clear else 0.0)
    far = corner + up * away_m
    near = corner + up * PIVOT_LIFT_M
    poses = [tcp(corner, prev_quat)]
    poses += line(corner, off, prev_quat, 1) if clear else []
    poses += line(off, off + up * away_m, prev_quat)
    poses += [tcp(off + up * away_m, _slerp(prev_quat, quat, i / IK_TURN_STEPS)) for i in range(1, IK_TURN_STEPS + 1)]
    poses += line(off + up * away_m, far, quat, 1)
    poses += line(far, near, quat)
    poses += line(near, corner, quat, 2)
    poses += line(corner, off, quat, 1) if clear else []
    poses += line(off, off + up * away_m, quat)
    return poses


def ik_path_ok(poses, solve, seed, max_step_deg=IK_MAX_STEP_DEG, corner=None, tip_model=None):
    """solve(position, quat, seed, collisions) -> joints, None or a reason string. (ok, reason, last joints). With
    corner / tip_model, poses with the modelled tip within IK_CONTACT_ZONE_M of the corner are solved with
    collisions=False (the solver then checks that only the wire meets the work)."""
    from construct_robot.core.tcp_calibration import tip_vector
    q_prev = np.asarray(seed, float)
    limit = np.radians(float(max_step_deg))
    for index, (position, quat) in enumerate(poses):
        collisions = True
        if corner is not None:
            tip = np.asarray(position, float) + tip_vector(quat, tip_model)
            collisions = float(np.linalg.norm(tip - np.asarray(corner, float))) > IK_CONTACT_ZONE_M
        q = solve(position, quat, q_prev, collisions)
        if isinstance(q, str):
            return False, f"{q} (포즈 {index + 1}/{len(poses)})", None
        if q is None:
            return False, f"IK 없음{' (충돌 포함)' if collisions else ''} (포즈 {index + 1}/{len(poses)})", None
        q = np.asarray(q, float)
        jump = np.abs(q - q_prev)
        if jump.max() > limit:
            return False, (f"관절 {int(jump.argmax()) + 1} {np.degrees(jump.max()):.0f}° 점프 (포즈 {index + 1}/"
                           f"{len(poses)}): 손목 뒤집힘"), None
        q_prev = q
    return True, "ok", q_prev


def ik_feasible_plan(plan, corner, tip_model, up, away_m, clear, solve, start_joints, current_quat=None):
    """The plan's orientations that pass the IK pre-check, followed in run order (a dropped one is skipped: the next is
    checked from the last kept one). current_quat: the torch now, when the plan's start orientation differs (the
    run turns to it away from the corner). Returns (kept plan, [(label, reason)] dropped)."""
    kept, dropped = [], []
    prev_quat = np.asarray(plan[0]["quat"] if current_quat is None else current_quat, float)
    q = np.asarray(start_joints, float)
    for index, target in enumerate(plan):
        poses = pivot_leg_poses(prev_quat, target["quat"], corner, tip_model, up, away_m, clear, first=index == 0)
        ok, reason, q_end = ik_path_ok(poses, solve, q, corner=corner, tip_model=tip_model)
        if not ok:
            dropped.append((target["label"], reason))
            if index == 0:                      # the start orientation itself: nothing to build on
                return [], dropped
            continue
        kept.append(target)
        prev_quat, q = np.asarray(target["quat"], float), q_end
    return kept, dropped


def drop_gross_outliers(result, gross_m=HBEAM_1G_GROSS_M, min_samples=MIN_PIVOT_SAMPLES):
    """Pivot result without samples that touched elsewhere: while the worst residual is above gross_m, drop the sample
    whose removal gives the smallest rms - only when that at least halves the rms and min_samples remain. Adds
    "dropped_samples": [(1-based index, residual mm)]."""
    samples = list(result["samples"])
    index = list(range(1, len(samples) + 1))
    current, dropped = result, []
    while max(current["residuals_m"]) > gross_m and len(samples) - 1 >= min_samples:
        trials = []
        for i in range(len(samples)):
            try:
                trials.append((pivot_calibration(samples[:i] + samples[i + 1:]), i))
            except ValueError:
                continue
        if not trials:
            break
        best, i = min(trials, key=lambda t: t[0]["rms_m"])
        if best["rms_m"] > 0.5 * current["rms_m"]:
            break
        dropped.append((index[i], float(current["residuals_m"][i]) * 1e3))
        del samples[i], index[i]
        current = best
    out = dict(result)
    out.update(current)
    out["samples"] = samples
    out["dropped_samples"] = dropped
    return out


# ---- pooling H-beam runs (operator 2026-11-22 23:2x: one run of 7 touches leaves the tip +-4 mm along the wire; the
# keyboard rotation about it drifted). Runs on different corners share the tip: one least squares with the tip and one
# corner per run. Only runs of the same wire (stick-out, when recorded) within HBEAM_POOL_HOURS.
HBEAM_POOL_HOURS = 12.0
MIN_RUN_SAMPLES = 4


def hbeam_runs_for_pool(stickout_mm=None, now=None, hours=HBEAM_POOL_HOURS):
    """[{"computed", "samples"}] distinct runs (oldest first) from the H-beam report and its history: a report whose
    samples were all seen before (a pooled or re-evaluated report) adds nothing."""
    base = tcp_calibration._teaching_dir()
    files = sorted((base / "history").glob("wire_tip_pivot_hbeam_1g_*_previous.yaml")) + [base / HBEAM_1G_REPORT]
    now = now or datetime.now()
    seen, runs = set(), []
    for path in files:
        if not path.is_file():
            continue
        doc = yaml.safe_load(path.read_text()) or {}
        report = doc.get("report") or {}
        samples = [(np.asarray(s["position_m"], float), np.asarray(s["orientation_xyzw"], float))
                   for s in doc.get("samples") or []]
        fresh = [s for s in samples if tuple(np.round(s[0], 6)) not in seen]
        seen.update(tuple(np.round(s[0], 6)) for s in samples)
        try:
            computed = datetime.strptime(str(report.get("computed") or doc.get("computed")), "%Y%m%d-%H%M%S")
        except ValueError:
            continue
        recorded = report.get("stickout_mm")
        if (len(fresh) < MIN_RUN_SAMPLES or (now - computed).total_seconds() > hours * 3600.0
                or (stickout_mm is not None and recorded is not None and abs(float(recorded) - stickout_mm) > 0.05)):
            continue
        runs.append({"computed": computed.strftime("%Y%m%d-%H%M%S"), "samples": fresh})
    return runs


def pooled_pivot(runs, gross_m=HBEAM_1G_GROSS_M):
    """One wire tip, one corner per run. Each run first loses its gross outliers (drop_gross_outliers); then a joint
    sample above gross_m is dropped while that halves the rms. Returns a pivot result for evaluate_hbeam_1g plus
    "points_world_m", "run_of_sample", "tip_sigma_mm", "pooled_runs"."""
    from construct_robot.core.scan_reference import quat_matrix
    cleaned, dropped = [], []
    for k, run in enumerate(runs):
        samples = run["samples"]
        try:
            single = drop_gross_outliers(dict(pivot_calibration(samples), samples=samples), gross_m)
            samples = single["samples"]
            dropped += [f"run {run['computed']} #{i} ({r:.0f} mm)" for i, r in single["dropped_samples"]]
        except ValueError:
            pass
        cleaned.append(samples)

    def solve(sets):
        rows, rhs, owner = [], [], []
        for k, samples in enumerate(sets):
            for p, q in samples:
                A = np.zeros((3, 3 + 3 * len(sets)))
                A[:, :3] = quat_matrix(q)
                A[:, 3 + 3 * k:6 + 3 * k] = -np.eye(3)
                rows.append(A)
                rhs.append(-np.asarray(p, float))
                owner.append(k)
        A, b = np.vstack(rows), np.hstack(rhs)
        x = np.linalg.lstsq(A, b, rcond=None)[0]
        res = np.linalg.norm((A @ x - b).reshape(-1, 3), axis=1)
        dof = max(1, A.shape[0] - A.shape[1])
        sigma = np.sqrt(np.diag(np.linalg.pinv(A.T @ A) * float(((A @ x - b) ** 2).sum()) / dof)[:3])
        return x, res, owner, sigma

    x, res, owner, sigma = solve(cleaned)
    while res.max() > gross_m and sum(len(s) for s in cleaned) - 1 >= MIN_PIVOT_SAMPLES:
        worst = int(res.argmax())
        k = owner[worst]
        i = worst - owner.index(k)
        trial = [list(s) for s in cleaned]
        del trial[k][i]
        x2, res2, owner2, sigma2 = solve(trial)
        if np.sqrt(np.mean(res2 ** 2)) > 0.5 * np.sqrt(np.mean(res ** 2)):
            break
        dropped.append(f"run {runs[k]['computed']} ({res[worst] * 1e3:.0f} mm)")
        cleaned, x, res, owner, sigma = trial, x2, res2, owner2, sigma2
    samples = [s for run in cleaned for s in run]
    Rs = [quat_matrix(q) for _p, q in samples]
    spread = max(float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))) for a in Rs for b in Rs)
    points = [x[3 + 3 * k:6 + 3 * k] for k in range(len(cleaned))]
    return {"tip_tcp_m": x[:3], "point_world_m": points[-1], "points_world_m": [p.tolist() for p in points],
            "residuals_m": res, "rms_m": float(np.sqrt(np.mean(res ** 2))), "spread_deg": spread, "samples": samples,
            "run_of_sample": owner, "tip_sigma_mm": (sigma * 1e3).tolist(), "skipped": [],
            "dropped_samples": dropped, "pooled_runs": [r["computed"] for r in runs]}
