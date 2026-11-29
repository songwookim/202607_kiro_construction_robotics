"""One bounded 3G approach recovery, before ANY arc attempt in the scenario.

This changes the approach route only. It never changes a weld target, clears a
STOP, arms welder outputs, or retries an interrupted weld.
"""

import copy
import math
import threading
import time

from construct_robot.application.multipass_3g_steps import retreat_target
from construct_robot.application.scan_start_touch import (
    fresh_touch_state, guarded_move, search_up, touch_ready_error,
)
from construct_robot.core.cartesian_path_common import pose_is_valid
from construct_robot.io.hicomm_welder import BIT_ARC, BIT_FORWARD, BIT_REVERSE
from construct_robot.io.scan_cycle_log import record_cycle_event

RECOVERABLE_STAGES = ("weld_wait", "start_wait", "start_safe")
RETREAT_M = 0.010
RETREAT_SPEED_M_S = 0.010
REAPPROACH_SPEED_M_S = 0.005


def eligible(host, step, message, used, arc_attempted):
    scenario = step.get("weld_scenario_id")
    return bool(
        getattr(host, "welding_position", None) == "3G"
        and scenario and scenario not in used and scenario not in arc_attempted and None not in arc_attempted
        and step.get("weld_scenario_stage") in RECOVERABLE_STAGES
        and step.get("type") in ("named_pose", "motion")
        and step.get("planning_group") == "right_manipulator"
        and not step.get("start_touch_probe")
        and not step.get("plate_groove_entry")
        and not step.get("hbeam_scan_entry")
        and "stopped by Fastech DI0" in str(message)
        and not host.sequence_stop_requested
    )


def readiness_error(host):
    if host.sequence_stop_requested:
        return "operator STOP"
    if not host.execution_allowed or not host.robot_connected.get("right"):
        return "robot execution unavailable"
    error = touch_ready_error(host)
    if error:
        return error
    status = host.hicomm_client.latest_status()
    try:
        age = time.monotonic() - float(status["timestamp_monotonic"])
        current = float(status["feedback_current_a"])
        feed = float(status["wire_feed_m_min"])
    except (KeyError, TypeError, ValueError):
        return "welder feedback incomplete"
    if not (0 <= age <= 1.0 and math.isfinite(current) and current == 0
            and math.isfinite(feed) and feed == 0):
        return "welder feedback stale, invalid or active"
    if status.get("output_state_name") != "idle":
        return "welder output idle not confirmed"
    if any(status.get(k) not in (False, 0) for k in ("welder_error", "db_unavailable", "torch_collision")):
        return "welder/collision fault or unknown fault status"
    if host.hicomm_client.snapshot().command & (BIT_ARC | BIT_FORWARD | BIT_REVERSE):
        return "ARC or wire-feed command is still active"
    received = getattr(host.node, "fastech_touch_input_at", None)
    if (received is None or not 0 <= time.monotonic() - received <= 1.0 or
            host.node.node_touch_input_states.get("right") not in (True, False)):
        return "touch input unavailable or stale"
    return None


def recover_approach(host, steps, step, message, used, arc_attempted):
    """None if ineligible; otherwise (success, message) for this single attempt.

    Called by the sole worker in a failed approach slot, before normal failure
    cleanup. Parallel slots, preview and fake-arc runs are excluded by caller.
    """
    if not eligible(host, step, message, used, arc_attempted):
        return None
    scenario = step["weld_scenario_id"]
    used.add(scenario)  # One attempt per scenario, even if its checks fail.
    node = host.node

    def event(stage, **values):
        if not record_cycle_event(host, "prearc_recovery", scenario=scenario, stage=stage,
                                  failed_stage=step["weld_scenario_stage"], **values):
            raise RuntimeError("recovery event could not be recorded")
        host.post(host.log, f"3G APPROACH RECOVERY · {stage} · {values}")

    def require_ready():
        error = readiness_error(host)
        if error:
            raise RuntimeError(error)

    def current_pose():
        current = node._current_tcp_pose("right_manipulator")
        if not pose_is_valid(current):
            raise RuntimeError("no valid measured TCP for recovery")
        return copy.deepcopy(current)

    def move(target, label, speed):
        require_ready()
        current = current_pose()
        motion = {
            "planning_group": "right_manipulator", "points": (current, copy.deepcopy(target)),
            "interpolation_step": 0.001, "velocity_scale": min(0.05, float(step["velocity_scale"])),
            "tcp_speed_m_s": speed, "path_kind": f"3G pre-arc recovery · {label}",
            "touch_guard": True, "continue_after_touch": False, "accept_initial_touch": False,
            # Only the outward departure may start while touching. A new edge
            # still stops it. The runtime's normal collision checks remain on.
            "allow_initial_touch_motion": label == "retreat", "collision_checking": True,
            "reuse_approved_plan": False,
        }
        event(label, target_xyz_m=[getattr(target.position, a) for a in "xyz"], speed_m_s=speed)
        done = threading.Event()
        lost = []

        def monitor_welder():
            while not done.wait(0.05):
                try:
                    error = readiness_error(host)
                except Exception as exc:
                    error = str(exc)
                if error:
                    lost.append(error)
                    node.cancel_active_motion()
                    return

        watcher = threading.Thread(target=monitor_welder, daemon=True)
        watcher.start()
        try:
            ok, detail = guarded_move(host, motion)
        finally:
            done.set()
            watcher.join(timeout=1.0)
        if lost:
            raise RuntimeError(lost[0])
        if not ok:
            raise RuntimeError(f"{label} failed: {detail}")
        require_ready()
        if not node.wait_until_arm_stopped("right", timeout=2.0):
            raise RuntimeError(f"{label}: standstill not confirmed")
        actual = current_pose()
        distance = math.sqrt(sum((getattr(actual.position, a) - getattr(target.position, a)) ** 2 for a in "xyz"))
        if distance > 0.002:
            raise RuntimeError(f"{label}: target not reached ({distance * 1000:.2f} mm)")
        if fresh_touch_state(node, time.monotonic()) is not False:
            raise RuntimeError(f"{label}: fresh touch OFF not confirmed")
        require_ready()

    try:
        require_ready()
        if (not node.touch_guard_triggered.is_set() or not node.touch_guard_stop_complete.is_set()
                or not node.touch_guard_stop_success or not node.wait_until_arm_stopped("right", timeout=2.0)):
            raise RuntimeError("original DI0 stop / controller recovery not confirmed")
        own = [row for row in steps if row.get("weld_scenario_id") == scenario]
        contact = next((row for row in own if row.get("weld_scenario_stage") == "start_contact"), {})
        policy = contact.get("start_touch_probe")
        if not policy or "search_up_world" not in policy:
            raise RuntimeError("no explicit outward approach direction / START touch policy")
        up = search_up(policy)
        weld = next((row for row in own if row.get("weld_scenario_stage") == "weld_motion"), {})
        normal = weld.get("weld_plate_normal_world")
        if normal is not None:
            normal = search_up({"search_up_world": normal})
            if sum(a * b for a, b in zip(normal, up)) < 0:
                normal = [-v for v in normal]
            up = normal
        target = step.get("tcp_pose") if step["type"] == "named_pose" else (step.get("points") or [None])[-1]
        if not pose_is_valid(target):
            raise RuntimeError("failed approach has no valid target")
        # Replan from the measured stop, not the abandoned approach's start.
        # Use the sensed normal and contact position to keep the alignment
        # leg outside BOTH the contact plane and the original target. Merely
        # offsetting a too-deep estimated target could cross the same surface.
        stopped = current_pose()
        target_depth = sum((getattr(target.position, a) - getattr(stopped.position, a)) * n
                           for a, n in zip("xyz", up))
        alignment_clearance = RETREAT_M + max(0.0, -target_depth)
        outside = retreat_target(target, alignment_clearance, up)
        retreat = retreat_target(stopped, RETREAT_M, up)
        event("begin", original_error=str(message), retreat_mm=RETREAT_M * 1000, outward_world=up,
              contact_xyz_m=[getattr(stopped.position, a) for a in "xyz"],
              alignment_offset_mm=alignment_clearance * 1000)
        move(retreat, "retreat", RETREAT_SPEED_M_S)
        move(outside, "outside_alignment", RETREAT_SPEED_M_S)
        move(target, "reapproach", REAPPROACH_SPEED_M_S)
        event("complete", targets_changed=False)
        return True, "3G approach recovered once: 10 mm outward, touch OFF, guarded reapproach; weld targets unchanged"
    except Exception as exc:
        node.cancel_active_motion()
        try:
            event("failed", reason=str(exc))
        except Exception:
            pass
        return False, f"3G approach recovery stopped: {exc} (original: {message})"
