"""Bounded, fresh-edge start-height probing for the scan/multipass cycle.

Only the execution snapshot changes. Stored scan truth and later passes retain
their own geometry; each pass measures its own height before ARC preplanning.
"""

import copy
import math
import time
import threading

from construct_robot.core.cartesian_path_common import pose_is_valid


# Go all the way to the pass's reference TCP (its START), then search World -Z slowly from there (operator
# 2026-10-19). A contact on the (vertical) way there is the touch as well: weld from it (operator 2026-11-06).
START_TOUCH = dict(speed_m_s=0.0005, max_descent_m=0.010)
# Two-stage search (operator 2026-11-06: faster): World -Z at FAST until the first contact, back up RETRACT, then the
# precise slow search (speed_m_s) from there. The height is always the slow stage's rising edge.
START_TOUCH_FAST_SPEED_M_S = 0.002
START_TOUCH_RETRACT_M = 0.0015


# Groove-centre probe (root pass of a scanned groove): the probe point moves only sideways to the groove centre and
# starts this far above the expected bottom, so a longer or shorter wire stick-out is found either way.
CENTRE_PROBE_CLEARANCE_M = 0.005
MAX_CENTRE_PROBE_OFFSET_M = 0.006
# The search runs against search_up_world (policy; World +Z = 1G, the default). 3G (plate standing, groove facing the
# robot): World +Y toward the robot (operator 2026-11-08: as 1G uses Z), so the wire searches -Y into the plate.
# Every height / lateral check is along / across it.
WORLD_UP = (0.0, 0.0, 1.0)
WORLD_UP_3G = (0.0, 1.0, 0.0)
# 3G (operator 2026-11-08): simple - from the weld START straight on at the slow speed until the touch, weld from
# there (2026-11-12: from START or deeper only). The taught 3G start sits ~0.4 mm off the plate, so the slow search is a few seconds; no fast stage, no retract.
START_TOUCH_3G = dict(START_TOUCH, search_up_world=list(WORLD_UP_3G), two_stage=False,
                      approach_contact_max_across_m=0.003, on_line_max_across_m=0.001, check_across=False)
# Operator 2026-11-12 18:4x: a 3G START generated from a scan (its pass file marks the pose capture_source
# "scan_estimate") is an estimate, not a taught point - at one unchanged scan its height against the touched floor
# moved 0.7 .. 2.1 mm with the wire (stick-out / bend). Such a START is probed like an estimated point: the search
# starts CENTRE_PROBE_CLEARANCE_M above it (toward the robot) and the touch - above or below START - is the weld start
# height. A taught START keeps the taught rule (on to START, only deeper).
SCAN_ESTIMATE_SOURCE = "scan_estimate"


def start_touch_policy(position, start_provenance=None, *, plate_normal_world=None):
    """Use one signed normal search for scan-derived flat-plate passes. Other teaching keeps its existing policy."""
    if plate_normal_world is not None:
        return dict(START_TOUCH, search_up_world=list(plate_normal_world), approach_clearance_m=CENTRE_PROBE_CLEARANCE_M,
                    two_stage=False, normal_search_only=True)
    if position != "3G":
        return copy.deepcopy(START_TOUCH)
    source = start_provenance.get("capture_source") if isinstance(start_provenance, dict) else None
    if source == SCAN_ESTIMATE_SOURCE:
        return dict(copy.deepcopy(START_TOUCH_3G), approach_clearance_m=CENTRE_PROBE_CLEARANCE_M)
    return copy.deepcopy(START_TOUCH_3G)
# 3G (operator 2026-11-08 21:07): the taught approach to the weld START is diagonal (start-wait -> START), so a contact
# on the way lies off the -Y search line; the operator saw the wire on the root centre and wants to weld from there.
# Such a contact (confirmed stop, at most approach_contact_max_across_m off the line) moves this pass by the full
# contact - START displacement (not only its -Y part). Bounded by APPROACH_CONTACT_MAX_ACROSS_LIMIT_M.
# Superseded 2026-11-12 for a taught START (no approach clearance): always on to the taught START (see below).
APPROACH_CONTACT_MAX_ACROSS_LIMIT_M = 0.003
ON_LINE_ACROSS_M = 0.0005
# 3G (operator 2026-11-09 00:12): a touch on the -Y search 0.37 mm above START was blocked at 0.56 mm across, almost
# all of it World Z = along the standing seam (World X 0.1 mm). The 3G on-line tolerance is 1 mm; bounded here.
ON_LINE_ACROSS_LIMIT_M = 0.001
# 3G (operator 2026-11-09 00:20): no sideways limit at all (check_across=False). Only the height window stays; a touch
# off the search line beyond the approach allowance moves this pass by its height (World Y) only, never sideways.


# Operator 2026-11-12: the weld goes to the TAUGHT positions; the traverse only moves on from the taught START
# (3G World -Y, away from the robot; 1G World -Z) until the touch. When the search starts at the taught START
# (approach_clearance_m == 0), a contact on the way there no longer becomes the weld start (00:07 / 00:10 it moved the
# whole pass +1.0 / +1.1 mm off the plate): the move continues, unguarded, to START (as taught: the wire is pressed
# as at the teaching). A pass is never moved off the plate (toward the robot): only deeper.
# Operator 2026-11-12 03:56: no distance limit (a 2 mm limit blocked a contact 2.21 mm before START) - always on to
# the taught START; the contact distance is reported.
# 2026-11-12 02:30: the touch reached the GUI 1.2 s late; at arrival it still read OFF and a 10 mm search was sent
# into a wire already on the plate. The arrival decision now uses a /touch/contact sample received after arrival
# (the Fastech node publishes on change and every 0.5 s); none within this time blocks ARC.
TOUCH_FRESH_SAMPLE_TIMEOUT_S = 1.0


def touch_released_after(node, since, timeout=TOUCH_FRESH_SAMPLE_TIMEOUT_S):
    """True once a /touch/contact sample received after ``since`` reads OFF (within timeout), else False.

    2026-11-24 16:17 (1G P2 start touch): after the retract the GUI read the last ON (the controller
    reactivation re-touched at 37.889) while the Fastech node had already sent OFF at 38.127 - not received
    yet (~0.13 s input latency) - and blocked ARC with the wire already off the plate."""
    deadline = time.monotonic() + timeout
    while True:
        received = getattr(node, "fastech_touch_input_at", None)
        if (isinstance(received, (int, float)) and received > since
                and node.node_touch_input_states.get("right") is False):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)


def fresh_touch_state(node, since, timeout=TOUCH_FRESH_SAMPLE_TIMEOUT_S):
    """Touch input (True / False) from a /touch/contact sample received after ``since``; None when none arrives."""
    deadline = time.monotonic() + timeout
    while True:
        received = getattr(node, "fastech_touch_input_at", None)
        if isinstance(received, (int, float)) and received > since:
            return node.node_touch_input_states.get("right")
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.02)


def search_up(policy):
    """Unit search-up vector of a policy (the wire searches along its negative)."""
    up = [float(v) for v in policy.get("search_up_world", WORLD_UP)]
    norm = math.sqrt(sum(v * v for v in up))
    if len(up) != 3 or not all(math.isfinite(v) for v in up) or norm < .5:
        raise ValueError("invalid start-touch search direction")
    return [v / norm for v in up]


def torch_axis_policy(policy, orientation):
    """3G: the policy searching along the torch axis (the wire moves toward its tip, into the joint) instead of
    World -Z, which on a standing plate would run down the seam. orientation: the weld START TCP quaternion."""
    x, y, z, w = (float(orientation.x), float(orientation.y), float(orientation.z), float(orientation.w))
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("invalid START orientation for the start-touch direction")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    torch = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
    return dict(policy, search_up_world=[-v for v in torch])


def _xyz(pose):
    return [pose.position.x, pose.position.y, pose.position.z]


def _moved(pose, up, distance):
    out = copy.deepcopy(pose)
    out.position.x += up[0] * distance
    out.position.y += up[1] * distance
    out.position.z += up[2] * distance
    return out


def _along(pose, origin, up):
    """(height along up, distance across it) of pose from origin."""
    d = [a - b for a, b in zip(_xyz(pose), _xyz(origin))]
    h = sum(a * b for a, b in zip(d, up))
    return h, math.sqrt(max(0.0, sum(v * v for v in d) - h * h))


def _label(up):
    if up == list(WORLD_UP):
        return "World Z"
    return "World Y" if up == list(WORLD_UP_3G) else "along ({:+.2f}, {:+.2f}, {:+.2f})".format(*up)


def configure_start_touch(steps, policy):
    """policy: speed_m_s, max_descent_m [+ lateral_offset_m (World xyz, horizontal) + approach_clearance_m]: the probe
    point is the weld START TCP moved by lateral_offset_m; the search starts approach_clearance_m above it and descends
    max_descent_m below it, all along search_up_world (World +Z by default). Only the touched height is applied."""
    motion = next(s for s in steps if s.get("weld_scenario_stage") == "weld_motion")
    contact = next(s for s in steps if s.get("weld_scenario_stage") == "start_contact")
    normal_search_only = policy.get("normal_search_only", False)
    start = motion["usable_seam_start"]
    if normal_search_only and not any(s.get("role") == "lead_in" for s in steps):
        start = motion["points"][0]
    nominal = copy.deepcopy(start)
    nominal.orientation = copy.deepcopy(motion["points"][0].orientation)
    offset = [float(v) for v in policy.get("lateral_offset_m", (0.0, 0.0, 0.0))]
    nominal.position.x += offset[0]
    nominal.position.y += offset[1]
    nominal.position.z += offset[2]
    up = search_up(policy)
    reference = _moved(nominal, up, float(policy.get("approach_clearance_m", 0.0)))
    bottom = _moved(nominal, up, -float(policy["max_descent_m"]))
    approach = float(contact.get("tcp_speed_m_s") or 0.0)     # the approach speed of the taught START approach
    contact.update(start_touch_probe=copy.deepcopy(policy), start_touch_nominal=nominal,
                   start_touch_approach_speed_m_s=approach,
                   points=(reference, bottom),
                   path_kind="scan_start_touch_plate_normal" if normal_search_only else "scan_start_touch_world_z",
                   tcp_speed_m_s=policy["speed_m_s"], touch_guard=True,
                   continue_after_touch=True, accept_initial_touch=False,
                   allow_initial_touch_motion=False, collision_checking=True)


def touch_ready_error(host):
    """None when a touch search may start: Fastech connected and fresh welder feedback confirming ARC OFF and no wire
    feed; else the reason."""
    if not host.fastech_connected:
        return "start touch requires connected Fastech"
    client = host.hicomm_client
    if client is None or not client.connected:
        return "start touch requires welder feedback confirming ARC OFF"
    status = client.latest_status()
    if (not isinstance(status, dict) or status.get("arc_ack") is not False
            or status.get("wcr_detected") is not False
            or time.monotonic() - float(status.get("timestamp_monotonic", 0)) > 1.0
            or float(status.get("feedback_current_a", 0)) > 0
            or float(status.get("wire_feed_m_min", 0)) > 0):
        return "start touch requires fresh feedback confirming ARC OFF and no wire feed"
    return None


START_TOUCH_SLOW_ZONE_M = 0.008          # slow last part of the approach to the reference TCP
START_TOUCH_SLOW_APPROACH_M_S = 0.004
START_TOUCH_MIN_SLOW_LEG_M = 0.0005      # shorter: one plain move (a near-zero TCP-speed leg plans 1 point)


def approach_leg(current, reference, approach, final):
    """(points, tcp speed) of one leg of the move to the reference TCP, or (None, 0) to skip it.
    A set approach speed: one leg at that speed. Otherwise leg 0 at the velocity scale to the point
    START_TOUCH_SLOW_ZONE_M before the reference (skipped when closer), leg 1 the rest at the slow speed."""
    if approach > 0:
        return ((copy.deepcopy(current), copy.deepcopy(reference)), approach) if not final else (None, 0.0)
    d = [a - b for a, b in zip(_xyz(current), _xyz(reference))]
    distance = math.sqrt(sum(v * v for v in d))
    if not final:
        if distance <= START_TOUCH_SLOW_ZONE_M:
            return None, 0.0
        pre = copy.deepcopy(reference)
        k = START_TOUCH_SLOW_ZONE_M / distance
        pre.position.x, pre.position.y, pre.position.z = (r + v * k for r, v in zip(_xyz(reference), d))
        return (pre,), 0.0
    if distance < START_TOUCH_MIN_SLOW_LEG_M:
        return (copy.deepcopy(reference),), 0.0
    return (copy.deepcopy(current), copy.deepcopy(reference)), START_TOUCH_SLOW_APPROACH_M_S


def guarded_move(host, motion):
    """One touch-guarded Cartesian motion; STOP or a lost touch input cancels it and raises (the caller blocks ARC)."""
    node = host.node
    done, lost = threading.Event(), threading.Event()

    def watch_input():
        while not done.wait(.02 if not lost.is_set() else .1):
            if (host.sequence_stop_requested or not host.fastech_connected
                    or node.node_touch_input_states.get("right") is None):
                lost.set()
                node.cancel_active_motion()

    watcher = threading.Thread(target=watch_input, daemon=True)
    watcher.start()
    try:
        outcome = node.run_sequence_cartesian_motion(motion, True)
    finally:
        done.set()
        watcher.join(timeout=.5)
    if (lost.is_set() or host.sequence_stop_requested or not host.fastech_connected
            or node.node_touch_input_states.get("right") is None):
        raise RuntimeError("start touch stopped: STOP or touch input connection lost; ARC blocked")
    return outcome


def _hbeam_search_on(host, plan, step, last, up):
    """The checked H-beam entry ended (at its limit, START_STOP_SHORT above the corrected START) without a contact:
    search on along the entry's last direction slowly, as the Traverse START touch does (operator 2026-11-27 "traverse
    왜 안함" - 08:21 1G P1 went the whole 14 mm entry and blocked ARC). Speed / depth = the row's start_touch_probe
    (Traverse: 0.5 mm/s, 10 mm), never more than START_TOUCH. Returns (contact TCP, search info); raises when none."""
    node = host.node
    policy = step.get("start_touch_probe") or START_TOUCH
    speed = min(float(policy.get("speed_m_s", START_TOUCH["speed_m_s"])), START_TOUCH["speed_m_s"])
    depth = min(float(policy.get("max_descent_m", START_TOUCH["max_descent_m"])), START_TOUCH["max_descent_m"])
    if not (math.isfinite(speed) and math.isfinite(depth) and speed > 0 and depth > 0):
        raise RuntimeError("H형강 접근 끝 탐색 설정이 올바르지 않습니다")
    arrived = fresh_touch_state(node, time.monotonic())
    current = node._current_tcp_pose("right_manipulator")
    if current is None or not pose_is_valid(current):
        raise RuntimeError("H형강 접근 끝에서 측정 TCP가 없습니다")
    info = dict(speed_m_s=speed, max_descent_m=depth)
    if arrived is True:                         # the touch came on at the end of the entry: weld from there
        return current, dict(info, how="접근 끝에서 접촉 ON")
    if arrived is not False:
        raise RuntimeError("H형강 접근 끝에서 새 접촉 입력 샘플이 없습니다")
    probe = dict(plan, points=(copy.deepcopy(current), _moved(last, up, -depth)), tcp_speed_m_s=speed,
                 reuse_approved_plan=False, continue_after_touch=True, path_kind="hbeam_start_touch_slow_descent")
    node.touch_guard_edge_pose = None
    ok, text = guarded_move(host, probe)
    found = getattr(node, "touch_guard_edge_pose", None)
    if not ok or host.sequence_stop_requested:
        raise RuntimeError(f"H형강 접근 끝 Traverse 탐색 정지 · {text}")
    if (not node.touch_guard_triggered.is_set() or not node.touch_guard_stop_complete.is_set()
            or not node.touch_guard_stop_success or found is None or not pose_is_valid(found)):
        raise RuntimeError(f"접근 끝에서 {speed * 1e3:g} mm/s로 {depth * 1e3:g} mm 더 찾았지만 새 접촉이 없습니다")
    return found, dict(info, how=f"끝에서 {_along(last, found, up)[0] * 1e3:.2f} mm 더 내려가 접촉")


def seek_hbeam_start_touch(host, step, execute_requested):
    """Require a fresh contact on the last part of the checked H-beam entry."""
    node = host.node
    points = step["points"]
    last = points[-1]
    nominal = step["start_touch_nominal"]
    direction = [a - b for a, b in zip(_xyz(points[-2]), _xyz(last))]
    distance = math.sqrt(sum(x * x for x in direction))
    if distance <= 1e-9:
        return False, "H형강 마지막 접촉 구간의 방향을 확인할 수 없습니다."
    up = [x / distance for x in direction]
    stop_height, stop_across = _along(last, nominal, up)
    window = min(distance + stop_height, CENTRE_PROBE_CLEARANCE_M)
    if stop_height < -.0001 or stop_height > window or stop_across > 1e-6:
        return False, "H형강 접근 한계와 보정 용접점이 같은 진입선에 있지 않습니다."
    plan = dict(step, reuse_approved_plan=False, continue_after_touch=False)
    plan.pop("start_touch_probe", None)
    if not execute_requested:
        return node.run_sequence_cartesian_motion(plan, False)
    if host.sequence_stop_requested:
        return False, "H형강 접근 전 STOP"
    if error := touch_ready_error(host):
        return False, error
    ok, text = node.run_sequence_cartesian_motion(plan, False)
    if not ok:
        return False, f"H형강 접근 계획 실패 · ARC 차단 · {text}"

    registration = None
    try:
        ok, text = host._set_fastech_output_sync(0, True)
        if not ok:
            raise RuntimeError(f"touch enable failed: {text}")
        if not host._interruptible_wait(.1) or host.sequence_stop_requested:
            raise RuntimeError("H형강 접촉 입력 확인 중 STOP")
        if fresh_touch_state(node, time.monotonic()) is not False:
            raise RuntimeError("H형강 접근 전 새 Fastech OFF 신호가 필요합니다.")
        node.touch_guard_edge_pose = None
        node.touch_guard_triggered.clear()
        node.touch_guard_stop_complete.clear()
        node.touch_guard_stop_success = False
        ok, text = guarded_move(host, dict(plan, reuse_approved_plan=True))
        edge = node.touch_guard_edge_pose
        floor, search = stop_height, None
        if ("stopped by Fastech DI0" not in text
                or not node.touch_guard_triggered.is_set() or not node.touch_guard_stop_complete.is_set()
                or not node.touch_guard_stop_success or edge is None or not pose_is_valid(edge)):
            if (not ok or host.sequence_stop_requested or node.touch_guard_triggered.is_set() or edge is not None
                    or "stopped by Fastech DI0" in text):
                raise RuntimeError(f"목표까지의 접근에서 정지가 확인된 새 접촉이 없습니다 · {text}")
            # operator 2026-11-27 "traverse": the entry reached its end without a contact - search on as the Traverse
            edge, search = _hbeam_search_on(host, plan, step, last, up)
            floor = stop_height - search["max_descent_m"]
        height, across = _along(edge, nominal, up)
        if not floor - .0001 <= height <= window or across > ON_LINE_ACROSS_M:
            raise RuntimeError(f"용접점 앞 접촉 범위 밖에서 정지 · 접근축 {height * 1000:+.2f} mm, "
                               f"횡방향 {across * 1000:.2f} mm")
        registration = dict(delta_world_m=[x * height for x in up], search_up_world=up,
                            nominal_start_world_m=_xyz(nominal), touch_tcp_world_m=_xyz(edge),
                            speed_m_s=(search or {}).get("speed_m_s", plan["tcp_speed_m_s"]),
                            max_descent_m=(search or {}).get("max_descent_m", 0.),
                            approach_clearance_m=window, probe_lateral_offset_m=[0., 0., 0.],
                            scope="this pass START/GOAL and weld path",
                            source=("checked H-beam entry rising edge" if search is None else
                                    f"H-beam entry end + traverse search ({search['how']})"))
        text = (f"H형강 용접점 접촉 확인 · 접근축 {height * 1000:+.2f} mm"
                + ("" if search is None else f" · 접근 끝에서 Traverse 탐색으로 접촉 ({search['how']})"))
    except Exception as error:
        text = f"H형강 접근 중단 · ARC 차단 · {error}"
    finally:
        try:
            off, reason = host._set_fastech_output_sync(0, False)
        except Exception as error:
            off, reason = False, str(error)
    if not off:
        return False, f"start touch output OFF failed; ARC blocked: {reason}"
    if registration is None or host.sequence_stop_requested:
        return False, text
    step["start_touch_result"] = registration
    return True, text


def seek_start_touch(host, step, execute_requested):
    """Move straight to the reference TCP (START) as the taught approach does, then search World -Z (3G: -Y) slowly
    from there until contact. Taught START (no approach clearance): the weld starts at START or deeper, never off the
    plate - a contact on the way continues (unguarded) to START, whatever its distance.
    Flat-plate scan passes measure a fresh edge only on the single move along the measured plate normal.
    Other estimated probes can also use contact on approach to the reference TCP.
    Standstill required, DO0 always off."""
    if step.get("hbeam_scan_entry"):
        return seek_hbeam_start_touch(host, step, execute_requested)
    node = host.node
    policy, nominal = step["start_touch_probe"], step["start_touch_nominal"]
    normal_search_only = policy.get("normal_search_only", False)
    speed, depth = (float(policy[k]) for k in ("speed_m_s", "max_descent_m"))
    clearance = float(policy.get("approach_clearance_m", 0.0))
    offset = [float(v) for v in policy.get("lateral_offset_m", (0.0, 0.0, 0.0))]
    approach = float(step.get("start_touch_approach_speed_m_s") or 0.0)
    approach_across = float(policy.get("approach_contact_max_across_m", 0.0))
    on_line = float(policy.get("on_line_max_across_m", ON_LINE_ACROSS_M))
    if (not math.isfinite(approach_across) or not 0 <= approach_across <= APPROACH_CONTACT_MAX_ACROSS_LIMIT_M
            or not math.isfinite(on_line) or not ON_LINE_ACROSS_M <= on_line <= ON_LINE_ACROSS_LIMIT_M):
        return False, "invalid bounded start-touch policy / approach contact limit"
    try:
        up = search_up(policy)
    except ValueError as error:
        return False, str(error)
    off_up = sum(a * b for a, b in zip(offset, up))
    if (not all(math.isfinite(v) for v in (speed, depth, approach, clearance, *offset))
            or not 0 < speed <= .0005 or not 0 < depth <= .010 or approach < 0
            or not 0 <= clearance <= CENTRE_PROBE_CLEARANCE_M or abs(off_up) > 1e-9
            or math.sqrt(max(0.0, sum(v * v for v in offset) - off_up * off_up)) > MAX_CENTRE_PROBE_OFFSET_M
            or step.get("planning_group") != "right_manipulator" or not pose_is_valid(nominal)):
        return False, "invalid bounded start-touch policy / nominal pose"
    current = node._current_tcp_pose("right_manipulator")
    if current is None or not pose_is_valid(current):
        return False, "start touch has no valid measured TCP"
    bottom = _moved(nominal, up, -depth)
    top_h = clearance if normal_search_only else max(clearance, _along(current, nominal, up)[0])
    reference = _moved(nominal, up, clearance)
    via = step.get("start_touch_via", ())
    probe = copy.deepcopy(step)
    probe.pop("start_touch_probe", None)
    probe.update(touch_guard=True, accept_initial_touch=False, allow_initial_touch_motion=False,
                 collision_checking=True, reuse_approved_plan=False)
    if not execute_requested:
        if not step.get("plate_groove_entry"):
            probe["points"] = (copy.deepcopy(reference), bottom)
        return node.run_sequence_cartesian_motion(probe, False)
    if host.sequence_stop_requested:
        return False, "start touch canceled before motion"
    not_ready = touch_ready_error(host)
    if not_ready:
        return False, not_ready
    success, message, registration = False, "start touch failed", None

    try:
        ok, text = host._set_fastech_output_sync(0, True)
        if not ok:
            raise RuntimeError(f"touch enable failed: {text}")
        if not host._interruptible_wait(.1) or host.sequence_stop_requested:
            raise RuntimeError("start touch stopped while enabling sensor")
        if node.node_touch_input_states.get("right") is not False:
            raise RuntimeError("start touch requires known touch input LOW before a fresh contact")
        # 1) all the way to the reference TCP (the taught approach speed, touch-guarded)
        # A TCP-speed leg needs its own start waypoint (the path length is measured between waypoints).
        # The last START_TOUCH_SLOW_ZONE_M before the reference at START_TOUCH_SLOW_APPROACH_M_S (operator 2026-11-23:
        # a contact at the taught approach speed stopped with a hard jerk and escalated to a controller stop).
        for leg in range(1 if via else 2):
            start_pose = node._current_tcp_pose("right_manipulator") if leg else current
            if start_pose is None or not pose_is_valid(start_pose):
                raise RuntimeError("start touch has no valid measured TCP before the slow approach; ARC blocked")
            if via:
                points = (start_pose, *via, reference)
                leg_speed = approach or START_TOUCH_SLOW_APPROACH_M_S
            else:
                points, leg_speed = approach_leg(start_pose, reference, approach, final=bool(leg))
            if points is None:
                continue
            probe.update(points=points, tcp_speed_m_s=leg_speed,
                         path_kind="start_touch_move_to_reference_tcp", continue_after_touch=False)
            node.touch_guard_edge_pose = None
            ok, text = guarded_move(host, probe)
            edge = getattr(node, "touch_guard_edge_pose", None)
            if (not ok or edge is not None or node.touch_guard_triggered.is_set()
                    or host.sequence_stop_requested):
                break
        touched_on_arrival = False
        taught_start = clearance <= 0.0
        contact_before_start = None
        approach_contact = edge is not None or node.touch_guard_triggered.is_set()
        if normal_search_only and approach_contact:
            raise RuntimeError("평판 법선 탐색 위치에 도착하기 전에 접촉했습니다 · ARC 차단")
        if approach_contact and taught_start:
            # Contact before the taught START: go on to START (the weld starts where it was taught).
            if edge is None or not pose_is_valid(edge) or not node.touch_guard_stop_success:
                raise RuntimeError("contact on the way to the reference TCP without a confirmed stop pose; "
                                   "ARC blocked")
            contact_before_start = math.sqrt(sum((a - b) ** 2 for a, b in zip(_xyz(edge), _xyz(reference))))
            probe.update(points=(copy.deepcopy(node._current_tcp_pose("right_manipulator")), copy.deepcopy(reference)),
                         tcp_speed_m_s=0.0, touch_guard=False, allow_initial_touch_motion=True,
                         continue_after_touch=False, path_kind="start_touch_continue_to_taught_start")
            ok, text = node.run_sequence_cartesian_motion(probe, True)
            if not ok or host.sequence_stop_requested:
                raise RuntimeError(f"move on to the taught START stopped: {text}")
            probe.update(touch_guard=True, allow_initial_touch_motion=False)
            state = fresh_touch_state(node, time.monotonic())
            if state is True:
                touched_on_arrival = True
                edge = node._current_tcp_pose("right_manipulator")
                if edge is None or not pose_is_valid(edge):
                    raise RuntimeError("touch ON at the taught START but no valid measured TCP; ARC blocked")
            elif state is not False:
                raise RuntimeError("no fresh touch input sample at the taught START; ARC blocked")
            else:
                edge = None                                     # released at START: search on from there
        elif approach_contact:
            # Probe above an estimated point (approach_clearance_m > 0): a confirmed contact at or on the way to the
            # reference TCP is the touch we look for; it must lie on the vertical through the probe point.
            if edge is None or not pose_is_valid(edge) or not node.touch_guard_stop_success:
                raise RuntimeError("contact on the way to the reference TCP without a confirmed stop pose; "
                                   "ARC blocked")
            touched_on_arrival = True
        elif not ok or host.sequence_stop_requested:
            raise RuntimeError(f"start touch move to the reference TCP stopped: {text}")
        else:
            arrived = fresh_touch_state(node, time.monotonic())
            if arrived is True:
                if normal_search_only:
                    raise RuntimeError("평판 법선 탐색을 시작하기 전에 접촉 신호가 들어왔습니다 · ARC 차단")
                # Arrived and the touch is already ON: weld from here, no descent.
                touched_on_arrival = True
                edge = node._current_tcp_pose("right_manipulator")
                if edge is None or not pose_is_valid(edge):
                    raise RuntimeError("touch ON at the reference TCP but no valid measured TCP; ARC blocked")
            elif arrived is not False:
                raise RuntimeError("no fresh touch input sample at the reference TCP; ARC blocked")
            elif node.touch_guard_triggered.is_set() or getattr(node, "touch_guard_edge_pose", None) is not None:
                # the edge of the approach arrived only now: handle it as a contact on the way (next attempt)
                raise RuntimeError("touch edge of the approach arrived after the arrival check; ARC blocked")
        if not touched_on_arrival:
            # 2) touch still OFF at the reference TCP: World -Z fast until the first contact (bounded like the slow
            # search), 3) back up START_TOUCH_RETRACT_M, 4) World -Z slow until the fresh touch edge.
            def descend(speed_m_s, kind, start_pose):
                probe.update(points=(copy.deepcopy(start_pose), bottom),
                             tcp_speed_m_s=speed_m_s, continue_after_touch=True, path_kind=kind)
                # The runtime resets these when arming its fresh-edge guard as well.
                node.touch_guard_edge_pose = None
                ok, text = guarded_move(host, probe)
                found = getattr(node, "touch_guard_edge_pose", None)
                if not ok or host.sequence_stop_requested:
                    raise RuntimeError(f"start touch descent stopped: {text}")
                if (not node.touch_guard_triggered.is_set() or not node.touch_guard_stop_complete.is_set()
                        or not node.touch_guard_stop_success or found is None or not pose_is_valid(found)):
                    if normal_search_only:
                        raise RuntimeError(f"평판 법선 탐색에서 START 위 {clearance * 1e3:g} mm부터 아래 "
                                           f"{depth * 1e3:g} mm까지 새 접촉이 확인되지 않았습니다 · ARC 차단")
                    raise RuntimeError("no confirmed fresh touch within the bounded descent; ARC blocked")
                return found

            if not policy.get("two_stage", True):
                kind = "start_touch_plate_normal_descent" if normal_search_only else "start_touch_slow_world_z_descent"
                edge = descend(speed, kind, reference)
        if not touched_on_arrival and policy.get("two_stage", True):
            first = descend(START_TOUCH_FAST_SPEED_M_S, "start_touch_fast_world_z_descent", reference)
            # Always the full retract above the contact (2026-11-08 14:11 / 14:14: capped at the search-window top
            # it was ~0.3 mm, MoveIt returned a motionless 1-point path and the wire stayed on the plate)
            back = _moved(first, up, START_TOUCH_RETRACT_M)
            probe.update(points=(copy.deepcopy(node._current_tcp_pose("right_manipulator")), back),
                         tcp_speed_m_s=0.0, touch_guard=False, allow_initial_touch_motion=True,
                         continue_after_touch=False, path_kind="start_touch_retract")
            ok, text = node.run_sequence_cartesian_motion(probe, True)
            if not ok or host.sequence_stop_requested:
                raise RuntimeError(f"start touch retract stopped: {text}")
            # judged on a touch sample sent after the retract, not on the last state the GUI happened to hold
            if not touch_released_after(node, time.monotonic()):
                raise RuntimeError("touch still ON after the retract; ARC blocked")
            probe.update(touch_guard=True, allow_initial_touch_motion=False)
            edge = descend(speed, "start_touch_slow_world_z_descent", back)
        dz, across = _along(edge, nominal, up)
        limit = max(on_line, approach_across) if touched_on_arrival and not taught_start else on_line
        if (policy.get("check_across", True) and across > limit) or not -depth - .0001 <= dz <= top_h + .0001:
            raise RuntimeError(f"touch position is outside the vertical search ({across * 1e3:.2f} mm across, "
                               f"{dz * 1e3:+.2f} mm along it); ARC blocked")
        dz = float(dz)
        whole = not taught_start and touched_on_arrival and on_line < across <= approach_across
        if taught_start:
            # from the taught START only deeper (into the plate); touch ON at START: weld from START as taught
            dz = 0.0 if touched_on_arrival else min(dz, 0.0)
        if whole:      # a contact on the diagonal approach: weld from exactly that point
            delta = [float(a - b) for a, b in zip(_xyz(edge), _xyz(nominal))]
        else:
            delta = [float(v * dz) for v in up]
        registration = dict(delta_world_m=delta, search_up_world=list(up),
                            nominal_start_world_m=[getattr(nominal.position, a) for a in "xyz"],
                            touch_tcp_world_m=[getattr(edge.position, a) for a in "xyz"],
                            speed_m_s=speed, max_descent_m=depth, approach_clearance_m=clearance,
                            probe_lateral_offset_m=offset,
                            scope="this pass START/GOAL and weld path", source="production touch rising edge; standstill confirmed")
        if contact_before_start is not None:
            registration["contact_before_taught_start_m"] = contact_before_start
        success, message = True, ((f"start touch confirmed; this pass {_label(up)} {dz * 1000:+.3f} mm"
                                   + (f" (contact {contact_before_start * 1e3:.2f} mm before the taught START, "
                                      "moved on to it)" if contact_before_start is not None else "")) if
                                   not whole else "start touch confirmed on the approach; this pass "
                                   "World ({:+.3f}, {:+.3f}, {:+.3f}) mm".format(*(v * 1e3 for v in delta)))
    except Exception as error:
        message = str(error)
    finally:
        try:
            off, text = host._set_fastech_output_sync(0, False)
        except Exception as error:
            off, text = False, str(error)
        if not off:
            success, message = False, f"start touch output OFF failed; ARC blocked: {text}"
    if success and not host.sequence_stop_requested:
        step["start_touch_result"] = registration
        return True, message
    return False, message


def register_touch_height(steps, contact):
    """Translate only this scenario's remaining geometry; preserve direction/width and all source poses."""
    if contact.get("start_touch_applied"):
        raise ValueError("start touch already applied to this execution")
    result = contact.get("start_touch_result")
    if not result:
        raise ValueError("no confirmed start-touch result")
    delta = [float(v) for v in result["delta_world_m"]]
    if len(delta) != 3 or not all(math.isfinite(v) for v in delta):
        raise ValueError("invalid touch displacement")

    def shifted(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            return type(value)(shifted(v) for v in value)
        if not pose_is_valid(value):
            raise ValueError("invalid pose in touched weld path")
        pose = copy.deepcopy(value)
        pose.position.x += delta[0]
        pose.position.y += delta[1]
        pose.position.z += delta[2]
        return pose

    scenario = contact["weld_scenario_id"]
    past_contact, patches = False, []
    pose_keys = ("points", "tcp_pose", "lead_start", "lead_end", "usable_seam_start", "usable_seam_goal",
                 "usable_weld_points", "safe_approach", "approach_lead", "start_wait_tcp",
                 "expected_start_tcp", "endpoint")
    for step in steps:
        if step is contact:
            past_contact = True
            continue
        if not past_contact or step.get("weld_scenario_id") != scenario:
            continue
        # The exit leads from the measured weld end back to the fixed opening in the plate.
        updates = {key: shifted(step[key]) for key in pose_keys if key in step
                   and not (key == "points" and (step.get("plate_groove_exit") or step.get("hbeam_scan_exit")))}
        updates["weld_start_touch"] = copy.deepcopy(result)
        if step.get("type") == "named_pose":
            updates["resolve_target_tcp_ik"] = True
        updates["reuse_approved_plan"] = False
        patches.append((step, updates))
    if not patches:
        raise ValueError("no remaining weld stages for start-touch registration")
    for step, updates in patches:
        step.update(updates)
    contact["start_touch_applied"] = True
    return result
