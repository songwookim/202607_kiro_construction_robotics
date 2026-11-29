"""Read-only import of the production H-beam programme for the sensing tab."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from construct_robot.application import hbeam_sequence as production
from construct_robot.application.hbeam_p1_root import ROOT_APPROACH_SPEED_M_S
from construct_robot.application.hbeam_pass_arrival import POSITIONS, WAIT_NODES, tcp
from construct_robot.application.hbeam_scan_weld import _pose_from_transform, configure_weld_entry
from construct_robot.application.hbeam_sense_poses import load_scan_postures, scan_postures_path
from construct_robot.application.hbeam_sensing import HBeamFiles, _touch_view, read_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.pass_postures import POSTURE_STATES
from construct_robot.application.scan_start_touch import _moved, configure_start_touch, search_up, start_touch_policy
from construct_robot.application.tcp_calibration import stickout_tip_tcp_m
from construct_robot.application.weld_sequence_builder import (
    WeldScenarioInput, WeldStepMotionInput, build_cleaner_sequence_steps, build_weld_scenario,
    cleaner_cut_only_tokens, resolve_weld_endpoints, sensed_motion_step, validate_taught_weld_layout,
)
from construct_robot.core.cartesian_path_common import pose_is_valid, quaternion_angular_distance
from construct_robot.core.weld_config import validate_digital_weld_settings
from construct_robot.io.teaching_yaml import (
    ARM_JOINT_NAMES, atomic_yaml, load_cleaner_order, load_initial_state_yaml, teaching_config_dir,
)
from construct_robot.io.weld_logging import (
    read_last_execution_settings, read_teaching_and_touch_snapshot, read_weld_log_sections,
)

SCHEMA = "construct_robot.hongik_hbeam_program/1"
JOINTS = {position: joint for joint, position in POSITIONS.items()}
NAMES = ("robot_start", *POSTURE_STATES)
SCENARIO_FIELDS = (
    "lead_in_mm", "lead_out_mm", "safe_approach_mm", "pre_start_lead_mm", "arc_off_delay_ms",
    "tcp_speed_mm_s", "weave_enabled", "weave_pattern", "weave_amplitude_mm", "weave_pitch_mm",
    "weave_left_dwell_s", "weave_right_dwell_s", "weave_start_side", "weave_axis", "approach_mode",
)


def program_path():
    return teaching_config_dir() / "hongik_hbeam_development" / "production.yaml"


def state_pose(state):
    names, positions = tuple(state["names"]), tuple(float(q) for q in state["positions"])
    pose = _pose_from_transform(tcp(state))
    if (state.get("group") != "right_manipulator" or len(names) != 6 or set(names) != ARM_JOINT_NAMES["right"]
            or len(positions) != 6 or not np.isfinite(positions).all() or not pose_is_valid(pose)):
        raise ValueError("오른팔 여섯 관절과 유효한 World TCP 교시가 필요합니다.")
    return state["group"], names, positions, pose


def state_data(group, names, positions, pose):
    return dict(group=group, names=list(names), positions=list(map(float, positions)),
                position_m=[getattr(pose.position, axis) for axis in "xyz"],
                orientation_xyzw=[getattr(pose.orientation, axis) for axis in "xyzw"])


def _completed_pass(path, position, number):
    path = Path(path).resolve(strict=True)
    with path.open() as stream:
        header = stream.readline().strip()
        result = stream.readline().strip()
    if (header != "WELD FEEDBACK LOG"
            or not (result == "result=completed" or result.startswith("result=completed_with_warning:"))):
        raise ValueError(f"완료된 용접 기록이 필요합니다 · {path.name}")
    sections = read_weld_log_sections(path)
    fields = sections["execution_conditions"]
    if fields["welding_position"] != position or fields.get("fake_arc") != "False":
        raise ValueError(f"{position} 실용접 기록이 필요합니다 · {path.name}")
    recovered = read_last_execution_settings(path)
    motion = recovered["motion"]
    if bool(motion["weld_weave_enabled"]) != (number == 2):
        raise ValueError(f"{position} P{number}의 루트·캡 조건을 확인하세요 · {path.name}")
    teaching, _ = read_teaching_and_touch_snapshot(path)
    states = {}
    for name in NAMES:
        row = teaching[name]
        state = row["joint_state"]
        pose = row["tcp_pose_world"]
        data = dict(group=row["planning_group"], names=state["names"], positions=state["positions_rad"],
                    position_m=[pose["position_m"][axis] for axis in "xyz"],
                    orientation_xyzw=[pose["orientation_xyzw"][axis] for axis in "xyzw"])
        state_pose(data)
        states[name] = data
    step, = (key.removesuffix(".weld_scenario_stage") for key, value in fields.items()
             if key.startswith("steps[") and key.endswith(".weld_scenario_stage") and value == "weld_motion")
    if not any(".start_touch_probe." in key for key in fields):
        raise ValueError(f"Traverse 실행 기록이 빠져 있습니다 · {path.name}")
    direction = [fields.get(f"{step}.weld_weave_transverse_vector[{i}]") for i in range(3)]
    return dict(source=source_record(path), completion=result.removeprefix("result="), states=states,
                settings=validate_digital_weld_settings(recovered["settings"]),
                scenario={key: motion[f"weld_{key}"] for key in SCENARIO_FIELDS},
                velocity_percent=motion["gui_velocity_percent"],
                tcp_speed_m_s=motion["gui_tcp_speed_mm_s"] * .001 if motion["gui_speed_mode"] == "tcp" else 0.,
                interpolation_step_mm=float(fields["gui_interpolation_step_mm"]),
                seam_orientation_mode=fields["seam_orientation_mode"],
                fixed_tilt_deg=[motion[f"weld_fixed_tilt_{axis}_deg"] for axis in "xyz"],
                arc_on_delay_s=float(fields["weld_arc_on_delay_s"]),
                weave_acceleration_factor=float(fields.get(f"{step}.weave_acceleration_factor", 1.)),
                weave_direction=[float(value) for value in direction] if all(value is not None for value in direction)
                else None)


def import_program(path, logs, laser_session, view_scans):
    """Freeze the four confirmed production passes and the cell transitions."""
    path = Path(path)
    joints = {}
    for position, joint in JOINTS.items():
        files = HBeamFiles(Path(laser_session), joint)
        placement = read_report(files.placement)
        if placement.get("joint") != joint or not files.placement_matches_teach():
            raise ValueError(f"{position} 레이저 교시의 배치 계산을 먼저 확인하세요.")
        family, yaw = _touch_view(view_scans[position])
        joints[position] = dict(passes={str(k): _completed_pass(logs[(position, k)], position, k) for k in (1, 2)},
                                scan_reference=load_scan_postures(position)["poses"]["reference"]["joint_state"],
                                scan_reference_source=source_record(scan_postures_path(position)),
                                placement=placement, placement_source=source_record(files.placement),
                                view=dict(arm_configuration=family, tool_yaw_along_SE=yaw),
                                view_source=source_record(view_scans[position]))
    cleaner, cleaner_source = cleaner_from_teaching(joints["1G"]["passes"]["1"]["velocity_percent"])
    stages = [[s.kind, s.position, s.k] for s in production.STAGES]
    programme = dict(schema=SCHEMA, stages=stages, positions=joints, cleaner=cleaner,
                     wire_tcp_m=stickout_tip_tcp_m().tolist(),
                     cleaner_source=cleaner_source)
    for position in joints:
        for record in joints[position]["passes"].values():
            build_pass(position, record, record["states"])
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_yaml(path, programme, allow_unicode=True)
    return path


def cleaner_folder():
    return teaching_config_dir() / "torch_cleaner_teaching_hbeam"


def cleaner_from_teaching(velocity_percent, folder=None):
    """The cutter part of the H-beam cleaner teaching (Torch Cleaner tab, HBEAM), read now: a re-taught cleaner applies
    on the next run without re-importing the programme (operator 2026-11-28, cleaner re-taught after the H-beam moved)."""
    folder = Path(folder or cleaner_folder())
    cleaner = []
    for row in build_cleaner_sequence_steps(folder, cleaner_cut_only_tokens(load_cleaner_order(folder)),
                                            velocity_percent, load_initial_state_yaml):
        k = dict(row)
        if k["type"] == "named_pose":
            pose = k.pop("tcp_pose")
            k["tcp_pose"] = state_data(k["planning_group"], k["joint_names"], k["positions"], pose) if pose else None
            k["joint_names"], k["positions"] = list(k["joint_names"]), list(k["positions"])
        cleaner.append(k)
    return cleaner, source_record(folder / "sequence.yaml")


def load_program(path=None, *, stickout_path=None, cleaner_path=None):
    """The frozen programme; its wire is the Connection tab's current stick-out (operator 2026-11-28 "앞으로 이건
    connection tab의 길이에 따라"), not the length frozen at import."""
    path = path or program_path()
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or set(doc["positions"]) != set(JOINTS):
        raise ValueError(f"홍익 H형강 개발용 시퀀스를 읽을 수 없습니다 · {path.name}")
    doc["wire_tcp_m"] = stickout_tip_tcp_m(stickout_path).tolist()
    doc["cleaner"], doc["cleaner_source"] = cleaner_from_teaching(
        doc["positions"]["1G"]["passes"]["1"]["velocity_percent"], cleaner_path)
    return doc


def _apply_root_approach(rows, poses, plan, noncontact):
    from construct_robot.application.hongik_hbeam_root_approach import require_routes

    if plan["noncontact"] is not noncontact:
        raise ValueError("1G P1 접근 계획과 현재 실행 모드가 다릅니다.")
    routes = require_routes(plan)
    stages = {row["weld_scenario_stage"]: row for row in rows}
    weld = stages["weld_motion"]
    for end, weld_pose in zip(("start", "goal"), (weld["points"][0], weld["points"][-1]), strict=True):
        nominal = _pose_from_transform(np.asarray(routes[end]["nominal"]))
        distance = np.linalg.norm([getattr(nominal.position, a) - getattr(weld_pose.position, a) for a in "xyz"])
        if distance > 1e-6 or quaternion_angular_distance(nominal.orientation, weld_pose.orientation) > 1e-5:
            raise ValueError(f"1G P1 {end.upper()} 접근 목표와 용접 자세가 다릅니다.")

    def transit(end):
        return tuple(_pose_from_transform(np.asarray(p)) for p in routes[end]["transit"])

    start = routes["start"]
    wait = stages["start_wait"]
    group, names, joints, pose = poses[start["anchor"]]
    wait.update(planning_group=group, joint_names=names, positions=joints, tcp_pose=pose,
                pose_label="1G P1 접근 Initial", use_joint_planning=True)
    contact = stages["start_contact"]
    safe = stages.get("start_safe")
    if safe is None:
        slot = contact["parallel_slot"]
        for row in rows:
            if row["parallel_slot"] >= slot:
                row["parallel_slot"] += 1
        safe = dict(contact, weld_scenario_stage="start_safe", parallel_slot=slot, role="safe_approach")
        for key in ("start_touch_probe", "start_touch_nominal"):
            safe.pop(key, None)
        rows.insert(rows.index(contact), safe)
    approach = transit("start")
    safe.update(points=approach, path_kind="hongik_1g_opening_transfer", root_opening_transfer=True,
                interpolation_step=.001, tcp_speed_m_s=0., collision_checking=True,
                touch_guard=False, continue_after_touch=False, allow_initial_touch_motion=False)
    near = _pose_from_transform(np.asarray(start["near"]))
    travel = np.linalg.norm([getattr(near.position, a) - getattr(approach[-1].position, a) for a in "xyz"])
    contact.update(points=(approach[-1], near), path_kind="hongik_1g_opening_descent",
                   interpolation_step=.001, tcp_speed_m_s=ROOT_APPROACH_SPEED_M_S if travel > 1e-6 else 0.,
                   collision_checking=True, touch_guard=not noncontact, capture_touch_joint_edge=True,
                   continue_after_touch=not noncontact, accept_initial_touch=False, allow_initial_touch_motion=False)
    if not noncontact:
        contact.update(hbeam_scan_entry=True, start_touch_nominal=weld["points"][0])
        contact["start_touch_probe"] = dict(contact["start_touch_probe"], max_descent_m=start["probe_depth_m"])
    stages["goal_wait"].update(type="motion", points=tuple(reversed(transit("goal"))),
                               path_kind="hongik_1g_opening_exit", interpolation_step=.001,
                               hbeam_scan_exit=True, collision_checking=True)
    # The old near-column weld WAIT is replaced by the checked transfer from Initial.
    return [row for row in rows if row.get("weld_scenario_stage") != "weld_wait"]


def build_pass(position, record, states, *, weave_direction=None, resolve_ik=False, noncontact=False,
               root_approach=None, scan_target=None):
    """Run the same Build Weld Scenario and Traverse factories on local inputs."""
    poses = {name: state_pose(states[name]) for name in NAMES}
    validate_taught_weld_layout(poses)
    endpoints = resolve_weld_endpoints(poses, start_is_sensed=False, goal_is_sensed=False,
                                       sensed_endpoints={})
    policy = start_touch_policy(position)
    scenario = dict(record["scenario"])
    web_clearance = noncontact and position == "3G" and scan_target is None
    if noncontact:
        # Keep the calibrated path and torch angles, with the recipe's safe
        # approach clearance in the direction opposite to Traverse.
        entry = root_approach if root_approach is not None else scan_target
        up = entry["normal_world"] if entry is not None else search_up(policy)
        clearance = float(scenario["safe_approach_mm"]) * .001
        if web_clearance or scan_target is not None:
            # Keep the approach and exit out of the recessed web as well.
            for name in WAIT_NODES.values():
                group, names, joints, pose = poses[name]
                poses[name] = group, names, joints, _moved(pose, up, clearance)
        endpoints = replace(endpoints, start_wait=poses[WAIT_NODES["start"]],
                            start=_moved(endpoints.start, up, clearance),
                            goal=_moved(endpoints.goal, up, clearance))
    scenario["weld_tcp_speed_mm_s"] = scenario.pop("tcp_speed_mm_s")
    inp = WeldScenarioInput(endpoints=endpoints, goal_wait=poses["weld_goal_wait"], finish=poses["weld_finish"],
                            weld_wait=poses["weld_wait"], settings=deepcopy(record["settings"]), corner_touch_count=2,
                            touch_io_backend="fastech_ethernet", touch_output_port=0,
                            arc_on_delay_s=record["arc_on_delay_s"],
                            weave_transverse_vector=record["weave_direction"] if weave_direction is None else weave_direction,
                            weave_circle_plane="travel" if position == "3G" else "cross_section",
                            weave_acceleration_factor=record["weave_acceleration_factor"], **scenario)
    motion = WeldStepMotionInput(record["velocity_percent"], record["tcp_speed_m_s"], record["interpolation_step_mm"],
                                 record["seam_orientation_mode"], *record["fixed_tilt_deg"])
    rows = build_weld_scenario(inp, motion).steps
    if not noncontact:
        configure_start_touch(rows, policy)
    if web_clearance:
        for row in rows:
            if row["type"] == "named_pose" and row.get("pose_name") in WAIT_NODES.values():
                # The saved joints describe a near-wall pose. Use a checked
                # Cartesian move to reach the translated clearance pose.
                row.update(sensed_motion_step((row["tcp_pose"],), "hbeam_web_clearance_wait",
                                              row["parallel_slot"], motion, touch_guard=True),
                           tcp_speed_m_s=0., collision_checking=True, continue_after_touch=False)
    if root_approach is not None:
        rows = _apply_root_approach(rows, poses, root_approach, noncontact)
    if scan_target is not None:
        if not noncontact:
            rows = configure_weld_entry(rows, scan_target)
        rows = [row for row in rows if row.get("weld_scenario_stage") != "weld_wait"]
        resolve_ik = True
    rows[0]["keep_moveit_collision_checking"] = True
    if resolve_ik:
        for row in rows:
            if row.get("type") == "named_pose" and row.get("pose_name") in (
                    "weld_start_wait", "weld_goal_wait", *(("weld_finish",) if scan_target is not None else ())):
                row["resolve_target_tcp_ik"] = True
    return rows


def cleaner_rows(programme, scale):
    rows = deepcopy(programme["cleaner"])
    for row in rows:
        if row["type"] == "named_pose":
            row["velocity_scale"] = scale
            if row["tcp_pose"] is not None:
                row["tcp_pose"] = state_pose(row["tcp_pose"])[3]
    return rows
