"""3G touch correction of P1 (groove_touch_3g): geometry, file rewrite and a simulated touch run."""

import copy
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from construct_robot.application import groove_touch_3g as gt

NAMES = [f"right_manipulator_joint{i}" for i in range(1, 7)]
START = np.array([0.0003, -1.7872, 0.8671])
GOAL = np.array([-0.0012, -1.7841, 1.0670])
QUAT = [-0.247, -0.5907, 0.768, 0.0142]


def _pose(xyz):
    return {"planning_group": "right_manipulator",
            "joint_state": {"names": NAMES, "positions_rad": [0.3] * 6},
            "tcp_pose_world": {"position_m": dict(zip("xyz", (float(v) for v in xyz))),
                               "orientation_xyzw": dict(zip("xyzw", QUAT))}}


def make_folder(tmp_path, bevel_sign_w=1):
    scan = tmp_path / "scan"
    (scan / "hongik_estimate").mkdir(parents=True)
    # standing plate: seam up World +Z, plate normal World +Y (toward the robot); w = n x u = +X, bevel on +w
    json.dump({"estimator": "kiro", "u": [0, 0, 1], "n_plate": [0, 1, 0], "bevel_sign_w": bevel_sign_w},
              open(scan / "hongik_estimate" / "estimate.json", "w"))
    folder = tmp_path / "scan_four_pass_x_3G"
    folder.mkdir()
    up = np.array([0, 1.0, 0])
    poses = {"weld_start": START, "weld_start_wait": START + up * .005, "weld_wait": START + up * .1,
             "weld_end": GOAL, "weld_goal_wait": GOAL + up * .005, "weld_finish": GOAL + up * .1}
    doc = {"schema": "construct_robot_pass_teaching_v1", "pass": 1, "requires_ik": True,
           "poses": {k: _pose(v) for k, v in poses.items()},
           "generated_from": {"scan": str(scan), "weld_position": "3G"}}
    for k in (1, 2):
        (folder / f"pass_{k}.yaml").write_text(yaml.safe_dump(dict(doc, **{"pass": k}), sort_keys=False))
    return folder


def test_wall_direction_is_world_minus_x_and_checked(tmp_path):
    folder = make_folder(tmp_path)
    _doc, est, _scan = gt.load_pass(folder)
    np.testing.assert_allclose(gt.wall_direction(est), [-1, 0, 0], atol=1e-12)
    with pytest.raises(ValueError, match="World -X"):
        gt.wall_direction(dict(est, bevel_sign_w=-1))            # wall toward +X: not this specimen


def test_corrected_end_floor_height_and_2_5_mm_from_the_wall():
    """Operator 2026-11-12: wire centre 2.5 mm (nominal gap / 2) off the wall; the wall contact's centre is 0.55 mm
    off it (3G torch tilt)."""
    lateral = np.array([-1.0, 0, 0])
    floor = START + np.array([0, -0.0008, 0])
    wall = START + np.array([-0.0030, 0.0002, 0.0001])          # contact centre 3.0 mm wall-ward of the scanned end
    tcp, dz, side = gt.corrected_end(START, floor, wall, lateral)
    assert dz == pytest.approx(-0.0008) and side == pytest.approx(0.00105)
    np.testing.assert_allclose(tcp, START + [-0.00105, -0.0008, 0], atol=1e-12)   # along the seam unchanged
    with pytest.raises(ValueError, match="exceeds"):
        gt.corrected_end(START, floor, START + [-0.0055, 0, 0], lateral)


def test_write_rewrites_only_pass_1_and_keeps_a_backup(tmp_path):
    folder = make_folder(tmp_path)
    before2 = (folder / "pass_2.yaml").read_text()
    s, g = START + [-0.001, -0.0005, 0], GOAL + [-0.0012, 0.0003, 0]
    gt.write_corrected_pass(folder, {"start": {"tcp": s.tolist(), "height_change_m": -0.0005},
                                     "goal": {"tcp": g.tolist(), "height_change_m": 0.0003}}, stamp="T")
    doc = yaml.safe_load((folder / "pass_1.yaml").read_text())
    xyz = {n: gt._pose_xyz(doc["poses"][n]["tcp_pose_world"]) for n in doc["poses"]}
    np.testing.assert_allclose(xyz["weld_start"], s)
    np.testing.assert_allclose(xyz["weld_start_wait"], s + [0, .005, 0])
    np.testing.assert_allclose(xyz["weld_wait"], s + [0, .1, 0])
    np.testing.assert_allclose(xyz["weld_end"], g)
    np.testing.assert_allclose(xyz["weld_finish"], g + [0, .1, 0])
    assert doc["generated_from"]["touch_correction"]["start"]["height_change_m"] == -0.0005
    assert (folder / "touch_backup" / "pass_1_before_touch_T.yaml").is_file()
    assert (folder / "pass_2.yaml").read_text() == before2


class FakeNode:
    """Straight-line robot in a groove: the floor floor_offset (World y) off the scanned START-GOAL line, the 90 deg
    face at World x = wall_x."""

    def __init__(self, floor_offset, wall_x, start_xyz):
        from geometry_msgs.msg import Pose
        self.Pose = Pose
        self.pos = np.asarray(start_xyz, float)
        self.floor_offset, self.wall_x = floor_offset, wall_x
        self.node_touch_input_states = {"right": False}
        self.touch_guard_triggered, self.touch_guard_stop_complete = threading.Event(), threading.Event()
        self.touch_guard_stop_success, self.touch_guard_edge_pose = False, None
        self.motions, self.searches = [], []

    def _pose(self, xyz):
        p = self.Pose()
        p.position.x, p.position.y, p.position.z = (float(v) for v in xyz)
        p.orientation.w = 1.0
        return p

    def _current_tcp_pose(self, _group):
        return self._pose(self.pos)

    def floor_y(self, z):
        return START[1] + (GOAL[1] - START[1]) * (z - START[2]) / (GOAL[2] - START[2]) + self.floor_offset

    def _contact(self, xyz):
        return xyz[1] <= self.floor_y(xyz[2]) + 1e-12 or xyz[0] <= self.wall_x + 1e-12

    def cancel_active_motion(self):
        pass

    def run_sequence_named_pose(self, step, execute):
        self.motions.append(("named", step["pose_name"]))
        if execute:
            p = step["tcp_pose"].position
            self.pos = np.array([p.x, p.y, p.z])
        return True, "named ok"

    def run_sequence_cartesian_motion(self, motion, execute):
        self.motions.append(("line", motion["path_kind"]))
        target = motion["points"][-1].position
        target = np.array([target.x, target.y, target.z])
        if motion["path_kind"].endswith("wall search"):
            self.searches.append((motion["path_kind"], float(self.pos[1] - self.floor_y(self.pos[2]))))
        if motion["touch_guard"]:
            self.touch_guard_triggered.clear()
            self.touch_guard_stop_complete.clear()
            self.touch_guard_stop_success, self.touch_guard_edge_pose = False, None
            if self.node_touch_input_states["right"]:
                return False, "already ON"
        start = self.pos.copy()
        for t in np.linspace(0, 1, 4001)[1:]:
            here = start + (target - start) * t
            if motion["touch_guard"] and self._contact(here) and not self._contact(start):
                self.pos = here
                self.node_touch_input_states["right"] = True
                self.touch_guard_edge_pose = self._pose(here)
                self.touch_guard_triggered.set()
                self.touch_guard_stop_complete.set()
                self.touch_guard_stop_success = True
                return bool(motion["continue_after_touch"]), "touched"
        self.pos = target
        self.node_touch_input_states["right"] = bool(self._contact(target))
        return True, "arrived"


def make_host(node):
    outputs = []
    status = {"arc_ack": False, "wcr_detected": False, "feedback_current_a": 0, "wire_feed_m_min": 0}
    client = SimpleNamespace(connected=True, latest_status=lambda: dict(status, timestamp_monotonic=__import__(
        "time").monotonic()))
    host = SimpleNamespace(node=node, fastech_connected=True, hicomm_client=client, sequence_stop_requested=False,
                           welding_position="1G", logs=[], outputs=outputs)
    host._set_fastech_output_sync = lambda ch, on: (outputs.append((ch, on)), (True, "ok"))[1]
    host._interruptible_wait = lambda s: True
    host.post = lambda fn, *a: fn(*a)
    host.log = host.logs.append
    return host


def test_simulated_touch_run_rewrites_p1(tmp_path):
    folder = make_folder(tmp_path)
    # real floor 0.8 mm below the scanned ends; the wall (wire surface contact) at World x = -1.7 mm
    node = FakeNode(floor_offset=-0.0008, wall_x=-0.0017, start_xyz=[0, -1.6, 0.6])
    host = make_host(node)
    step = gt.build_step(folder, 0.3)
    ok, message = gt.run(host, step, True)
    assert ok, message
    doc = yaml.safe_load((folder / "pass_1.yaml").read_text())
    s = gt._pose_xyz(doc["poses"]["weld_start"]["tcp_pose_world"])
    g = gt._pose_xyz(doc["poses"]["weld_end"]["tcp_pose_world"])
    # wire centre 2.5 mm off the wall: the contact centre (0.55 mm off it) + 1.95 mm; floor height; z as scanned
    np.testing.assert_allclose(s, [-0.0017 + 0.00195, START[1] - 0.0008, START[2]], atol=2e-6)
    np.testing.assert_allclose(g, [-0.0017 + 0.00195, GOAL[1] - 0.0008, GOAL[2]], atol=2e-6)
    lifts = [m for m in node.searches if m[0].endswith("wall search")]
    assert lifts and all(h == pytest.approx(gt.WALL_SEARCH_LIFT_M, abs=1e-9) for _k, h in lifts)
    kinds = [k for _t, k in node.motions]
    assert kinds.index("3G touch · goal floor search") < kinds.index("3G touch · start floor search")
    assert host.outputs[0] == (0, True) and host.outputs[-1] == (0, True)      # left ON (operator 11-12)
    assert node.pos[1] == pytest.approx(s[1] + 0.1, abs=1e-9)                # ends at the new start weld wait


def test_contact_above_the_floor_stops_and_keeps_p1(tmp_path):
    folder = make_folder(tmp_path)
    before = (folder / "pass_1.yaml").read_text()
    node = FakeNode(floor_offset=0.006, wall_x=-0.0017, start_xyz=[0, -1.6, 0.6])  # 6 mm high: not the floor
    host = make_host(node)
    ok, message = gt.run(host, gt.build_step(folder, 0.3), True)
    assert not ok and "not the root floor" in message and "P1 unchanged" in message
    assert (folder / "pass_1.yaml").read_text() == before
    assert host.outputs[-1] == (0, True)                                     # left ON after a stop as well


def test_no_wall_within_the_search_stops(tmp_path):
    folder = make_folder(tmp_path)
    before = (folder / "pass_1.yaml").read_text()
    node = FakeNode(floor_offset=-0.0005, wall_x=-0.010, start_xyz=[0, -1.6, 0.6])
    ok, message = gt.run(make_host(node), gt.build_step(folder, 0.3), True)
    assert not ok and "no confirmed contact" in message
    assert (folder / "pass_1.yaml").read_text() == before


def test_plan_does_not_move(tmp_path):
    folder = make_folder(tmp_path)
    node = FakeNode(floor_offset=-0.2, wall_x=-1.0, start_xyz=[0, -1.6, 0.6])
    host = make_host(node)
    ok, message = gt.run(host, gt.build_step(folder, 0.3), False)
    assert ok and "no motion" in message and node.motions == [("named", "weld_finish")]
    assert host.outputs == [] and np.allclose(node.pos, [0, -1.6, 0.6])


def test_turned_plate_searches_and_waits_along_its_normal(tmp_path):
    """A specimen turned 10 deg about World Z: the floor search, the waits and the wall search follow the scanned
    plate normal (wait -> end parallel to the 90 deg face)."""
    folder = make_folder(tmp_path)
    est_path = tmp_path / "scan" / "hongik_estimate" / "estimate.json"
    a = np.radians(10.0)
    n = [float(np.sin(a)), float(np.cos(a)), 0.0]
    json.dump({"estimator": "kiro", "u": [0, 0, 1], "n_plate": n, "bevel_sign_w": 1}, open(est_path, "w"))
    _doc, est, _scan = gt.load_pass(folder)
    np.testing.assert_allclose(gt.plate_up(est), n, atol=1e-12)
    lateral = gt.wall_direction(est)
    assert abs(lateral @ n) < 1e-12 and lateral[0] < -0.98
    step = gt.build_step(folder, 0.3)
    np.testing.assert_allclose(step["up_world"], n, atol=1e-12)
    s = START + [-0.001, -0.0005, 0]
    gt.write_corrected_pass(folder, {"start": {"tcp": s.tolist()}, "goal": {"tcp": GOAL.tolist()}}, stamp="T",
                            up=np.array(n))
    doc = yaml.safe_load((folder / "pass_1.yaml").read_text())
    np.testing.assert_allclose(gt._pose_xyz(doc["poses"]["weld_start_wait"]["tcp_pose_world"]) - s,
                               np.array(n) * gt.WAIT_LIFT_M, atol=1e-12)


def test_floor_2_mm_above_the_scan_is_still_the_floor(tmp_path):
    """2026-11-12 18:2x: the touched floor lay 2.08 mm above the scanned START (wire stick-out); accepted (< 3 mm)."""
    folder = make_folder(tmp_path)
    node = FakeNode(floor_offset=0.00208, wall_x=-0.0017, start_xyz=[0, -1.6, 0.6])
    ok, message = gt.run(make_host(node), gt.build_step(folder, 0.3), True)
    assert ok, message
    doc = yaml.safe_load((folder / "pass_1.yaml").read_text())
    s = gt._pose_xyz(doc["poses"]["weld_start"]["tcp_pose_world"])
    assert s[1] == pytest.approx(START[1] + 0.00208, abs=2e-6)


def test_floor_3_4_mm_above_the_scan_is_still_the_floor_and_the_pass_is_applied(tmp_path):
    """2026-11-12 19:18: the goal floor lay 3.38 mm above the predicted floor (wire stick-out moved with the torch
    cable) - refused at 3 mm then. Accepted now (< 5.5 mm, searched from 7 mm above), and in the 3G task the touched
    P1 is loaded and applied at once (Load Selected Pass)."""
    from unittest.mock import Mock
    folder = make_folder(tmp_path)
    node = FakeNode(floor_offset=0.00338, wall_x=-0.0017, start_xyz=[0, -1.6, 0.6])
    host = make_host(node)
    host.welding_position = "3G"
    host.load_scan_pass_3g, host.error = Mock(return_value=True), Mock()
    ok, message = gt.run(host, gt.build_step(folder, 0.3), True)
    assert ok, message
    s = gt._pose_xyz(yaml.safe_load((folder / "pass_1.yaml").read_text())["poses"]["weld_start"]["tcp_pose_world"])
    assert s[1] == pytest.approx(START[1] + 0.00338, abs=2e-6)
    host.load_scan_pass_3g.assert_called_once_with(str(folder), 1)
    waits = [k for _t, k in node.motions if k.endswith(" wait")]
    assert waits[:2] == ["3G touch · goal wait", "3G touch · start wait"] or "3G touch · goal wait" in waits


def make_later_folder(tmp_path, k=2, across=0.002, rise=0.003):
    """A folder whose pass k sits `across` toward the bevel (+X) and `rise` above P1 (on the root bead)."""
    folder = make_folder(tmp_path)
    doc = yaml.safe_load((folder / f"pass_{k}.yaml").read_text())
    for entry in doc["poses"].values():
        position = entry["tcp_pose_world"]["position_m"]
        position["x"] += across
        position["y"] += rise
    (folder / f"pass_{k}.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
    return folder


@pytest.mark.parametrize("wall_x, found", [(-0.0017, True), (-0.010, False)])
def test_later_pass_touches_the_wall_beside_and_the_bead_under_it(tmp_path, wall_x, found):
    """Operator 2026-11-12 20:2x, P2: the wall-side probe at P1's place (bead surface, 2.5 mm up, the wall) shifts the
    pass sideways by the wall found vs the scan's; the bead under the pass end gives its height. No wall within the
    search (filled groove): sideways as scanned, height only."""
    folder = make_later_folder(tmp_path)
    before1 = (folder / "pass_1.yaml").read_text()
    # the bead surface 2.5 mm above P1's ends (P2 predicted 3 mm above them: 0.5 mm lower than predicted)
    node = FakeNode(floor_offset=0.0025, wall_x=wall_x, start_xyz=[0, -1.6, 0.6])
    host = make_host(node)
    step = gt.build_step(folder, 0.3, k=2)
    assert step["pass"] == 2 and step["wall_side_reference"]["start"] == pytest.approx(START.tolist())
    ok, message = gt.run(host, step, True)
    assert ok, message
    doc = yaml.safe_load((folder / "pass_2.yaml").read_text())
    s = gt._pose_xyz(doc["poses"]["weld_start"]["tcp_pose_world"])
    g = gt._pose_xyz(doc["poses"]["weld_end"]["tcp_pose_world"])
    # the side shift (toward the wall = -X) per end: the wall contact centre vs P1 + 1.95 mm (wall + 2.5 - 0.55);
    # the fake wall is the plane X = wall_x, P1 at START / GOAL X -> start +0.05 mm, goal -1.45 mm
    shift = {end: ((p1[0] - wall_x) - 0.00195) if found else 0.0 for end, p1 in (("start", START), ("goal", GOAL))}
    np.testing.assert_allclose(s, [START[0] + 0.002 - shift["start"], START[1] + 0.0025, START[2]], atol=2e-6)
    np.testing.assert_allclose(g, [GOAL[0] + 0.002 - shift["goal"], GOAL[1] + 0.0025, GOAL[2]], atol=2e-6)
    record = doc["generated_from"]["touch_correction"]
    assert record["pass"] == 2 and record["start"]["wall_found"] is found
    assert (folder / "pass_1.yaml").read_text() == before1                         # P1 untouched
    kinds = [kind for _t, kind in node.motions]
    assert "3G touch · goal wall-side surface search" in kinds and "3G touch · start pass surface search" in kinds
    assert ("no wall" in message) is (not found)
    assert host.outputs[-1] == (0, True)


def test_later_pass_wall_far_off_the_scan_stops(tmp_path):
    folder = make_later_folder(tmp_path)
    before = (folder / "pass_2.yaml").read_text()
    node = FakeNode(floor_offset=0.0025, wall_x=-0.0052, start_xyz=[0, -1.6, 0.6])   # 3.55 mm off the scan's wall
    ok, message = gt.run(make_host(node), gt.build_step(folder, 0.3, k=2), True)
    assert not ok and "off the scan" in message and "P2 unchanged" in message
    assert (folder / "pass_2.yaml").read_text() == before
