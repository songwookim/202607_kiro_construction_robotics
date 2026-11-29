"""3G multipass pass postures: orientation-only targets for the taught weld states (no robot)."""

import copy
import math

import pytest
import yaml
from geometry_msgs.msg import Pose

from construct_robot.application import pass_postures as pp


def pose(q, xyz=(0.01, -1.85, 1.1)):
    p = Pose()
    p.position.x, p.position.y, p.position.z = xyz
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = q
    return p


ROOT_Q = (-0.2620, -0.6360, 0.7247, 0.0412)
FILL_Q = (-0.2486, -0.6405, 0.7263, 0.0219)


def norm(q):
    n = math.sqrt(sum(v * v for v in q))
    return tuple(v / n for v in q)


def write_posture(folder, name, q, states=pp.POSTURE_STATES):
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"states": {s: {"tcp_pose_world": {"position_m": {"x": 9, "y": 9, "z": 9},
                                             "orientation_xyzw": dict(zip("xyzw", q))}} for s in states}}
    (folder / f"{name}_20261111-2204.yaml").write_text(yaml.safe_dump(doc))


def test_targets_take_only_the_orientation_and_seed_from_stored_joints(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    write_posture(tmp_path / "3G" / "pass_postures", "fill", norm(FILL_Q))
    posture = pp.load_pass_posture("3G", "fill")
    names = tuple(f"j{i}" for i in range(6))
    taught = {s: ("right_manipulator", names, tuple(range(6)), pose(norm(ROOT_Q), (0.01 * i, -1.85, 1.1)))
              for i, s in enumerate(pp.POSTURE_STATES)}
    taught["robot_start"] = ("right_manipulator", names, (0,) * 6, pose(norm(ROOT_Q)))
    targets = pp.posture_targets(taught, posture)
    assert [t[0] for t in targets] == list(pp.POSTURE_STATES)            # robot_start is never re-oriented
    for i, (state, group, target, joint_names, seed, change) in enumerate(targets):
        assert (target.position.x, target.position.y, target.position.z) == (0.01 * i, -1.85, 1.1)
        assert (target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w) == \
            pytest.approx(norm(FILL_Q))
        assert seed == tuple(range(6)) and joint_names == names and group == "right_manipulator"
        assert change == pytest.approx(2.75, abs=0.2)
    # the taught poses themselves are untouched (IK success replaces them)
    assert taught["weld_start"][3].orientation.w == pytest.approx(norm(ROOT_Q)[3])
    # already in the posture: nothing to do
    same = {s: (g, n, q, copy.deepcopy(t)) for s, g, t, n, q, _c in targets}
    assert pp.posture_targets(same, posture) == []


def test_missing_or_bad_posture_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    with pytest.raises(ValueError, match="no cap posture"):
        pp.load_pass_posture("3G", "cap")
    write_posture(tmp_path / "3G" / "pass_postures", "cap", (0.0, 0.0, 0.0, 2.0))
    with pytest.raises(ValueError, match="unit quaternion"):
        pp.load_pass_posture("3G", "cap")


def test_newest_posture_file_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    folder = tmp_path / "3G" / "pass_postures"
    write_posture(folder, "root", norm(ROOT_Q))
    (folder / "root_20261112-0900.yaml").write_text((folder / "root_20261111-2204.yaml").read_text())
    assert pp.posture_file("3G", "root").name == "root_20261112-0900.yaml"
    assert pp.POSTURE_NAMES_3G == {1: "root", 2: "fill", 3: "cap"}


def test_posture_names_per_task():
    assert [pp.posture_name("3G", k) for k in (1, 2, 3, 4)] == ["root", "fill", "cap", None]
    assert [pp.posture_name("1G", k) for k in (1, 2, 3, 4)] == ["pass1", "pass2", "pass3", "pass4"]
    assert [pp.posture_name("1G", k, "hbeam") for k in (1, 2, 3)] == ["hbeam_p1", "hbeam_p2", None]   # 1G: two passes
    # H-beam 3G: root + cap only (operator 2026-11-23)
    assert [pp.posture_name("3G", k, "hbeam") for k in (1, 2, 3)] == ["hbeam_p1", "hbeam_p2", None]


def test_teaching_after_apply_writes_a_new_posture_file_that_the_next_apply_loads(tmp_path, monkeypatch):
    import datetime as dt
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    folder = tmp_path / "3G" / "pass_postures"
    write_posture(folder, "cap", norm(FILL_Q))                       # cap_20261111-2204.yaml (minute stamp)
    names = tuple(f"j{i}" for i in range(6))
    when = dt.datetime(2026, 11, 12, 1, 30, 5, tzinfo=dt.timezone.utc)
    new_j = pose(norm(ROOT_Q), (0.0062, -1.8622, 1.1709))
    first = pp.record_posture_state("3G", "cap", "weld_end", "right_manipulator", names, range(6), new_j, now=when)
    assert first.name == "cap_20261112-013005.yaml" and pp.posture_file("3G", "cap") == first
    doc = yaml.safe_load(first.read_text())
    assert doc["derived_from"] == "cap_20261111-2204.yaml" and doc["taught"]["weld_end"].startswith("2026-11-12")
    assert set(doc["states"]) == set(pp.POSTURE_STATES)                # the other states carried over
    # the next capture in the same session updates that file instead of adding another
    second = pp.record_posture_state("3G", "cap", "weld_start", "right_manipulator", names, range(6),
                                     pose(norm(ROOT_Q)), session_file=first, now=when)
    assert second == first and len(list(folder.glob("cap_*.yaml"))) == 2
    loaded = pp.load_pass_posture("3G", "cap")
    assert loaded["source"] == first
    assert loaded["orientations"]["weld_end"] == pytest.approx(norm(ROOT_Q))
    assert loaded["orientations"]["weld_goal_wait"] == pytest.approx(norm(FILL_Q))   # untouched state kept
    with pytest.raises(ValueError, match="not a posture state"):
        pp.record_posture_state("3G", "cap", "robot_start", "right_manipulator", names, range(6), new_j)


def test_gui_records_only_after_an_apply_in_the_same_task(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui import weld_action_gui as gui_module
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    write_posture(tmp_path / "3G" / "pass_postures", "fill", norm(FILL_Q))
    calls = []
    monkeypatch.setattr(gui_module, "record_posture_state",
                        lambda *a, **k: calls.append((a, k)) or (tmp_path / "fill_new.yaml"))
    host = SimpleNamespace(welding_position="3G", log=Mock(), error=Mock())
    record = gui_module.WeldActionGui._record_pass_posture
    names = tuple(f"j{i}" for i in range(6))
    record(host, "weld_end", "right_manipulator", names, range(6), pose(norm(ROOT_Q)))
    assert calls == []                                                   # no Apply yet
    host._active_pass_posture = {"position": "3G", "name": "fill", "file": None}
    record(host, "robot_start", "right_manipulator", names, range(6), pose(norm(ROOT_Q)))
    assert calls == []                                                   # not a weld state
    record(host, "weld_end", "right_manipulator", names, range(6), pose(norm(ROOT_Q)))
    record(host, "weld_start_wait", "right_manipulator", names, range(6), pose(norm(ROOT_Q)))
    assert [c[0][2] for c in calls] == ["weld_end", "weld_start_wait"]
    assert calls[0][1]["session_file"] is None and calls[1][1]["session_file"] == tmp_path / "fill_new.yaml"
    host.welding_position = "1G"
    record(host, "weld_end", "right_manipulator", names, range(6), pose(norm(ROOT_Q)))
    assert len(calls) == 2                                               # another task: untouched


def test_hbeam_apply_restores_the_full_taught_poses(tmp_path, monkeypatch):
    """Operator 2026-11-23: H-beam Apply P1 brings back the pass's taught weld places (position + orientation)."""
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    folder = tmp_path / "1G" / "pass_postures"
    folder.mkdir(parents=True)
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    q = norm(ROOT_Q)
    states = {}
    for i, state in enumerate(pp.POSTURE_STATES):
        states[state] = {"planning_group": "right_manipulator",
                         "joint_state": {"names": names, "positions_rad": [0.1 * i] * 6},
                         "tcp_pose_world": {"position_m": {"x": 0.1 + i * 0.01, "y": -1.85, "z": 1.17},
                                            "orientation_xyzw": dict(zip("xyzw", q))}}
    (folder / "hbeam_p1_20261123-000302.yaml").write_text(yaml.safe_dump({"states": states}))
    poses = pp.load_pass_posture_poses("1G", "hbeam_p1")
    same = pose(q, (0.1, -1.85, 1.17))                                     # weld_wait already there
    moved = pose(q, (0.0, -1.80, 1.00))
    taught = {"weld_wait": ("right_manipulator", names, [0.0] * 6, same),
              "weld_start": ("right_manipulator", names, [0.0] * 6, moved)}
    targets = {t[0]: t for t in pp.full_pose_targets(taught, poses)}
    assert "weld_wait" not in targets and set(targets) == set(pp.POSTURE_STATES) - {"weld_wait"}
    state, group, target, joint_names, seed, change, move_mm = targets["weld_start"]
    assert (target.position.x, target.position.y, target.position.z) == pytest.approx((0.12, -1.85, 1.17))
    assert seed == pytest.approx([0.2] * 6) and move_mm == pytest.approx(math.dist((0.0, -1.8, 1.0), (0.12, -1.85, 1.17)) * 1e3)


def test_an_untaught_hbeam_pass_keeps_the_poses_and_takes_the_next_teaching(tmp_path, monkeypatch):
    """2026-11-23: H-beam 3G cap (P2) has no posture yet - Apply keeps the current poses and makes P2 the pass that
    teaching saves to (never the previously applied P1)."""
    from types import SimpleNamespace
    from construct_robot.gui.weld_action_gui import WeldActionGui
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    lines = []
    host = SimpleNamespace(welding_position="3G", _tcp_ik_batch=None, log=lines.append, error=lines.append,
                           _active_pass_posture={"position": "3G", "name": "hbeam_p1", "file": None})
    assert WeldActionGui.apply_pass_posture(host, "hbeam_p2", restore_positions=True) == 0
    assert host._active_pass_posture == {"position": "3G", "name": "hbeam_p2", "file": None}
    assert "not taught yet" in lines[-1]


def test_hbeam_apply_takes_the_posture_joints_to_the_robots_current_wrist_branch():
    """2026-11-23 22:35: Apply P1 (taught J4 +62 / J6 -113) with the robot at J4 -343 / J6 +274 (jogging near the
    wrist singularity wound them a turn each way) - IK kept the file's branch and MoveIt could not plan the 400 deg
    wrist move. The seeds move one turn (same TCP), together for all states, and a state already at the pose but in
    the other branch is re-solved too."""
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    deg = lambda values: [math.radians(v) for v in values]
    file_q = {"weld_wait": deg([285.3, 24.5, 109.0, 62.3, -12.6, -113.3]),
              "weld_start": deg([286.1, 31.6, 106.0, 50.6, -15.3, -100.6]),
              "weld_finish": deg([282.8, 32.5, 95.8, 84.5, -9.2, -137.5])}
    q = norm(ROOT_Q)
    poses = {"states": {state: {"group": "right_manipulator", "names": names, "positions": values,
                                "position_m": (0.1, -1.85, 1.17), "orientation_xyzw": q}
                        for state, values in file_q.items()}}
    robot = dict(zip(names, deg([284.4, 24.2, 113.9, -342.7, -31.8, 273.9])))
    shifts = pp.branch_shifts(poses, robot)
    assert shifts == {"right_manipulator_joint4": -1, "right_manipulator_joint6": 1}
    taught = {"weld_wait": ("right_manipulator", names, file_q["weld_wait"], pose(q, (0.1, -1.85, 1.17)))}
    assert "weld_wait" not in {t[0] for t in pp.full_pose_targets(taught, poses)}          # same branch: skip
    targets = {t[0]: t for t in pp.full_pose_targets(taught, poses, shifts=shifts)}
    assert set(targets) == set(file_q)                                                  # other branch: re-solve
    seed = targets["weld_start"][4]
    assert math.degrees(seed[3]) == pytest.approx(50.6 - 360) and math.degrees(seed[5]) == pytest.approx(-100.6 + 360)
    assert math.degrees(seed[0]) == pytest.approx(286.1)
    assert pp.branch_shifts(poses, None) == {}
    near_limit = dict(robot, right_manipulator_joint4=math.radians(-342.7 - 360 + 720))   # +377: J4 +1 turn -> 422
    assert "right_manipulator_joint4" not in pp.branch_shifts(poses, near_limit)



def test_a_robot_half_a_turn_away_in_another_wrist_configuration_is_not_followed():
    """2026-11-24 13:32: Apply P1 at the 1G scan reference (J4 -107, J6 +44) - the posture's J4 +78 / J6 -126 are not a
    turn away, so no shift (it took J4 to -282 and MoveIt planned a 330 deg wrist turn)."""
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    deg = lambda values: [math.radians(v) for v in values]
    file_q = {"weld_wait": deg([286.7, 40.2, 91.9, 86.1, -18.2, -135.2]),
              "weld_start": deg([286.8, 42.7, 92.3, 77.9, -18.6, -126.5]),
              "weld_end": deg([290.3, 34.1, 108.1, 64.4, -23.2, -109.2])}
    poses = {"states": {state: {"group": "right_manipulator", "names": names, "positions": values,
                                "position_m": (0.1, -1.85, 1.17), "orientation_xyzw": norm(ROOT_Q)}
                        for state, values in file_q.items()}}
    scan_reference = dict(zip(names, deg([278.4, 26.9, 119.8, -113.2, -35.1, 51.0])))
    assert pp.branch_shifts(poses, scan_reference) == {}
    wound = dict(scan_reference, right_manipulator_joint4=math.radians(76.0 - 360))      # really a turn away
    assert pp.branch_shifts(poses, wound) == {"right_manipulator_joint4": -1}

def test_the_gui_reads_the_measured_arm_joints_for_the_branch(monkeypatch):
    import threading
    from types import SimpleNamespace
    from construct_robot.gui.weld_action_gui import WeldActionGui
    node = SimpleNamespace(measured_joint_snapshot_lock=threading.Lock(),
                           measured_joint_snapshots={"right": {"positions": {"j4": -6.0}}})
    poses = {"states": {"weld_wait": {"group": "right_manipulator"}}}
    assert WeldActionGui._measured_arm_q(SimpleNamespace(node=node), poses) == {"j4": -6.0}
    assert WeldActionGui._measured_arm_q(SimpleNamespace(node=None), poses) is None


def _hbeam_posture(folder, name, stamp, start, end, q=(0.0, 0.0, 0.0, 1.0)):
    """An H-beam posture: waits 10 mm above (+z) their end, wait/finish 30 mm, distinct joints per state."""
    folder.mkdir(parents=True, exist_ok=True)
    places = {"weld_wait": (start, 30.), "weld_start_wait": (start, 10.), "weld_start": (start, 0.),
              "weld_goal_wait": (end, 10.), "weld_end": (end, 0.), "weld_finish": (end, 30.)}
    states = {s: {"planning_group": "right_manipulator",
                  "joint_state": {"names": [f"j{i}" for i in range(6)], "positions_rad": [0.1] * 6},
                  "tcp_pose_world": {"position_m": dict(zip("xyz", (p[0], p[1], p[2] + up * 1e-3))),
                                     "orientation_xyzw": dict(zip("xyzw", q))}}
              for s, (p, up) in places.items()}
    path = folder / f"{name}_{stamp}.yaml"
    path.write_text(yaml.safe_dump({"format_version": 1, "states": states}))
    return path


def _xyz(doc, state):
    return [doc["states"][state]["tcp_pose_world"]["position_m"][a] for a in "xyz"]


def test_a_retaught_hbeam_end_carries_its_waits_and_the_p2(tmp_path, monkeypatch):
    """Operator 2026-11-27: re-teaching H-beam P1 I / J moves that end's waits with it and the P2 by the same amount."""
    import datetime as dt
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    folder = tmp_path / "3G" / "pass_postures"
    _hbeam_posture(folder, "hbeam_p1", "20261127-085237", (0., 0., 0.), (0., 0., .3))
    _hbeam_posture(folder, "hbeam_p2", "20261127-085929", (.0015, .0074, 0.), (.0013, .0062, .3))
    names = tuple(f"j{i}" for i in range(6))
    turn = (0.0, 0.0, math.sin(math.radians(5.0)), math.cos(math.radians(5.0)))       # torch turned 10 deg about z
    when = dt.datetime(2026, 11, 27, 9, 24, 29)
    first = pp.record_posture_state("3G", "hbeam_p1", "weld_start", "right_manipulator", names, [.2] * 6,
                                    pose(turn, (.004, 0., -.001)), now=when)
    p1 = yaml.safe_load(first.read_text())
    assert _xyz(p1, "weld_start_wait") == pytest.approx([.004, 0., .009])       # the 10 mm offset follows
    assert _xyz(p1, "weld_wait") == pytest.approx([.004, 0., .029])
    assert p1["states"]["weld_start_wait"]["tcp_pose_world"]["orientation_xyzw"]["z"] == pytest.approx(turn[2])
    assert _xyz(p1, "weld_goal_wait") == pytest.approx([0., 0., .31])           # the other end untouched
    p2_path = folder / "hbeam_p2_20261127-092429.yaml"
    assert pp.posture_file("3G", "hbeam_p2") == p2_path
    p2 = yaml.safe_load(p2_path.read_text())
    assert _xyz(p2, "weld_start") == pytest.approx([.0055, .0074, -.001])       # P2 - P1 kept
    assert _xyz(p2, "weld_start_wait") == pytest.approx([.0055, .0074, .009])
    assert p2["states"]["weld_start"]["tcp_pose_world"]["orientation_xyzw"]["w"] == pytest.approx(1.0)   # P2 torch kept
    assert _xyz(p2, "weld_end") == pytest.approx([.0013, .0062, .3])
    # J in the same session: the same P1 and P2 files are updated
    second = pp.record_posture_state("3G", "hbeam_p1", "weld_end", "right_manipulator", names, [.2] * 6,
                                     pose((0., 0., 0., 1.), (.003, -.002, .301)), session_file=first, now=when)
    assert second == first and len(list(folder.glob("hbeam_p2_*.yaml"))) == 2
    p1, p2 = yaml.safe_load(first.read_text()), yaml.safe_load(p2_path.read_text())
    assert _xyz(p1, "weld_goal_wait") == pytest.approx([.003, -.002, .311])
    assert _xyz(p2, "weld_end") == pytest.approx([.0043, .0042, .301]) and _xyz(p2, "weld_finish") == pytest.approx([.0043, .0042, .331])
    assert _xyz(p2, "weld_start") == pytest.approx([.0055, .0074, -.001])
    # a taught wait moves nothing else; specimen postures keep their old behaviour
    pp.record_posture_state("3G", "hbeam_p1", "weld_start_wait", "right_manipulator", names, [.2] * 6,
                            pose(turn, (.004, 0., .02)), session_file=first, now=when)
    assert _xyz(yaml.safe_load(first.read_text()), "weld_wait") == pytest.approx([.004, 0., .029])


def test_hbeam_1g_reteach_does_not_carry_its_waits(tmp_path, monkeypatch):
    """Operator 2026-11-27: the carry rule is for the H-beam 3G passes only."""
    import datetime as dt
    monkeypatch.setattr(pp, "task_config_directory", lambda position: tmp_path / position)
    folder = tmp_path / "1G" / "pass_postures"
    _hbeam_posture(folder, "hbeam_p1", "20261127-090229", (0., 0., 0.), (0., .2, 0.))
    _hbeam_posture(folder, "hbeam_p2", "20261127-090229", (.001, 0., .004), (.001, .2, .004))
    path = pp.record_posture_state("1G", "hbeam_p1", "weld_start", "right_manipulator", tuple(f"j{i}" for i in range(6)),
                                   [.2] * 6, pose((0., 0., 0., 1.), (.004, 0., .002)),
                                   now=dt.datetime(2026, 11, 27, 9, 10, 27))
    assert _xyz(yaml.safe_load(path.read_text()), "weld_start_wait") == pytest.approx([0., 0., .01])
    assert len(list(folder.glob("hbeam_p2_*.yaml"))) == 1
