"""Wire-tip pivot calibration and its use in the scan targets."""

import math

import numpy as np
import pytest

from construct_robot.application import scan_correction as sc
from construct_robot.application import tcp_calibration as tc
from construct_robot.core.scan_reference import aim_from_tcp, quat_matrix, tcp_from_aim
from construct_robot.core.tcp_calibration import pivot_calibration
from test_scan_reference import DOWN, compose, quat_axis_angle, write_estimate

@pytest.fixture(autouse=True)
def isolated_teaching(tmp_path, monkeypatch):
    """Never touch the cell's scan_teaching (compute_and_save refreshes the correction there)."""
    monkeypatch.setattr(sc, "scan_teaching_dir", lambda: tmp_path / "isolated_teaching")
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path / "isolated_teaching")


TIP = np.array([-0.0001, -0.0224, 0.0312])            # off the torch axis, like the 2026-10-15 estimate
POINT = np.array([0.01, -1.74, 0.565])


def captures(rotations):
    out = []
    for axis, deg in rotations:
        q = compose(quat_axis_angle(axis, deg), DOWN)
        out.append((POINT - quat_matrix(q) @ TIP, q))
    return out


def test_pivot_calibration_recovers_the_wire_tip():
    samples = captures([((1, 0, 0), 0), ((1, 0, 0), 30), ((0, 1, 0), 25), ((0, 0, 1), 40)])
    result = pivot_calibration(samples)
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-9)
    np.testing.assert_allclose(result["point_world_m"], POINT, atol=1e-9)
    assert result["rms_m"] < 1e-9


@pytest.mark.parametrize("rotations,match", [
    ([((1, 0, 0), 0), ((1, 0, 0), 30), ((1, 0, 0), -30)], "one axis"),
    ([((1, 0, 0), 0), ((1, 0, 0), 5), ((0, 1, 0), 5)], "only"),
    ([((1, 0, 0), 0), ((0, 1, 0), 30)], "at least 3"),
])
def test_undetermined_tips_are_refused(rotations, match):
    with pytest.raises(ValueError, match=match):
        pivot_calibration(captures(rotations))


def test_samples_round_trip_and_the_offset_is_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    for p, q in captures([((1, 0, 0), 0), ((1, 0, 0), 30), ((0, 1, 0), 25), ((0, 0, 1), 40)]):
        tc.add_sample(p, q, "test")
    result = tc.compute_and_save()
    np.testing.assert_allclose(tc.load_offset(), TIP, atol=1e-9)
    assert result["file"] == str(tmp_path / "wire_tip_offset.yaml")
    tc.clear_samples()
    assert tc.load_samples() == [] and list((tmp_path / "history").glob("tcp_calibration_samples_*.yaml"))


def test_a_calibrated_tip_keeps_the_wire_on_the_target_for_any_orientation(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)
    monkeypatch.setattr(tc, "load_offset", lambda path=None: TIP)
    scan = write_estimate(tmp_path, (0.015, -1.539, 0.566), (0.005, -1.738, 0.563))
    zero = {"offsets_seam_m": {e: np.zeros(3) for e in ("start", "goal")}, "pass_deltas_seam_m": {}}
    for q in (DOWN, compose(quat_axis_angle((1, 0, 0), 40.0), DOWN), compose(quat_axis_angle((0, 1, 0), -20.0), DOWN)):
        tcp, aim = sc.pass_target_tcp(scan, 1, "start", q, zero)
        np.testing.assert_allclose(tcp + quat_matrix(q) @ TIP, (0.015, -1.539, 0.566), atol=1e-12)
        np.testing.assert_allclose(aim, (0.015, -1.539, 0.566), atol=1e-12)


def test_a_correction_from_another_wire_tip_model_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "scan_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)
    monkeypatch.setattr(tc, "load_offset", lambda path=None: None)
    scan = write_estimate(tmp_path, (0.015, -1.539, 0.566), (0.005, -1.738, 0.563))
    for end, aim in (("start", (0.015, -1.539, 0.566)), ("goal", (0.005, -1.738, 0.563))):
        sc.save_reference(1, end, tcp_from_aim(np.array(aim), DOWN, 0.0212), DOWN, "t")
    sc.compute_correction(scan)
    correction = sc.load_correction()
    sc.pass_target_tcp(scan, 1, "start", DOWN, correction)
    monkeypatch.setattr(tc, "load_offset", lambda path=None: TIP)
    with pytest.raises(ValueError, match="TCP calibration changed"):
        sc.pass_target_tcp(scan, 1, "start", DOWN, correction)


def test_a_new_wire_tip_refreshes_the_correction_on_its_own_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "scan_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)
    model = {"tip": None}
    monkeypatch.setattr(tc, "load_offset", lambda path=None: model["tip"])
    scan = write_estimate(tmp_path, (0.015, -1.539, 0.566), (0.005, -1.738, 0.563))
    for end, aim in (("start", (0.015, -1.539, 0.566)), ("goal", (0.005, -1.738, 0.563))):
        sc.save_reference(1, end, tcp_from_aim(np.array(aim), DOWN, 0.0212), DOWN, "t")
    sc.compute_correction(scan)
    assert sc.refresh_correction_for_wire_tip() is None               # model unchanged: nothing to do
    model["tip"] = TIP
    doc = sc.refresh_correction_for_wire_tip()
    assert doc is not None and doc["source_scan"] == str(scan)
    correction = sc.load_correction()
    for end in ("start", "goal"):                                     # the references are reproduced again
        ref = next(r for r in sc.load_references() if r["label"] == end)
        np.testing.assert_allclose(sc.pass_target_tcp(scan, 1, end, DOWN, correction)[0], ref["position"], atol=1e-9)


def plane_touches(tip=TIP, normal=(0.01, -0.015, 1.0), d=0.565, noise=0.0, seed=0, max_tilt_deg=35.0):
    """Synthetic touches: for every planned target, slide the TCP down World -Z until the true tip is on the plane."""
    from construct_robot.core.tcp_calibration import touch_calibration_plan
    rng = np.random.default_rng(seed)
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    q0 = compose(quat_axis_angle((1, 0, 0), 8), DOWN)
    start = np.array([0.01, -1.6, 0.6])
    plan = touch_calibration_plan(start, q0, 0.0212, max_tilt_deg=max_tilt_deg)   # planned with the (wrong) axis model
    out = []
    for target in plan:
        R = quat_matrix(target["quat"])
        p = np.asarray(target["tcp"], float)
        s = (n @ (p + R @ tip) - d) / n[2]                            # descent distance until contact
        out.append((target["kind"], p - np.array([0, 0, s]) + rng.normal(0, noise, 3), target["quat"]))
    return out


def test_plane_touch_calibration_recovers_the_wire_tip_and_the_plane():
    from construct_robot.core.tcp_calibration import plane_touch_calibration
    touches = plane_touches()
    result = plane_touch_calibration([t[1] for t in touches], [t[2] for t in touches], [t[0] for t in touches])
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-9)
    np.testing.assert_allclose(result["plane_normal"], np.array([0.01, -0.015, 1.0]) / np.linalg.norm([0.01, -0.015, 1.0]), atol=1e-9)
    assert result["rms_m"] < 1e-9 and len(touches) == 11


def test_plane_touch_calibration_tolerates_touch_noise():
    from construct_robot.core.tcp_calibration import plane_touch_calibration
    errors = []
    for seed in range(20):                                             # 0.05 mm touch repeatability, 25 deg tilts
        touches = plane_touches(noise=0.00005, seed=seed)
        result = plane_touch_calibration([t[1] for t in touches], [t[2] for t in touches], [t[0] for t in touches])
        errors.append(np.linalg.norm(result["tip_tcp_m"] - TIP))
        assert np.all(result["tip_sigma_m"] < 0.003)
    assert np.median(errors) < 0.0015


def test_touch_tilts_are_limited():
    from construct_robot.core.tcp_calibration import touch_tilts
    assert max(abs(d) for _a, d in touch_tilts(25.0)) == 25.0 and len(touch_tilts(25.0)) == 8
    with pytest.raises(ValueError):
        touch_tilts(45.0)


def test_plane_touch_calibration_needs_spots_and_two_tilt_axes():
    from construct_robot.core.tcp_calibration import plane_touch_calibration
    touches = plane_touches()
    with pytest.raises(ValueError, match="3 spots"):
        plane_touch_calibration([t[1] for t in touches[1:]], [t[2] for t in touches[1:]], [t[0] for t in touches[1:]])
    one_axis = touches[:5] + touches[7:9]                              # 3 spots + tilts about tool x only
    with pytest.raises(ValueError, match="two different axes"):
        plane_touch_calibration([t[1] for t in one_axis], [t[2] for t in one_axis], [t[0] for t in one_axis])


def test_touch_run_touches_each_target_and_saves(tmp_path, monkeypatch):
    """The routine against a simulated robot: DI0 rises when the true tip reaches the plane during a guarded descent."""
    import copy
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    n, d = np.array([0.0, 0.0, 1.0]), 0.565
    q0 = compose(quat_axis_angle((1, 0, 0), 8), DOWN)
    state = {"pose": Pose(), "touch": False}
    p0 = np.array([0.01, -1.6, 0.6])
    state["pose"].position.x, state["pose"].position.y, state["pose"].position.z = p0
    state["pose"].orientation.x, state["pose"].orientation.y, state["pose"].orientation.z, state["pose"].orientation.w = q0
    outputs = []
    node = SimpleNamespace(node_touch_input_states={"right": False}, touch_guard_edge_pose=None,
                           cancel_active_motion=lambda: None)
    node._current_tcp_pose = lambda group: copy.deepcopy(state["pose"])

    def run(step, execute):
        target = step["points"][-1]
        q = (target.orientation.x, target.orientation.y, target.orientation.z, target.orientation.w)
        tip = lambda p: np.asarray(p) + quat_matrix(q) @ TIP
        goal = np.array([target.position.x, target.position.y, target.position.z])
        if step.get("touch_guard"):
            start = np.array([state["pose"].position.x, state["pose"].position.y, state["pose"].position.z])
            s = (n @ tip(start) - d)                                    # World -Z descent until contact
            if s <= (start - goal)[2]:
                contact = copy.deepcopy(target)
                contact.position.x, contact.position.y, contact.position.z = start - np.array([0, 0, s])
                state["pose"], state["touch"] = contact, True
                node.touch_guard_edge_pose = copy.deepcopy(contact)
                node.node_touch_input_states["right"] = True
                return True, "stopped by Fastech DI0 · continuing"
        state["pose"] = copy.deepcopy(target)
        node.node_touch_input_states["right"] = False
        return True, "reached"
    node.run_sequence_cartesian_motion = run
    host = SimpleNamespace(node=node, hicomm_client=None,
                           _set_fastech_output_sync=lambda port, on: (outputs.append((port, on)), (True, "ok"))[1])
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    monkeypatch.setattr(sc, "scan_teaching_dir", lambda: tmp_path)
    result = tc.TouchCalibrationRun(host).run(0.0212, 0.1, lambda text: None)
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)
    assert outputs[0] == (0, True) and outputs[-1] == (0, False)       # touch sensing only during the run
    np.testing.assert_allclose(tc.load_offset(), TIP, atol=1e-6)


def test_pivot_rotation_plan_puts_the_modelled_tip_50_mm_over_the_corner():
    from construct_robot.core.tcp_calibration import pivot_rotation_plan, tip_vector
    q0 = compose(quat_axis_angle((1, 0, 0), 25), DOWN)
    plan = pivot_rotation_plan(POINT, q0, 0.018)
    assert len(plan) == 7 and plan[0]["label"] == "start orientation"
    np.testing.assert_allclose(plan[0]["quat"], q0 / np.linalg.norm(q0))
    for target in plan:
        np.testing.assert_allclose(target["high"] + tip_vector(target["quat"], 0.018), POINT + [0, 0, 0.050], atol=1e-9)
    with pytest.raises(ValueError):
        pivot_rotation_plan(POINT, q0, 0.018, tilt_deg=40)


def test_handeye_shift_moves_the_truths_by_the_tip_change_in_their_attitude():
    from construct_robot.core.tcp_calibration import handeye_shift_for_tip
    q = quat_axis_angle((1, 0, 0), 90)
    R_wl = quat_matrix(quat_axis_angle((0, 0, 1), 90))
    laser, world = handeye_shift_for_tip([0, 0, 0.018], [0.001, -0.002, 0.019], q, R_wl)
    np.testing.assert_allclose(world, quat_matrix(q) @ [0.001, -0.002, 0.001], atol=1e-12)
    np.testing.assert_allclose(R_wl @ laser, world, atol=1e-12)


def _pivot_sim(corner, q0, operator_tip=TIP):
    import copy
    from types import SimpleNamespace
    from geometry_msgs.msg import Pose
    state = {}

    def place(position, q):
        pose = Pose()
        pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
        pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in q)
        state["pose"] = pose
    place(corner + [0.05, 0.02, 0.15], q0)                 # somewhere above the specimen
    node = SimpleNamespace(node_touch_input_states={"right": False}, cancel_active_motion=lambda: None)
    node._current_tcp_pose = lambda group: copy.deepcopy(state["pose"])
    log = {"moves": [], "keyboard": [], "outputs": []}

    def run_motion(step, execute):
        assert log["keyboard"][-1] is False, "the robot moves only with Keyboard Teaching off"
        log["moves"].append(step["path_kind"])
        state["pose"] = copy.deepcopy(step["points"][-1])
        node.node_touch_input_states["right"] = False
        return True, "reached"
    node.run_sequence_cartesian_motion = run_motion
    host = SimpleNamespace(node=node, hicomm_client=None, _interruptible_wait=lambda s: True,
                           _set_fastech_output_sync=lambda port, on: (log["outputs"].append((port, on)), (True, "ok"))[1])

    def keyboard(enable):
        log["keyboard"].append(enable)
        if enable:                                         # the operator jogs the true tip onto the corner: DI0 rises
            pose = state["pose"]
            q = (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
            place(corner - quat_matrix(q) @ operator_tip, q)
            node.node_touch_input_states["right"] = True
    return host, keyboard, log


def test_automatic_pivot_run_goes_over_the_corner_and_samples_each_touch(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    corner = np.array([-0.0103, -1.748, 0.5806])
    q0 = compose(quat_axis_angle((1, 0, 0), 25), DOWN)
    host, keyboard, log = _pivot_sim(corner, q0)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    run = wp.PivotRotationRun(host)
    result = run.run(corner, q0, 0.018, 0.1, lambda text: None, keyboard)
    assert log["keyboard"] == [False] + [True, False] * 7
    assert log["moves"][:2] == ["pivot calibration over the corner", "pivot calibration down to 50 mm"]
    assert log["moves"].count("pivot calibration turn") == 6 and log["moves"][-1] == "pivot calibration lift"
    assert log["outputs"] == [(0, True)]           # touch sensing on, never switched off (operator 2026-11-22)
    assert len(result["samples"]) == 7
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)
    np.testing.assert_allclose(result["point_world_m"], corner, atol=1e-6)


def _reference_and_calib(tmp_path, monkeypatch):
    import shutil
    import yaml
    from construct_robot.io import scan_calib
    teaching = tmp_path / "teaching"
    teaching.mkdir()
    monkeypatch.setattr(tc, "_teaching_dir", lambda: teaching)
    q = compose(quat_axis_angle((1, 0, 0), 25), DOWN)
    (teaching / "handeye_reference.yaml").write_text(yaml.safe_dump(
        {"tip_model_m": [0.0, 0.0, 0.018], "attitude_xyzw": [float(v) for v in q], "note": "test"}))
    calib = teaching / "eoat_kiro_handeye.yaml"
    shutil.copy(scan_calib.kiro_calib_path(), calib)
    monkeypatch.setattr(scan_calib, "kiro_calib_path", lambda: calib)
    return teaching, q, calib


def test_a_good_pivot_shifts_the_handeye_and_activates_the_tip(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.io.scan_calib import load_calib_pose
    teaching, q, calib = _reference_and_calib(tmp_path, monkeypatch)
    xyz0 = np.asarray(load_calib_pose(calib)["xyz"], float)
    tip = np.array([0.0008, -0.0012, 0.0182])
    R_wl = quat_matrix(quat_axis_angle((0, 0, 1), 30))
    corner_scan = np.array([0.0, -1.75, 0.58])
    shift_world = quat_matrix(q) @ (tip - [0, 0, 0.018])
    result = {"tip_tcp_m": tip, "point_world_m": corner_scan + shift_world, "rms_m": 0.0003, "spread_deg": 25.0,
              "residuals_m": np.zeros(7), "samples": [None] * 7, "corner_scan_m": corner_scan}
    report = wp.evaluate_and_apply(result, R_wl)
    assert report["applied"] and not report["reasons"]
    np.testing.assert_allclose(load_calib_pose(calib)["xyz"], xyz0 + R_wl.T @ shift_world, atol=1e-6)
    np.testing.assert_allclose(tc.load_offset(), tip)
    np.testing.assert_allclose(wp.load_reference()["tip_model_m"], tip)
    assert list((teaching / "history").glob("eoat_kiro_handeye_before_pivot_*.yaml"))


@pytest.mark.parametrize("change,reason", [({"rms_m": 0.002}, "rms"), ({"corner_off": 0.004}, "꼭짓점")])
def test_a_doubtful_pivot_is_stored_but_not_applied(tmp_path, monkeypatch, change, reason):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.io.scan_calib import load_calib_pose
    _teaching, q, calib = _reference_and_calib(tmp_path, monkeypatch)
    xyz0 = load_calib_pose(calib)["xyz"]
    corner_scan = np.array([0.0, -1.75, 0.58])
    result = {"tip_tcp_m": np.array([0.0, 0.0, 0.018]), "point_world_m": corner_scan + [change.get("corner_off", 0), 0, 0],
              "rms_m": change.get("rms_m", 0.0003), "spread_deg": 25.0, "residuals_m": np.zeros(7),
              "samples": [None] * 7, "corner_scan_m": corner_scan}
    report = wp.evaluate_and_apply(result, np.eye(3))
    assert not report["applied"] and any(reason in r for r in report["reasons"])
    assert load_calib_pose(calib)["xyz"] == xyz0 and tc.load_offset() is None
    assert wp.tcp_calibration._teaching_dir().joinpath("wire_tip_pivot.yaml").is_file()


def test_stickout_moves_the_tip_along_the_wire(tmp_path, monkeypatch):
    import yaml
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    tc.offset_path().write_text(yaml.safe_dump({"tip_tcp_m": [0.0072, -0.0228, 0.0291]}))
    np.testing.assert_allclose(tc.set_stickout(18.0), [0.0072, -0.0228, 0.0291])     # taken as measured at 18 mm
    np.testing.assert_allclose(tc.set_stickout(23.0), [0.0072, -0.0228, 0.0341])     # +5 mm along tool +z
    np.testing.assert_allclose(tc.load_offset(), [0.0072, -0.0228, 0.0341])
    with pytest.raises(ValueError):
        tc.set_stickout(60.0)


def test_3g_pivot_plan_and_run_stand_off_along_world_y(tmp_path, monkeypatch):
    """Operator 2026-11-08: the 3G pivot (standing plate, groove facing the robot) keeps the modelled tip 50 mm from
    the corner along World +Y (toward the robot) and lifts along +Y between the touches."""
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import pivot_rotation_plan, tip_vector
    corner = np.array([-0.020, -1.797, 1.095])
    q0 = compose(quat_axis_angle((1, 0, 0), -90), DOWN)               # torch pointing -Y, into the plate
    for target in pivot_rotation_plan(corner, q0, 0.018, up=(0.0, 1.0, 0.0)):
        np.testing.assert_allclose(target["high"] + tip_vector(target["quat"], 0.018), corner + [0, 0.050, 0], atol=1e-9)
    host, keyboard, log = _pivot_sim(corner, q0)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    targets = []
    move = host.node.run_sequence_cartesian_motion

    def record(step, execute):
        xyz = lambda pose: np.array([pose.position.x, pose.position.y, pose.position.z])
        targets.append((step["path_kind"], xyz(step["points"][-1]), xyz(host.node._current_tcp_pose("right_manipulator"))))
        return move(step, execute)
    host.node.run_sequence_cartesian_motion = record
    result = wp.PivotRotationRun(host).run(corner, q0, 0.018, 0.1, lambda text: None, keyboard, up=wp.WORLD_UP_3G)
    over = next(t for kind, t, _f in targets if kind == "pivot calibration over the corner")
    np.testing.assert_allclose(over + tip_vector(q0, 0.018), corner + [0, 0.100, 0], atol=1e-9)
    lifts = [t - f for kind, t, f in targets if kind == "pivot calibration lift"]
    assert len(lifts) == 7
    for d in lifts:
        np.testing.assert_allclose(d, [0, 0.050, 0], atol=1e-9)              # +Y only, toward the robot
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)
    np.testing.assert_allclose(result["point_world_m"], corner, atol=1e-6)


def _result_3g(tip, corner_scan, D, rms=0.0003):
    return {"tip_tcp_m": np.asarray(tip, float), "point_world_m": corner_scan + D, "rms_m": rms, "spread_deg": 25.0,
            "residuals_m": np.zeros(7), "samples": [None] * 7, "corner_scan_m": corner_scan}


def test_a_good_3g_pivot_writes_the_3g_handeye_and_the_tip(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.io.scan_calib import load_calib_pose
    teaching, q, calib = _reference_and_calib(tmp_path, monkeypatch)
    base = load_calib_pose(calib)
    tip = np.array([0.0072, -0.0228, 0.0291])
    R_1g, R_3g = np.eye(3), quat_matrix(quat_axis_angle((1, 0, 0), 90))
    corner_scan, D = np.array([-0.027, -1.797, 1.095]), np.array([0.0015, 0.0042, -0.0041])
    u, w, n = np.array([0, 0, 1.0]), np.array([-1.0, 0, 0]), np.array([0, 1.0, 0])
    ends = {"S": np.array([-0.025, -1.8075, 0.8947]), "E": np.array([-0.027, -1.8054, 1.0947])}
    truths = {k: v + D + 0.0005 * w for k, v in ends.items()}         # I / J agree with the touched corner's fix
    report = wp.evaluate_and_apply_3g(_result_3g(tip, corner_scan, D), R_1g, R_3g, base, ends_3g_m=ends,
                                      frame_3g={"u": u, "w": w, "n": n}, truths_m=truths)
    assert report["applied"], report["reasons"]
    np.testing.assert_allclose(report["truth_check_mm"]["S"], [0.0, 0.5, 0.0], atol=1e-6)
    out = calib.parent / "eoat_kiro_handeye_3g.yaml"
    np.testing.assert_allclose(load_calib_pose(out)["xyz"], np.asarray(base["xyz"]) + R_3g.T @ D, atol=1e-6)
    assert load_calib_pose(out)["rpy"] == base["rpy"]
    np.testing.assert_allclose(tc.load_offset(), tip)                  # the tip is the torch's: 1G and 3G
    shift = quat_matrix(q) @ (tip - [0, 0, 0.018])
    np.testing.assert_allclose(load_calib_pose(calib)["xyz"], np.asarray(base["xyz"]) + R_1g.T @ shift, atol=1e-6)


def test_a_3g_pivot_that_disagrees_with_i_j_changes_nothing(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.io.scan_calib import load_calib_pose
    _teaching, _q, calib = _reference_and_calib(tmp_path, monkeypatch)
    base = load_calib_pose(calib)
    corner_scan, D = np.array([-0.027, -1.797, 1.095]), np.array([0.0015, 0.0042, -0.0041])
    ends = {"S": np.array([-0.025, -1.8075, 0.8947])}
    report = wp.evaluate_and_apply_3g(_result_3g([0.0072, -0.0228, 0.0291], corner_scan, D), np.eye(3), np.eye(3), base,
                                      ends_3g_m=ends, frame_3g={"u": [0, 0, 1.0], "w": [-1.0, 0, 0], "n": [0, 1.0, 0]},
                                      truths_m={"S": ends["S"] + D + [0, 0.004, 0]})      # I 4 mm off along the normal
    assert not report["applied"] and any("법선" in r for r in report["reasons"])
    assert not (calib.parent / "eoat_kiro_handeye_3g.yaml").exists() and tc.load_offset() is None
    assert load_calib_pose(calib)["xyz"] == base["xyz"]
    far = wp.evaluate_and_apply_3g(_result_3g([0.0072, -0.0228, 0.0291], corner_scan, np.array([0.02, 0, 0])),
                                   np.eye(3), np.eye(3), base)
    assert not far["applied"] and any("3G 스캔 꼭짓점" in r for r in far["reasons"])


def test_3g_truths_are_compared_on_the_groove_centre():
    """Operator 2026-11-08: 3G I / J are taught on the groove centre - half the root gap from the bevel root corner
    toward the 90 deg face (as kiro_estimate.to_groove_centre)."""
    import numpy as np
    from construct_robot.application import wire_tip_pivot as wtp
    groove = {"w": [1.0, 0.0, 0.0], "root_gap_mm": 5.0, "bevel_side": "right",
              "corner1_S": [0.0, 0.0, 0.0], "corner1_E": [0.0, 0.0, 0.2]}
    ends = wtp.groove_centre_ends(groove)
    assert np.allclose(ends["S"], [-0.0025, 0.0, 0.0]) and np.allclose(ends["E"], [-0.0025, 0.0, 0.2])
    left = wtp.groove_centre_ends(dict(groove, bevel_side="left", root_gap_mm=None))
    assert np.allclose(left["S"], [0.0025, 0.0, 0.0])


def test_random_3g_pivot_plan_stays_near_the_weld_attitude_and_estimates_with_one_skipped():
    """Operator 2026-11-12: 3G pivot orientations random around the weld torch attitudes, still well determined."""
    from construct_robot.core import tcp_calibration as core
    corner = np.array([-0.020, -1.797, 1.095])
    q0 = compose(quat_axis_angle((0, 0, 1), 20), compose(quat_axis_angle((1, 0, 0), -70), DOWN))   # 20 deg off -Y
    weld = [compose(q0, quat_axis_angle((0, 1, 0), 2.5))]
    design = core.random_pivot_plan(corner, q0, 0.018, weld_quats=weld, seed=11, up=(0.0, 1.0, 0.0))
    plan = design["plan"]
    assert len(plan) == 7 and plan[0]["label"] == "start orientation"
    np.testing.assert_allclose(plan[0]["quat"], q0 / np.linalg.norm(q0))
    R0 = quat_matrix(q0)
    for target in plan:
        np.testing.assert_allclose(target["high"] + core.tip_vector(target["quat"], 0.018), corner + [0, 0.050, 0],
                                   atol=1e-9)
        assert target["from_up_deg"] <= core.RANDOM_PIVOT_MAX_FROM_UP_DEG + 1e-9
        R = quat_matrix(target["quat"])
        assert np.degrees(np.arccos(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))) <= 2.5 + 20 + 20 + 1e-6
    quats = [t["quat"] for t in plan]
    assert np.isfinite(design["score"]) and design["sigma_tip"] <= design["score"]
    fixed = [t["quat"] for t in core.pivot_rotation_plan(corner, q0, 0.018, up=(0.0, 1.0, 0.0))]
    assert design["score"] < core.pivot_design_score(fixed)            # at least as good as the fixed plan
    # same seed -> same plan (the log's seed reproduces it); the pivot solve recovers the tip with any one skipped
    again = core.random_pivot_plan(corner, q0, 0.018, weld_quats=weld, seed=11, up=(0.0, 1.0, 0.0))
    np.testing.assert_allclose(np.array([t["quat"] for t in again["plan"]]), np.array(quats))
    for skip in range(1, 7):
        kept = [q for i, q in enumerate(quats) if i != skip]
        samples = [(corner - quat_matrix(q) @ TIP, q) for q in kept]
        np.testing.assert_allclose(core.pivot_calibration(samples)["tip_tcp_m"], TIP, atol=1e-9)


def test_random_3g_pivot_run_touches_the_given_orientations(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan
    corner = np.array([-0.020, -1.797, 1.095])
    q0 = compose(quat_axis_angle((0, 0, 1), 20), compose(quat_axis_angle((1, 0, 0), -70), DOWN))
    plan = random_pivot_plan(corner, q0, 0.018, seed=3, up=(0.0, 1.0, 0.0), candidate_sets=40)["plan"]
    host, keyboard, log = _pivot_sim(corner, q0)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    result = wp.PivotRotationRun(host).run(corner, q0, 0.018, 0.1, lambda text: None, keyboard, up=wp.WORLD_UP_3G,
                                           plan=plan)
    assert len(result["samples"]) == 7
    for (_p, q), target in zip(result["samples"], plan):
        np.testing.assert_allclose(q, target["quat"], atol=1e-12)
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)
    np.testing.assert_allclose(result["point_world_m"], corner, atol=1e-6)


def test_random_pivot_plan_rejects_bad_ranges():
    from construct_robot.core.tcp_calibration import random_pivot_plan
    q0 = compose(quat_axis_angle((1, 0, 0), -90), DOWN)
    with pytest.raises(ValueError):
        random_pivot_plan(POINT, q0, 0.018, tilt_deg=(10, 40), seed=1)
    with pytest.raises(ValueError):                                     # torch already 60 deg off the plate normal
        random_pivot_plan(POINT, compose(quat_axis_angle((1, 0, 0), -30), DOWN), 0.018, seed=1, up=(0, 1, 0),
                          candidate_sets=5)


HBEAM_Q = np.array([-0.535, 0.809, -0.242, -0.022]) / np.linalg.norm([-0.535, 0.809, -0.242, -0.022])
HBEAM_MODEL = np.array([0.00723, -0.02275, 0.02911])         # the 2026-11-22 active wire-tip model


def _hbeam_run(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan, tip_vector
    corner = np.array([0.1144, -1.8273, 1.1568])                # end-tab corner touched 2026-11-22 20:19
    design = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=wp.HBEAM_1G_ORIENTATIONS, seed=5,
                               up=wp.HBEAM_1G_PLATE_UP, lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=40)
    for target in design["plan"]:                              # 50 mm toward the robot, torch axis near -Z
        np.testing.assert_allclose(target["high"] + tip_vector(target["quat"], HBEAM_MODEL), corner + [0, 0.050, 0],
                                   atol=1e-9)
        assert target["from_up_deg"] <= 40.0 + 1e-9
    host, keyboard, log = _pivot_sim(corner, HBEAM_Q)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    moves = []
    move = host.node.run_sequence_cartesian_motion

    def record(step, execute):
        pose = step["points"][-1]
        q = (pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
        before = host.node._current_tcp_pose("right_manipulator")
        moves.append((step["path_kind"], np.array([pose.position.x, pose.position.y, pose.position.z]),
                      np.array([before.position.x, before.position.y, before.position.z]), q))
        return move(step, execute)
    host.node.run_sequence_cartesian_motion = record
    result = wp.PivotRotationRun(host).run(corner, HBEAM_Q, HBEAM_MODEL, 0.1, lambda text: None, keyboard,
                                           up=wp.HBEAM_1G_LIFT_DIR, plan=design["plan"],
                                           turn_away_m=wp.HBEAM_1G_TURN_AWAY_M, clear=wp.HBEAM_1G_CLEAR,
                                           end_quat=design["plan"][0]["quat"])
    return corner, design, result, moves, log


def test_hbeam_1g_pivot_turns_150_mm_toward_the_robot_after_5_mm_up(tmp_path, monkeypatch):
    """Operator 2026-11-22: H-beam 1G end-tab corner; every turn happens 150 mm toward the robot (+Y), after 5 mm up
    off the tab top, then straight in to 50 mm; Keyboard Teaching on for each touch only."""
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import tip_vector
    corner, design, result, moves, log = _hbeam_run(tmp_path, monkeypatch)
    n = wp.HBEAM_1G_ORIENTATIONS
    assert log["keyboard"] == [False] + [True, False] * n
    assert [k for k, *_ in moves].count("pivot calibration off the corner") == n + 1      # first approach + each touch
    for kind, target, before, q in moves:
        tip_at = target + tip_vector(q, HBEAM_MODEL)
        if kind == "pivot calibration off the corner":
            np.testing.assert_allclose(target - before, [0, 0, 0.005], atol=1e-9)
        elif kind == "pivot calibration lift":
            assert abs(target[0] - before[0]) < 1e-9 and abs(target[2] - before[2]) < 1e-9 and target[1] > before[1]
        elif kind == "pivot calibration turn (away)":
            np.testing.assert_allclose(tip_at, corner + [0, 0.150, 0], atol=1e-9)
        elif kind == "pivot calibration in to 50 mm":
            np.testing.assert_allclose(tip_at, corner + [0, 0.050, 0], atol=1e-9)
            np.testing.assert_allclose(np.cross(target - before, [0, 1, 0]), 0, atol=1e-9)   # straight along Y
    assert [k for k, *_ in moves].count("pivot calibration turn (away)") == n - 1
    kind, target, _before, q = moves[-1]                              # done: back to the 1G posture, 150 mm away
    assert kind == "pivot calibration back to the start posture"
    np.testing.assert_allclose(q, design["plan"][0]["quat"], atol=1e-12)
    np.testing.assert_allclose(target + tip_vector(q, HBEAM_MODEL), corner + [0, 0.150, 0], atol=1e-9)
    assert len(result["samples"]) == n
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)
    np.testing.assert_allclose(result["point_world_m"], corner, atol=1e-6)


def test_hbeam_1g_result_is_reported_and_applied_only_on_request(tmp_path, monkeypatch):
    import yaml
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.io.scan_calib import load_calib_pose
    corner, design, result, _moves, _log = _hbeam_run(tmp_path, monkeypatch)
    teaching, _q, calib = _reference_and_calib(tmp_path, monkeypatch)
    xyz0 = np.asarray(load_calib_pose(calib)["xyz"], float)
    report = wp.evaluate_hbeam_1g(result, HBEAM_MODEL)
    assert report["reasons"] == [] and report["applied"] is False
    assert report["old_model_rms_mm"] > 1.0 and report["rms_mm"] < 0.01       # the model differs from the true tip
    assert not (teaching / "wire_tip_offset.yaml").exists()                    # nothing applied yet
    applied = wp.apply_hbeam_1g()
    assert applied["applied"] is True
    offset = yaml.safe_load((teaching / "wire_tip_offset.yaml").read_text())
    np.testing.assert_allclose(offset["tip_tcp_m"], TIP, atol=1e-6)
    np.testing.assert_allclose(load_calib_pose(calib)["xyz"], xyz0)        # the 1G hand-eye is left alone (v4 / v5)
    with pytest.raises(ValueError, match="이미 적용"):
        wp.apply_hbeam_1g()
    scatter = wp.evaluate_hbeam_1g(dict(result, rms_m=0.0025), HBEAM_MODEL)   # 11-22: 2.5 mm is only reported
    assert scatter["reasons"] == [] and scatter["warnings"]
    bad = dict(result, rms_m=0.006)
    assert wp.evaluate_hbeam_1g(bad, HBEAM_MODEL)["reasons"]
    with pytest.raises(ValueError, match="게이트"):
        wp.apply_hbeam_1g()


def test_stop_now_during_the_touch_wait_ends_the_pivot_run(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    corner = np.array([-0.0103, -1.748, 0.5806])
    q0 = compose(quat_axis_angle((1, 0, 0), 25), DOWN)
    host, _keyboard, log = _pivot_sim(corner, q0)
    host.sequence_stop_requested = False

    def keyboard(enable):                      # the operator presses STOP NOW instead of touching
        log["keyboard"].append(enable)
        if enable:
            host.sequence_stop_requested = True
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="정지"):
        wp.PivotRotationRun(host).run(corner, q0, 0.018, 0.1, lambda text: None, keyboard)
    assert log["keyboard"][-1] is False and log["outputs"] == [(0, True)]       # keyboard off, touch output kept ON


def test_keyboard_switch_writes_the_planning_group_only_when_the_arm_changes():
    """planning_group's trace re-loads and re-checks every taught pose on any write (2026-11-22 ERROR per touch)."""
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui.precision_sensing_test_panel import PrecisionSensingTestPanel
    state = {"arm": None}
    group = Mock()
    group.get.return_value = "right_manipulator"
    jog = Mock()
    jog.get.side_effect = lambda: state["arm"] == "right"
    host = SimpleNamespace(planning_group=group, keyboard_jog_enabled=jog, keyboard_velocity_switching=False,
                           keyboard_velocity_arm=None, post=lambda fn, *a: fn(*a))
    host.keyboard_jog_enable_changed = lambda: (state.update(arm="right" if jog.set.call_args[0][0] else None),
                                                setattr(host, "keyboard_velocity_arm", state["arm"]))
    panel = SimpleNamespace(host=host, touch_run=None)
    PrecisionSensingTestPanel._keyboard_teaching_sync(panel, True, timeout=2.0)
    group.set.assert_not_called()
    assert host.keyboard_velocity_arm == "right"
    PrecisionSensingTestPanel._keyboard_teaching_sync(panel, False, timeout=2.0)
    group.get.return_value = "left_manipulator"
    PrecisionSensingTestPanel._keyboard_teaching_sync(panel, True, timeout=2.0)
    group.set.assert_called_once_with("right_manipulator")


def test_a_refused_turn_is_skipped_and_the_run_goes_on_without_leaving_a_corner_it_is_not_at(tmp_path, monkeypatch):
    """2026-11-22 20:59: after a refused 'in to 50 mm' the run tried 'off the corner' from 150 mm away (IK flip) and
    ended with an error. Now a refused leg only skips that orientation; off / lift happen only after a touch."""
    from construct_robot.application import wire_tip_pivot as wp
    corner, _design, _result, _moves, _log = _hbeam_run(tmp_path, monkeypatch)     # (plan reused below)
    from construct_robot.core.tcp_calibration import random_pivot_plan
    design = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=wp.HBEAM_1G_ORIENTATIONS, seed=5,
                               up=wp.HBEAM_1G_PLATE_UP, lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=40)
    host, keyboard, log = _pivot_sim(corner, HBEAM_Q)
    move = host.node.run_sequence_cartesian_motion
    calls = {"in": 0}

    def refuse_third_in(step, execute):
        if step["path_kind"] == "pivot calibration in to 50 mm":
            calls["in"] += 1
            if calls["in"] == 2:                   # orientation 3
                log["moves"].append("refused")
                return False, "Planned trajectory leaves the requested Cartesian path (IK branch change)"
        return move(step, execute)
    host.node.run_sequence_cartesian_motion = refuse_third_in
    result = wp.PivotRotationRun(host).run(corner, HBEAM_Q, HBEAM_MODEL, 0.1, lambda text: None, keyboard,
                                           up=wp.HBEAM_1G_LIFT_DIR, plan=design["plan"],
                                           turn_away_m=wp.HBEAM_1G_TURN_AWAY_M, clear=wp.HBEAM_1G_CLEAR)
    n = wp.HBEAM_1G_ORIENTATIONS
    assert len(result["samples"]) == n - 1 and len(result["skipped"]) == 1
    after = log["moves"][log["moves"].index("refused") + 1]
    assert after == "pivot calibration turn (away)"                  # straight on to the next orientation
    assert log["moves"].count("pivot calibration off the corner") == n   # start + after each of the n-1 touches
    np.testing.assert_allclose(result["tip_tcp_m"], TIP, atol=1e-6)


def test_a_failed_back_off_after_a_touch_ends_with_the_samples_instead_of_an_error(tmp_path, monkeypatch):
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan
    corner = np.array([0.1144, -1.8273, 1.1568])
    design = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=wp.HBEAM_1G_ORIENTATIONS, seed=5,
                               up=wp.HBEAM_1G_PLATE_UP, lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=40)
    host, keyboard, log = _pivot_sim(corner, HBEAM_Q)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    move = host.node.run_sequence_cartesian_motion
    calls = {"lift": 0}

    def refuse_sixth_back_off(step, execute):
        if step["path_kind"] in ("pivot calibration lift", "pivot calibration off the corner"):
            calls["lift"] += 1
            if calls["lift"] >= 13:                # the back-off after the 6th touch (2 legs per back-off, start = 1)
                return False, "refused"
        return move(step, execute)
    host.node.run_sequence_cartesian_motion = refuse_sixth_back_off
    result = wp.PivotRotationRun(host).run(corner, HBEAM_Q, HBEAM_MODEL, 0.1, lambda text: None, keyboard,
                                           up=wp.HBEAM_1G_LIFT_DIR, plan=design["plan"],
                                           turn_away_m=wp.HBEAM_1G_TURN_AWAY_M, clear=wp.HBEAM_1G_CLEAR)
    assert len(result["samples"]) == 6 and result["skipped"][-1].startswith("중단")
    assert log["outputs"] == [(0, True)]


def test_ik_precheck_drops_orientations_that_flip_and_follows_the_run_order():
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan
    corner = np.array([0.1144, -1.8273, 1.1568])
    plan = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=8, seed=5, up=wp.HBEAM_1G_PLATE_UP,
                             lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=40)["plan"]
    bad = np.asarray(plan[3]["quat"], float)
    seeds = []

    def solve(position, quat, seed, collisions=True):   # fake IK: joints follow the pose; orientation 4 flips
        seeds.append(np.asarray(seed, float))
        q = np.asarray(quat, float) * np.sign(np.asarray(quat, float) @ HBEAM_Q)
        joints = np.concatenate([np.asarray(position, float), q[:3]])
        if abs(abs(float(np.asarray(quat, float) @ bad)) - 1.0) < 1e-12:
            joints[3] += np.pi                  # the flip
        return joints
    start = np.concatenate([corner, HBEAM_Q[:3]])
    kept, dropped = wp.ik_feasible_plan(plan, corner, HBEAM_MODEL, wp.HBEAM_1G_LIFT_DIR, wp.HBEAM_1G_TURN_AWAY_M,
                                        wp.HBEAM_1G_CLEAR, solve, start)
    assert [t["label"] for t in kept] == [t["label"] for i, t in enumerate(plan) if i != 3]
    assert len(dropped) == 1 and "점프" in dropped[0][1]
    poses = wp.pivot_leg_poses(plan[1]["quat"], plan[2]["quat"], corner, HBEAM_MODEL, wp.HBEAM_1G_LIFT_DIR, 0.150,
                               wp.HBEAM_1G_CLEAR)
    from construct_robot.core.tcp_calibration import tip_vector
    tips = [p + tip_vector(q, HBEAM_MODEL) for p, q in poses]
    np.testing.assert_allclose(tips[0], corner, atol=1e-9)                       # from the previous touch
    assert max(t[1] for t in tips) == pytest.approx(corner[1] + 0.150)         # turns 150 mm toward the robot
    assert any(np.allclose(t, corner, atol=1e-9) for t in tips[1:])            # down to the corner again


def test_hbeam_design_is_ik_prechecked_before_any_motion():
    from types import SimpleNamespace
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.gui.precision_sensing_test_panel import PrecisionSensingTestPanel
    corner = np.array([0.1144, -1.8273, 1.1568])
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    calls = []

    def solve_ik(group, pose, joint_names, seed, avoid_collisions=False):
        calls.append(avoid_collisions)
        q = np.array([pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w])
        q = q * np.sign(q @ HBEAM_Q)
        return dict(zip(joint_names, [pose.position.x, pose.position.y, pose.position.z, *q[:3]])), None
    touch_checks = []

    def validity(group, joint_names=None, positions=None):
        if joint_names is not None:                  # a touch pose: the wire on the H-beam is expected
            touch_checks.append(positions)
            return False, ["wire <-> hbeam"], [("hongik_welding_wire_link", "hongik_hbeam_link")]
        return True, [], []
    node = SimpleNamespace(
        capture_measured_teaching_snapshot=lambda group, name: (names, (*corner, *HBEAM_Q[:3]), None, {}),
        _solve_tcp_ik=solve_ik, check_state_validity=validity)
    panel = SimpleNamespace(host=SimpleNamespace(node=node), touch_run=None,
                            HBEAM_IK_DESIGNS=PrecisionSensingTestPanel.HBEAM_IK_DESIGNS)
    design = PrecisionSensingTestPanel._hbeam_ik_checked_design(panel, corner, HBEAM_Q, HBEAM_MODEL, [], lambda t: None)
    assert len(design["plan"]) == wp.HBEAM_1G_ORIENTATIONS and design["dropped"] == [] and len(calls) > 50
    assert True in calls and False in calls          # collision-checked away from the corner, not at the touch
    assert touch_checks                              # ... where only the wire may meet the work
    scanner = [("hongik_eoat_scanner_link", "hongik_hbeam_link")]

    def scanner_hits(group, joint_names=None, positions=None):
        return (True, [], []) if joint_names is None else (False, ["scanner <-> hbeam"], scanner)
    node.check_state_validity = scanner_hits
    with pytest.raises(RuntimeError, match="IK 사전 검사"):          # every touch hits: no plan, nothing moves
        PrecisionSensingTestPanel._hbeam_ik_checked_design(panel, corner, HBEAM_Q, HBEAM_MODEL, [], lambda t: None)
    node.check_state_validity = validity
    node.check_state_validity = lambda group: (False, ["hongik_gas_nozzle_link <-> hongik_hbeam_link 2.0 mm"],
                                               [("hongik_gas_nozzle_link", "hongik_hbeam_link")])
    with pytest.raises(RuntimeError, match="충돌 상태"):
        PrecisionSensingTestPanel._hbeam_ik_checked_design(panel, corner, HBEAM_Q, HBEAM_MODEL, [], lambda t: None)


def test_cable_model_contacts_of_the_start_posture_are_allowed_for_the_run_only():
    from types import SimpleNamespace
    from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix
    from construct_robot.core.collision_matrix import acm_allowing, cable_only
    from construct_robot.gui.precision_sensing_test_panel import PrecisionSensingTestPanel
    base = AllowedCollisionMatrix(entry_names=["right_manipulator_link4", "hongik_torch_cable", "hongik_hbeam_link"],
                                  entry_values=[AllowedCollisionEntry(enabled=[False] * 3) for _ in range(3)])
    pair = ("right_manipulator_link4", "hongik_torch_cable")
    allowed = acm_allowing(base, [pair])
    assert allowed.entry_values[0].enabled[1] and allowed.entry_values[1].enabled[0]
    assert not any(allowed.entry_values[2].enabled) and not any(base.entry_values[0].enabled)   # copy, rest kept
    assert cable_only([pair]) and not cable_only([pair, ("hongik_gas_nozzle_link", "hongik_hbeam_link")])
    applied = []
    node = SimpleNamespace(check_state_validity=lambda group: (False, ["link4 <-> cable 17.1 mm"], [pair]),
                           read_allowed_collision_matrix=lambda: base, apply_allowed_collision_matrix=applied.append)
    panel = SimpleNamespace(host=SimpleNamespace(node=node, post=lambda fn, *a: None, log=None))
    restore = PrecisionSensingTestPanel._hbeam_allow_cable_contacts(panel, lambda text: None)
    assert restore is base and applied[0].entry_values[0].enabled[1]
    node.check_state_validity = lambda group: (False, ["nozzle <-> hbeam"], [("hongik_gas_nozzle_link",
                                                                              "hongik_hbeam_link")])
    assert PrecisionSensingTestPanel._hbeam_allow_cable_contacts(panel, lambda text: None) is None
    assert len(applied) == 1                                          # a real contact is never allowed
    wire = ("hongik_hbeam_link", "hongik_welding_wire_link")         # 2026-11-22: the wire left on the corner
    node.check_state_validity = lambda group: (False, ["hbeam <-> wire 0.2 mm"], [wire, pair])
    assert PrecisionSensingTestPanel._hbeam_allow_cable_contacts(panel, lambda text: None) is base
    assert applied[-1].entry_values[1].enabled[0]                     # link4 / cable allowed as well
    names = applied[-1].entry_names
    i, j = names.index("hongik_hbeam_link"), names.index("hongik_welding_wire_link")
    assert applied[-1].entry_values[i].enabled[j] and applied[-1].entry_values[j].enabled[i]
    scanner = ("hongik_eoat_scanner_link", "hongik_hbeam_link")
    node.check_state_validity = lambda group: (False, ["wire", "scanner"], [wire, scanner])
    assert PrecisionSensingTestPanel._hbeam_allow_cable_contacts(panel, lambda text: None) is None


def test_a_torch_off_the_hbeam_posture_is_checked_turning_to_it_away_from_the_corner():
    """Operator 2026-11-22: orientation 1 is the H-beam 1G posture; another current torch is taken off the corner and
    turned to it 150 mm toward the robot - the IK pre-check follows that turn from the current torch."""
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan, tip_vector
    corner = np.array([0.1144, -1.8273, 1.1568])
    plan = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=6, seed=5, up=wp.HBEAM_1G_PLATE_UP,
                             lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=20)["plan"]
    now = compose(quat_axis_angle((0, 0, 1), 25), HBEAM_Q)          # the torch 25 deg off the H-beam posture
    seen = []

    def solve(position, quat, seed, collisions=True):
        seen.append((np.asarray(position, float), np.asarray(quat, float)))
        return np.asarray(seed, float)                              # no joint jump
    kept, dropped = wp.ik_feasible_plan(plan, corner, HBEAM_MODEL, wp.HBEAM_1G_LIFT_DIR, wp.HBEAM_1G_TURN_AWAY_M,
                                        wp.HBEAM_1G_CLEAR, solve, np.zeros(6), current_quat=now)
    assert len(kept) == len(plan) and not dropped
    first_leg = seen[:len(wp.pivot_leg_poses(now, plan[0]["quat"], corner, HBEAM_MODEL, wp.HBEAM_1G_LIFT_DIR, 0.150,
                                             wp.HBEAM_1G_CLEAR, first=True))]
    angles = [math.degrees(2 * math.acos(min(1.0, abs(float(q @ HBEAM_Q))))) for _p, q in first_leg]
    assert angles[0] == pytest.approx(25.0, abs=1e-6) and angles[-1] == pytest.approx(0.0, abs=1e-6)
    turning = [p + tip_vector(q, HBEAM_MODEL) for p, q in first_leg if 0.5 < math.degrees(
        2 * math.acos(min(1.0, abs(float(q @ HBEAM_Q))))) < 24.5]
    assert turning and all(t[1] - corner[1] > 0.149 for t in turning)   # every intermediate turn is 150 mm away


def test_only_the_wire_may_touch_the_hbeam():
    from construct_robot.core.collision_matrix import unexpected_contacts
    assert unexpected_contacts([("hongik_welding_wire_link", "hongik_hbeam_link"),
                                ("hongik_hbeam_link", "hongik_contact_tip_link")]) == []
    assert unexpected_contacts([("hongik_eoat_scanner_link", "hongik_hbeam_link")]) == [
        ("hongik_eoat_scanner_link", "hongik_hbeam_link")]


def test_a_touch_elsewhere_is_ignored_and_the_run_waits_for_the_corner(tmp_path, monkeypatch):
    """22:1x: re-angling at the last orientation the wire met the work 42 mm from the corner; that DI0 edge was taken
    as the sample (rms 12.9 mm). Now it is ignored and Keyboard Teaching stays on for the real touch."""
    import threading
    from construct_robot.application import wire_tip_pivot as wp
    from construct_robot.core.tcp_calibration import random_pivot_plan
    corner = np.array([0.1144, -1.8273, 1.1568])
    plan = random_pivot_plan(corner, HBEAM_Q, HBEAM_MODEL, count=6, seed=5, up=wp.HBEAM_1G_PLATE_UP,
                             lift_dir=wp.HBEAM_1G_LIFT_DIR, candidate_sets=20)["plan"]
    host, sim_keyboard, log = _pivot_sim(corner, HBEAM_Q, operator_tip=HBEAM_MODEL)
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    node = host.node
    touches = {"n": 0}
    messages = []

    def keyboard(enable):
        sim_keyboard(enable)                       # the true tip on the corner, DI0 ON
        if enable:
            touches["n"] += 1
            if touches["n"] == 4:                  # this time the wire first meets the tab 42 mm away
                real = copy.deepcopy(node._current_tcp_pose("right_manipulator"))
                wrong = copy.deepcopy(real)
                wrong.position.y -= 0.042
                node._current_tcp_pose = (lambda pose: (lambda group: copy.deepcopy(pose)))(wrong)

                def lift_and_retouch():
                    node.node_touch_input_states["right"] = False
                    threading.Event().wait(0.1)
                    node._current_tcp_pose = (lambda pose: (lambda group: copy.deepcopy(pose)))(real)
                    node.node_touch_input_states["right"] = True
                threading.Timer(0.15, lift_and_retouch).start()
    import copy
    result = wp.PivotRotationRun(host).run(corner, HBEAM_Q, HBEAM_MODEL, 0.1, messages.append, keyboard,
                                           up=wp.HBEAM_1G_LIFT_DIR, plan=plan,
                                           turn_away_m=wp.HBEAM_1G_TURN_AWAY_M, clear=wp.HBEAM_1G_CLEAR,
                                           touch_guard_m=wp.HBEAM_1G_TOUCH_GUARD_M)
    assert any("터치 무시" in m and "42 mm" in m for m in messages)
    assert len(result["samples"]) == 6 and result["rms_m"] < 1e-6


def test_a_sample_touched_elsewhere_is_dropped_from_the_fit():
    from construct_robot.application import wire_tip_pivot as wp
    good = captures([((1, 0, 0), 0), ((1, 0, 0), 20), ((1, 0, 0), -20), ((0, 1, 0), 20), ((0, 1, 0), -20),
                     ((0, 0, 1), 25)])
    bad_p, bad_q = captures([((1, 1, 0), 15)])[0]
    samples = good + [(bad_p + np.array([0.0, -0.042, 0.0]), bad_q)]
    result = dict(pivot_calibration(samples), samples=samples)
    clean = wp.drop_gross_outliers(result)
    assert clean["dropped_samples"][0][0] == 7 and len(clean["samples"]) == 6
    np.testing.assert_allclose(clean["tip_tcp_m"], TIP, atol=1e-6)
    keep = wp.drop_gross_outliers(dict(pivot_calibration(good), samples=good))
    assert keep["dropped_samples"] == [] and len(keep["samples"]) == 6


def test_runs_on_different_corners_are_pooled_into_one_tip(tmp_path, monkeypatch):
    """23:2x: one 7-touch run leaves the tip +-4 mm along the wire; the runs of the same wire share the tip, each with
    its own corner."""
    import datetime as dt
    import yaml
    from construct_robot.application import wire_tip_pivot as wp
    monkeypatch.setattr(tc, "_teaching_dir", lambda: tmp_path)
    (tmp_path / "history").mkdir()
    rng = np.random.default_rng(7)
    corners = [np.array([0.10, -1.816, 1.148]), np.array([0.012, -1.672, 1.153]), np.array([0.10, -1.816, 1.149])]
    rotations = [((1, 0, 0), 0), ((1, 0, 0), 20), ((1, 0, 0), -20), ((0, 1, 0), 20), ((0, 1, 0), -20), ((0, 0, 1), 25),
                 ((1, 1, 0), 15)]
    now = dt.datetime(2026, 11, 22, 23, 30)
    singles = []
    for k, corner in enumerate(corners):
        samples = []
        for axis, deg in rotations:
            q = compose(quat_axis_angle(axis, deg), DOWN)
            samples.append(((corner - quat_matrix(q) @ TIP + rng.normal(0, 0.0015, 3)).tolist(), [float(v) for v in q]))
        if k == 1:
            samples[3] = ((np.array(samples[3][0]) + [0, -0.042, 0]).tolist(), samples[3][1])   # touched elsewhere
        name = (tmp_path / "history" / f"wire_tip_pivot_hbeam_1g_2026112{k}-0000_previous.yaml") if k < 2 else (
            tmp_path / wp.HBEAM_1G_REPORT)
        name.write_text(yaml.safe_dump({"computed": f"20261122-2{k}0000", "samples": [
            {"position_m": p, "orientation_xyzw": q} for p, q in samples],
            "report": {"computed": f"20261122-2{k}0000", "stickout_mm": 19.5}}))
        clean = [s for i, s in enumerate(samples) if not (k == 1 and i == 3)]
        singles.append(pivot_calibration([(np.array(p), np.array(q)) for p, q in clean])["tip_tcp_m"])
    runs = wp.hbeam_runs_for_pool(19.5, now=now)
    assert [len(r["samples"]) for r in runs] == [7, 7, 7]
    assert wp.hbeam_runs_for_pool(18.0, now=now) == []                         # another wire: not pooled
    assert wp.hbeam_runs_for_pool(19.5, now=now + dt.timedelta(hours=30)) == []
    pooled = wp.pooled_pivot(runs)
    assert len(pooled["samples"]) == 20 and len(pooled["dropped_samples"]) == 1
    assert np.linalg.norm(pooled["tip_tcp_m"] - TIP) < 0.006
    np.testing.assert_allclose(pooled["points_world_m"][1], corners[1], atol=0.006)
    report = wp.evaluate_hbeam_1g(dict(pooled, stickout_mm=19.5), TIP, now=now)
    assert report["reasons"] == [] and report["pooled_runs"] == [r["computed"] for r in runs]
    assert report["old_model_rms_mm"] < 5.0                                    # per run, not across the corners


def test_pooling_three_runs_shrinks_the_tip_error():
    from construct_robot.application import wire_tip_pivot as wp
    rotations = [((1, 0, 0), 0), ((1, 0, 0), 20), ((1, 0, 0), -20), ((0, 1, 0), 20), ((0, 1, 0), -20), ((0, 0, 1), 25),
                 ((1, 1, 0), 15)]
    corners = [np.array([0.10, -1.816, 1.148]), np.array([0.012, -1.672, 1.153]), np.array([0.10, -1.816, 1.149])]
    single, pooled = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        runs = []
        for corner in corners:
            samples = []
            for axis, deg in rotations:
                q = np.array(compose(quat_axis_angle(axis, deg), DOWN))
                samples.append((corner - quat_matrix(q) @ TIP + rng.normal(0, 0.0015, 3), q))
            runs.append({"computed": str(seed), "samples": samples})
        single.append(np.linalg.norm(pivot_calibration(runs[0]["samples"])["tip_tcp_m"] - TIP))
        pooled.append(np.linalg.norm(wp.pooled_pivot(runs)["tip_tcp_m"] - TIP))
    assert np.median(pooled) < 0.75 * np.median(single)


def test_the_keyboard_rotation_centre_uses_the_calibrated_tip_in_the_calibration_tasks(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from construct_robot.gui.precision_sensing_test_panel import PrecisionSensingTestPanel
    from construct_robot.gui.weld_action_gui import WeldActionGui

    path = tmp_path / "isolated_teaching" / "wire_tip_offset.yaml"
    assert tc.stickout_mm() == tc.NOMINAL_STICKOUT_MM
    assert WeldActionGui._keyboard_pivot_offset("right", calibrated=True) == pytest.approx([0., 0., .018])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("tip_tcp_m: [0.0045, -0.002, 0.0321]\nstickout_mm_at_calibration: 19.5\nstickout_mm: 19.5\n")
    tc.set_stickout(20.0)
    calibrated = [0.0045, -0.002, 0.0326]
    np.testing.assert_allclose(tc.stickout_tip_tcp_m(), [0.0, 0.0, 0.020])
    np.testing.assert_allclose(WeldActionGui._keyboard_pivot_offset("right"), [0.0, 0.0, 0.020])
    # The plate wire follows the Connection tab since 2026-11-29 (it was the fixed URDF 18 mm).
    assert WeldActionGui._keyboard_pivot_offset("right", plate=True, calibrated=True) == pytest.approx([0., 0., .020])
    assert WeldActionGui._keyboard_pivot_offset("left", calibrated=True) is None

    gui = object.__new__(WeldActionGui)
    gui._keyboard_wire_context = "calibrated"
    gui.keyboard_velocity_arm = None
    gui.node = SimpleNamespace(publish_wire_tip_tf=Mock(), publish_wire_model=Mock())
    panel = SimpleNamespace(host=gui)
    selected = gui._selected_keyboard_pivot("right")
    np.testing.assert_allclose(selected, calibrated)
    PrecisionSensingTestPanel.publish_wire_tip(panel)
    gui.node.publish_wire_tip_tf.assert_called_once_with(selected)
    gui.node.publish_wire_model.assert_called_once_with(.020, pivot_tcp_m=selected)

    gui.keyboard_velocity_arm = "right"
    gui.node.keyboard_pivot_offsets = {"right": selected}
    tc.set_stickout(21.0)
    length, pivot = gui._keyboard_wire_preview()
    assert length == pytest.approx(.021) and pivot == selected
    gui.keyboard_velocity_arm = None
    np.testing.assert_allclose(gui._keyboard_wire_preview()[1], [0.0045, -0.002, 0.0336])


def test_wire_model_shows_the_stickout_and_the_selected_rotation_centre():
    from construct_robot.nodes.weld_runtime_node import WeldGuiNode

    class Pub:
        def publish(self, message):
            self.message = message

    class Clock:
        def now(self):
            class T:
                def to_msg(self):
                    from builtin_interfaces.msg import Time
                    return Time()
            return T()

    node = WeldGuiNode.__new__(WeldGuiNode)
    node._wire_model_publisher = Pub()
    node.get_clock = Clock
    assert WeldGuiNode.publish_wire_model(node, 0.020)
    wire, tip = node._wire_model_publisher.message.markers
    assert wire.header.frame_id == "right_manipulator_ee_point" and wire.frame_locked
    assert (wire.scale.x, wire.scale.y, wire.scale.z) == pytest.approx((0.0012, 0.0012, 0.020))
    assert wire.pose.position.z == pytest.approx(0.010) and tip.pose.position.z == pytest.approx(0.020)
    calibrated = [-.00058, -.00441, .02571]
    assert WeldGuiNode.publish_wire_model(node, .020, pivot_tcp_m=calibrated)
    wire, pivot = node._wire_model_publisher.message.markers
    assert wire.scale.z == .020 and wire.pose.position.z == .010
    assert [getattr(pivot.pose.position, axis) for axis in "xyz"] == calibrated
    assert not WeldGuiNode.publish_wire_model(node, float("nan"))
