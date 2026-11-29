"""Four-pass teaching from the corrected scan estimate + taught pass orientations (no robot motion)."""

import json
from types import SimpleNamespace

from geometry_msgs.msg import Pose
import numpy as np
import pytest

from construct_robot.application import tcp_calibration as _tcp_cal


@pytest.fixture(autouse=True)
def no_calibrated_wire_tip(monkeypatch):
    """Independent of the cell's scan_teaching/wire_tip_offset.yaml."""
    monkeypatch.setattr(_tcp_cal, "load_offset", lambda path=None: None)


@pytest.fixture(autouse=True)
def no_cell_pass_postures(monkeypatch, tmp_path):
    """Independent of the cell's welding_3g/pass_postures (an empty posture folder)."""
    from construct_robot.application import pass_postures as _pp
    monkeypatch.setattr(_pp, "posture_directory", lambda position: tmp_path / "no_postures")
    monkeypatch.setattr(fp, "load_fill_reference", lambda: None)
    monkeypatch.setattr(fp, "load_cap_reference", lambda: None)
import yaml

from construct_robot.application import scan_correction as sc
from construct_robot.application import scan_four_pass as fp
from construct_robot.core.scan_reference import aim_from_tcp, tcp_from_aim
from construct_robot.io.teaching_yaml import read_pass_teaching_reference
from test_scan_reference import DOWN, L, TILTED, compose, quat_axis_angle

DZ = {1: 0.0, 2: 0.004, 3: 0.004, 4: 0.009}
AIM = {"start": np.array([0.005, -1.738, 0.563]), "goal": np.array([0.015, -1.539, 0.566])}
NAMES = [f"right_manipulator_joint{i}" for i in range(1, 7)]
ZERO = {"offsets_seam_m": {e: np.zeros(3) for e in ("start", "goal")}, "pass_deltas_seam_m": {},
        "reference_orientation_xyzw": DOWN}


def write_four_pass_estimate(tmp_path):
    out = tmp_path / "scan" / "hongik_estimate"
    (out / "kiro").mkdir(parents=True)
    (out / "estimate.json").write_text(json.dumps({"u": [0.0, -1.0, 0.0], "n_plate": [0.0, 0.0, 1.0], "bevel_sign_w": -1}))
    for k, dz in DZ.items():
        aims = {end: (AIM[end] + [0, 0, dz]).tolist() for end in AIM}
        pose = {f"current_{end}": {"position_m": dict(zip("xyz", map(float, tcp_from_aim(aims[end], TILTED, L)))),
                                   "orientation_xyzw": dict(zip("xyzw", map(float, TILTED)))} for end in AIM}
        (out / "kiro" / f"pass_{k}.yaml").write_text(yaml.safe_dump({"pass": k, **pose}))
        (out / "kiro" / f"pass_{k}_info.yaml").write_text(yaml.safe_dump({"derived": {"role": "root" if k == 1 else "fill",
            "frames": {"tcp_to_aim_point_mm": L * 1e3, "aim_point_World_m": aims}}}))
    return tmp_path / "scan"


@pytest.fixture
def teaching(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "TCP_TO_WIRE_TIP_M", None)       # the general mechanism (KIRO: 0)
    monkeypatch.setattr(sc, "scan_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(fp, "scan_teaching_dir", lambda: tmp_path / "teaching")
    monkeypatch.setattr(fp, "weld_feedback_dir", lambda: tmp_path / "weld_feedback")
    # the measured layout = the estimate's own pass heights (seam normal = World z here)
    monkeypatch.setattr(sc, "load_pass_layout",
                        lambda path=None: {k: {e: np.array([0.0, 0.0, DZ[k]]) for e in ("start", "goal")} for k in (2, 3, 4)})
    return tmp_path


Q13 = compose(quat_axis_angle((1, 0, 0), 10.0), DOWN)
Q2 = compose(quat_axis_angle((1, 0, 0), -15.0), DOWN)
Q4 = compose(quat_axis_angle((0, 1, 0), 5.0), DOWN)


def teach_all():
    seed = (NAMES, [0.1 * i for i in range(6)])
    fp.save_pass_orientation((1, 3), Q13, seed, (0, -1.7, 0.6), "I")
    fp.save_pass_orientation((2,), Q2, seed, (0, -1.7, 0.6), "O")
    fp.save_pass_orientation((4,), Q4, seed, (0, -1.7, 0.6), "P")
    return fp.load_pass_orientations()


def test_one_capture_serves_several_passes_and_only_orientation_is_kept(teaching):
    orientations = teach_all()
    assert sorted(orientations) == [1, 2, 3, 4]
    np.testing.assert_allclose(orientations[1]["quat"], orientations[3]["quat"])
    assert orientations[3]["captured_for"] == (1, 3) and orientations[2]["captured_for"] == (2,)
    fp.save_pass_orientation((2,), Q4, (NAMES, [0.0] * 6), (0, 0, 0), "O again")
    assert fp.load_pass_orientations()[2]["source"] == "O again"


def test_missing_orientations_are_refused_and_no_correction_uses_the_sensing(teaching):
    scan = write_four_pass_estimate(teaching)
    fp.save_pass_orientation((1, 3), Q13, (NAMES, [0.0] * 6), (0, 0, 0), "I")
    with pytest.raises(ValueError, match="pass\\(es\\) 2, 4"):
        fp.four_pass_targets(scan, ZERO, fp.load_pass_orientations())
    targets = fp.four_pass_targets(scan, None, teach_all())     # no correction: the sensed wire tips as they are
    np.testing.assert_allclose(aim_from_tcp(targets[1]["start"][0], targets[1]["start"][1], L), AIM["start"], atol=1e-12)


def test_pass_targets_keep_the_wire_tip_and_waits_sit_above_their_own_wire_tip(teaching):
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    targets = fp.four_pass_targets(scan, ZERO, orientations, relative="hongik_aim")   # Hongik's wire-tip layout
    for k, row in targets.items():
        q = orientations[k]["quat"]
        for end in ("start", "goal"):
            tcp, quat = row[end]
            np.testing.assert_allclose(quat, q)
            np.testing.assert_allclose(aim_from_tcp(tcp, q, L), AIM[end] + [0, 0, DZ[k]], atol=1e-12)
            wait, wq = row[f"{end}_wait"]
            np.testing.assert_allclose(wq, q)
            # start / goal wait: 5 mm straight above this pass's own wire tip (a Hongik estimate has no groove
            # ends, so pass 2 keeps its own tip instead of the groove centre)
            np.testing.assert_allclose(aim_from_tcp(wait, q, L), AIM[end] + [0, 0, DZ[k] + 0.005], atol=1e-12)
        for pose_name, end in (("weld_wait", "start"), ("weld_finish", "goal")):
            tcp, quat = row[pose_name]
            np.testing.assert_allclose(quat, q)                               # each pass's own orientation
            np.testing.assert_allclose(aim_from_tcp(tcp, q, L), AIM[end] + [0, 0, DZ[k] + 0.100], atol=1e-12)


def test_pass_2_waits_move_across_the_seam_onto_the_groove_centre(tmp_path):
    import json
    from construct_robot.application.kiro_estimate import to_groove_centre
    est = tmp_path / "hongik_estimate"
    est.mkdir()
    # seam along +X, plate normal +Z -> w = +Y; bevel on -w, so the 90 deg face is toward +Y; gap 6 mm
    json.dump({"estimator": "kiro", "u": [1, 0, 0], "n_plate": [0, 0, 1], "bevel_sign_w": -1,
               "groove": {"root_gap_mm": 6.0}, "ends": {"S": {"point_m": [0, 0, 0]}, "E": {"point_m": [0.2, 0, 0]}}},
              open(est / "estimate.json", "w"))
    moved = to_groove_centre(tmp_path, [0.05, 0.002, 0.005])                  # P2 tip: 2 mm across, 5 mm up
    np.testing.assert_allclose(moved, [0.05, 0.003, 0.005], atol=1e-12)        # centre = 3 mm across, same height
    biased = to_groove_centre(tmp_path, [0.05, 0.002, 0.005], bevel_bias_m=0.00045)    # toward the bevel
    np.testing.assert_allclose(biased, [0.05, 0.003 - 0.00045, 0.005], atol=1e-12)
    root = to_groove_centre(tmp_path, [0.05, 0.002, 0.005], from_bevel_corner_m=fp.ROOT_AIM_FROM_BEVEL_CORNER_3G_M)
    np.testing.assert_allclose(root, [0.05, 0.00225, 0.005], atol=1e-12)        # 3G root: floor centre, 2.25 mm


@pytest.mark.parametrize("bevel_sign", (-1, 1))
def test_flat_plate_root_waits_centre_in_the_gap_and_preserve_the_aim(teaching, monkeypatch, bevel_sign):
    from construct_robot.application import kiro_estimate as ke

    scan = write_four_pass_estimate(teaching)
    path = scan / "hongik_estimate/estimate.json"
    estimate = json.loads(path.read_text())
    root = dict(start=AIM["start"], goal=np.array([AIM["start"][0], *AIM["goal"][1:]]))
    estimate.update(estimator="kiro", bevel_sign_w=bevel_sign, groove={"root_gap_mm": 6.0},
                    ends={name: {"point_m": root[end].tolist()} for name, end in (("S", "start"), ("E", "goal"))})
    path.write_text(json.dumps(estimate))
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda *args, **kwargs: None)
    orientations = teach_all()
    postures = {1: {"states": {
        name: {"orientation_xyzw": quat, "names": NAMES, "positions": [0.1] * 6}
        for name, quat in (("weld_start", Q13), ("weld_end", Q2))
    }}}
    row = fp.four_pass_targets(scan, None, orientations, passes=(1,), plate_postures=postures)[1]
    legacy = fp.four_pass_targets(scan, None, orientations, passes=(1,))[1]
    for end, far_wait, quat in (("start", "weld_wait", Q13), ("goal", "weld_finish", Q2)):
        np.testing.assert_allclose(row[end][1], quat)
        np.testing.assert_allclose(aim_from_tcp(*row[end], L), AIM[end], atol=1e-12)
        np.testing.assert_allclose(aim_from_tcp(*legacy[f"{end}_wait"], L), AIM[end] + [0, 0, .005], atol=1e-12)
        centre = np.array([root[end][0] - bevel_sign * .003, *AIM[end][1:]])
        for name, lift in ((f"{end}_wait", .005), (far_wait, .100)):
            np.testing.assert_allclose(aim_from_tcp(*row[name], L), centre + [0, 0, lift], atol=1e-12)


def test_written_pass_files_load_as_4_pass_teaching(teaching):
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    folder, targets = fp.write_four_pass_teaching(scan, ZERO, orientations)
    assert folder == teaching / "weld_feedback" / "scan_four_pass_scan" and fp.latest_four_pass_dir() == folder
    for k in fp.PASSES:
        ref = read_pass_teaching_reference(folder / f"pass_{k}.yaml", k)
        assert ref["requires_ik"] is True and ref["reference_kind"] == "saved_pass_teaching"
        for endpoint in ("start_wait", "start", "goal_wait", "goal"):
            p, o = ref[endpoint].position, ref[endpoint].orientation
            np.testing.assert_allclose((p.x, p.y, p.z), targets[k][endpoint][0])
            np.testing.assert_allclose((o.x, o.y, o.z, o.w), orientations[k]["quat"])
            assert ref["joint_states"][endpoint] == (tuple(NAMES), tuple(orientations[k]["joints"][1]))
    assert (sc.history_dir(scan) / "four_pass" / "pass_4.yaml").is_file()
    p4 = read_pass_teaching_reference(folder / "pass_4.yaml", 4)
    assert p4["weave_geometry"]["reference"] == "scan_plate_plane"
    np.testing.assert_allclose(p4["weave_geometry"]["normal_world"], [0, 0, 1])
    (folder / "npz").mkdir()
    (folder / "npz" / "initial_scan.npz").write_bytes(b"raw scan must stay out of teaching history")
    (folder / "cycle.log").write_text("immutable execution log")
    fp.write_four_pass_teaching(scan, ZERO, orientations)
    assert sorted(p.name for p in (sc.history_dir(scan) / "four_pass").iterdir()) == [
        f"pass_{k}.yaml" for k in range(1, 5)]
    assert (folder / "cycle.log").read_text() == "immutable execution log"


def test_writer_resolves_seed_from_one_target_snapshot(teaching, monkeypatch):
    from unittest.mock import Mock
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    calculate = Mock(wraps=fp.four_pass_targets)
    monkeypatch.setattr(fp, "four_pass_targets", calculate)
    seed = (NAMES, [0.2] * 6)
    resolve = Mock(return_value=seed)
    folder, targets = fp.write_four_pass_teaching(scan, ZERO, orientations, resolve_ik_seed=resolve)
    assert calculate.call_count == 1
    assert resolve.call_args.args[0] is targets
    for k in fp.PASSES:
        ref = read_pass_teaching_reference(folder / f"pass_{k}.yaml", k)
        assert ref["requires_ik"] is True
        assert ref["joint_states"]["start"] == (tuple(NAMES), tuple(seed[1]))
        np.testing.assert_array_equal(
            [getattr(ref["start"].position, a) for a in "xyz"], targets[k]["start"][0])


def test_seed_failure_writes_no_pass_files(teaching):
    scan = write_four_pass_estimate(teaching)
    destination = teaching / "failed_seed"

    def fail(_targets):
        raise ValueError("IK not reachable")

    with pytest.raises(ValueError, match="not reachable"):
        fp.write_four_pass_teaching(scan, ZERO, teach_all(), out_dir=destination, resolve_ik_seed=fail)
    assert not destination.exists()


def test_plate_weave_uses_the_measured_plane_normal_before_seam_orthogonalization(teaching):
    scan = write_four_pass_estimate(teaching)
    path = scan / "hongik_estimate" / "estimate.json"
    doc = json.loads(path.read_text())
    doc["n_plate"] = [0.1, 0.2, 1.0]
    path.write_text(json.dumps(doc))
    detail = sc.load_estimate_detail(scan)
    normal = np.array(doc["n_plate"]) / np.linalg.norm(doc["n_plate"])
    assert not np.allclose(normal, detail["frame"].n)
    p4 = fp.four_pass_targets(scan, ZERO, teach_all())[4]
    direction = np.asarray(p4["weave_geometry"]["transverse_vector_world"])
    np.testing.assert_allclose(p4["weave_geometry"]["normal_world"], normal)
    assert abs(direction @ normal) < 1e-12
    assert abs(direction @ (p4["goal"][0] - p4["start"][0])) < 1e-12


def test_pass2_origin_calibration_propagates_design_to_all_four_pass_files(teaching):
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    for end in ("start", "goal"):
        # Stale P1/P4 positions must not override a newly calibrated groove origin.
        sc.save_reference(1, end, AIM[end] + [0.01, 0, 0.02], Q13, "old root")
        sc.save_reference(4, end, AIM[end] + [0.02, 0, 0.03], Q4, "old cap")
        tip2 = AIM[end] + [0.003, 0, -0.008] + [0.002, 0, 0.005]
        sc.save_reference(2, end, tcp_from_aim(tip2, Q2, L), Q2, "P2 fitted to specimen")
    sc.compute_correction(scan, anchor_pass=2)
    correction = sc.load_correction()
    folder, targets = fp.write_four_pass_teaching(scan, correction, orientations, out_dir=teaching / "calibrated")
    expected_design = {1: [0, 0, 0], 2: [0.002, 0, 0.005], 3: [-0.004, 0, 0.0065], 4: [0, 0, 0.010]}
    for k in fp.PASSES:
        written = yaml.safe_load((folder / f"pass_{k}.yaml").read_text())
        assert written["generated_from"]["position_anchor_pass"] == 2
        assert written["requires_ik"] is True
        for end in ("start", "goal"):
            tcp, q = targets[k][end]
            np.testing.assert_allclose(aim_from_tcp(tcp, q, L),
                                       AIM[end] + [0.003, 0, -0.008] + expected_design[k], atol=1e-12)
            np.testing.assert_allclose(q, orientations[k]["quat"])


def test_estimated_moves_use_the_taught_pass_orientation(teaching):
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    current = Pose()
    current.orientation.w = 1.0
    target, info = sc.estimated_move_target(scan, "Pass 2 goal", current, ZERO, orientations=orientations)
    o = target.orientation
    assert info["pass_orientation"]
    np.testing.assert_allclose((o.x, o.y, o.z, o.w), orientations[2]["quat"])
    p = target.position
    np.testing.assert_allclose(aim_from_tcp((p.x, p.y, p.z), orientations[2]["quat"], L), AIM["goal"] + [0, 0, DZ[2]],
                               atol=1e-12)
    _target, info = sc.estimated_move_target(scan, "Pass 2 goal", current, ZERO, orientations={})
    assert not info["pass_orientation"]


def test_orientation_angles_are_reported_in_the_seam_frame(teaching):
    scan = write_four_pass_estimate(teaching)
    angles = fp.orientation_angles(scan, teach_all())
    assert set(angles) == {1, 2, 3, 4}
    assert angles[1] == angles[3] and angles[1] != angles[2]


def test_generated_files_load_in_4_pass_and_apply_resolves_every_pose_by_ik(teaching, monkeypatch):
    from test_multipass_controller import InlineThread, make_host
    from construct_robot.application import multipass_controller as controller_module
    scan = write_four_pass_estimate(teaching)
    orientations = teach_all()
    folder, targets = fp.write_four_pass_teaching(scan, ZERO, orientations, out_dir=teaching / "fp")
    host, controller = make_host(folder)
    assert controller.load_references()                     # "Load 4 references"
    assert not any(kind == "error" for kind, *_ in host.calls)
    monkeypatch.setattr(controller_module.threading, "Thread", InlineThread)
    host.selected = 2
    host.linear_tcp_endpoints = [None, None]
    host._invalidate_seam_correction_runtime = lambda *a, **k: None
    host._seam_reference_yaml_path = lambda group: teaching / "seam_ref.yaml"
    host._initial_state_yaml_path = lambda group, name: teaching / f"init_{name}.yaml"
    host.teaching_pose_changed = lambda: None
    controller.load_saved_teaching_for_selected_pass()
    (ik_targets,), _ = host.node.resolve_tcp_joint_states.call_args
    by_name = {t[4]: t for t in ik_targets}
    assert set(by_name) == {"weld_start_wait", "weld_start", "weld_goal_wait", "weld_end", "weld_wait", "weld_finish"}
    for name, key in (("weld_wait", "weld_wait"), ("weld_finish", "weld_finish"), ("weld_start", "start")):
        p = by_name[name][2].position
        np.testing.assert_allclose((p.x, p.y, p.z), targets[2][key][0])
    assert by_name["weld_wait"][0] == "start" and by_name["weld_finish"][0] == "goal"
    for name, target in by_name.items():                      # IK starts from the file's joints (arm branch)
        assert target[5] == tuple(orientations[2]["joints"][1])


def test_seeded_ik_refuses_another_arm_branch_and_retries_from_the_current_joints(monkeypatch):
    import math
    from types import SimpleNamespace
    from unittest.mock import Mock
    from builtin_interfaces.msg import Time
    from construct_robot.nodes import weld_runtime_node as node_module
    monkeypatch.setattr(node_module.rclpy, "ok", lambda: True)
    stored = (4.95, 1.25, 1.38, 5.11, 0.10, -0.25)              # the vertical capture used as the seed
    working = (5.24, 1.25, 1.92, 3.79, 1.18, 1.26)               # the tilted pose the arm is in (2026-10-15 log)
    flipped = (-1.16, 2.92, -1.73, -3.76, 5.34, 1.87)            # the elbow-flipped weld_wait solution

    def run(solution, current):
        posted, seeds = [], []
        response = SimpleNamespace(error_code=SimpleNamespace(val=1), solution=SimpleNamespace(
            joint_state=SimpleNamespace(name=list(NAMES), position=list(solution))))

        def call_async(request):
            seeds.append(tuple(request.ik_request.robot_state.joint_state.position))
            future = SimpleNamespace(result=lambda: response)
            future.add_done_callback = lambda cb: cb(future)
            return future
        host = SimpleNamespace(ik_client=SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=call_async),
                               get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=Time)),
                               get_logger=Mock(), latest_joint_positions=dict(zip(NAMES, current)),
                               ui=SimpleNamespace(post=lambda fn, *a: posted.append((fn, a)),
                                                  apply_corrected_tcp_joint_state="apply",
                                                  corrected_tcp_joint_state_failed="failed"))
        host._solve_tcp_ik = lambda *a: node_module.WeldGuiNode._solve_tcp_ik(host, *a)
        node_module.WeldGuiNode.resolve_tcp_joint_state(host, "right_manipulator", Pose(), NAMES, "goal", "weld_finish",
                                                         stored)
        return posted, seeds
    posted, seeds = run(flipped, working)                         # flipped from both seeds: refused, not saved
    assert posted == [("failed", posted[0][1])] and posted[0][1][2].count("another arm branch") == 2
    assert seeds == [stored, working]
    posted, seeds = run(working, working)                         # the wrist turns ~80-90 deg from the stored seed
    assert posted[0][0] == "apply" and seeds == [stored]
    turned = (working[0] - 2 * math.pi,) + working[1:]           # KDL: the same pose one turn away on joint 1
    posted, seeds = run(turned, working)
    assert posted[0][0] == "apply" and posted[0][1][4][0] == pytest.approx(working[0])
    far = tuple(v + math.radians(70) for v in working[:3]) + working[3:]
    posted, seeds = run(far, far)                                 # elbow 70 deg off the stored seed -> retry, accepted
    assert posted[0][0] == "apply" and seeds == [stored, far]


def test_corrected_named_pose_ik_keeps_the_wrist_near_the_stored_joints(monkeypatch):
    """KDL answered the P2 weld_wait with the flipped wrist (281 deg from the stored joints) -> no plan (2026-10-15)."""
    import math
    from types import SimpleNamespace
    from construct_robot.nodes import weld_runtime_node as node_module
    stored = (4.95, 1.25, 1.37, 5.115, 0.107, -0.246)
    flipped = (4.96 - 2 * math.pi, 1.22, 1.79 - 2 * math.pi, 0.20 - 2 * math.pi, -1.02, 4.81)
    upright = (4.96, 1.22, 1.79, 3.35, 1.02, 1.67)

    def solve(step, _pose):                                      # the wrist-turned seeds reach the upright wrist
        return upright if step["positions"][4] < 0 else flipped
    host = SimpleNamespace(latest_joint_positions={}, _cleaner_corrected_joint_target=solve)
    step = {"positions": stored, "joint_names": [f"right_manipulator_joint{i}" for i in range(1, 7)]}
    chosen = node_module.WeldGuiNode._closest_corrected_joint_target(host, step, None)
    assert chosen == pytest.approx(upright)
    host._cleaner_corrected_joint_target = lambda step, _pose: flipped
    with pytest.raises(RuntimeError, match="re-teach"):
        node_module.WeldGuiNode._closest_corrected_joint_target(host, step, None)


def test_a_taught_orientation_turns_with_the_specimen():
    """2026-11-06: the torch keeps its work / travel angles on a turned / tilted specimen (seam frame)."""
    import numpy as np
    from construct_robot.application.scan_four_pass import specimen_orientation
    from construct_robot.core.scan_reference import SeamFrame, quat_matrix, torch_angles
    q = np.array([0.7079, -0.671, 0.1501, 0.1617]); q /= np.linalg.norm(q)
    ref = SeamFrame.from_estimate([0.0, -1.0, 0.0], [0.0, 0.0, 1.0])
    yaw = np.radians(4.0)
    tilt = np.radians(2.0)
    u = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    now = SeamFrame.from_estimate(u, [np.sin(tilt), 0.0, np.cos(tilt)])
    entry = {"quat": q, "seam_frame": {"u": ref.u.tolist(), "n": ref.n.tolist(), "scan": "ref"}}
    turned, angle = specimen_orientation(entry, {"u": -now.u, "n": now.n})     # either scan direction
    assert 4.0 < angle < 5.0
    np.testing.assert_allclose(torch_angles(turned, now), torch_angles(q, ref), atol=1e-6)
    np.testing.assert_allclose(now.to_local(quat_matrix(turned)[:, 2]), ref.to_local(quat_matrix(q)[:, 2]), atol=1e-9)
    same, none = specimen_orientation({"quat": q}, {"u": now.u, "n": now.n})       # no seam frame: unchanged
    np.testing.assert_allclose(same, q) and none is None
    with pytest.raises(ValueError, match="re-teach"):
        big = SeamFrame.from_estimate([np.sin(0.5), -np.cos(0.5), 0.0], [0, 0, 1])
        specimen_orientation(entry, {"u": big.u, "n": big.n})


def write_3g_estimate(tmp_path):
    """The specimen stood up: seam World +Z (S below, welded S -> E uphill), plate normal +Y (toward the robot)."""
    out = tmp_path / "scan3g" / "hongik_estimate"
    (out / "kiro").mkdir(parents=True)
    (out / "estimate.json").write_text(json.dumps({"u": [0.0, 0.0, 1.0], "n_plate": [0.0, 1.0, -0.0002],
                                                   "bevel_sign_w": -1}))
    start, goal = np.array([0.0, -1.69, 0.904]), np.array([-0.003, -1.69, 1.104])
    for k, dn in DZ.items():
        aims = {"start": (start + [0, dn, 0]).tolist(), "goal": (goal + [0, dn, 0]).tolist()}
        pose = {f"current_{end}": {"position_m": dict(zip("xyz", map(float, tcp_from_aim(aims[end], TILTED, L)))),
                                   "orientation_xyzw": dict(zip("xyzw", map(float, TILTED)))} for end in aims}
        (out / "kiro" / f"pass_{k}.yaml").write_text(yaml.safe_dump({"pass": k, **pose}))
        (out / "kiro" / f"pass_{k}_info.yaml").write_text(yaml.safe_dump({"derived": {"role": "root" if k == 1 else "fill",
            "frames": {"tcp_to_aim_point_mm": L * 1e3, "aim_point_World_m": aims}}}))
    return tmp_path / "scan3g"


def test_selected_3g_targets_match_full_set_and_skip_unselected_bead_processing(teaching, monkeypatch):
    import construct_robot.application.kiro_estimate as ke
    scan = write_3g_estimate(teaching)
    fp.save_pass_orientation(fp.PASSES, Q13, (NAMES, [0.1] * 6), (0, -1.7, 0.9), "I",
                             weld_position="3G", seam_frame=fp.seam_frame_doc(scan))
    orientations = fp.load_pass_orientations(weld_position="3G")
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda *a, **kw: None)
    full = fp.four_pass_targets(scan, None, orientations, position="3G")
    for k in (1, 2, 3):
        single = fp.four_pass_targets(scan, None, {k: orientations[k]}, position="3G", passes=(k,))
        assert list(single) == [k]
        for end in ("start", "goal", "start_wait", "goal_wait", "weld_wait", "weld_finish"):
            for actual, expected in zip(single[k][end], full[k][end]):
                np.testing.assert_array_equal(actual, expected)
        assert single[k].get("target_review_required") == full[k].get("target_review_required")
    def unexpected(*a, **kw):
        raise AssertionError("P1 must not process fill/cap cloud")
    for name in ("estimate_points", "fill_aim_3g", "cap_aim_3g"):
        monkeypatch.setattr(ke, name, unexpected)
    fp.four_pass_targets(scan, None, {1: orientations[1]}, position="3G", passes=(1,))


def test_lazy_3g_generation_preserves_touch_correction_until_estimate_changes(teaching, monkeypatch):
    import construct_robot.application.kiro_estimate as ke
    scan = write_3g_estimate(teaching)
    fp.save_pass_orientation(fp.PASSES, Q13, (NAMES, [0.1] * 6), (0, -1.7, 0.9), "I",
                             weld_position="3G", seam_frame=fp.seam_frame_doc(scan))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan)
    monkeypatch.setattr(fp, "adopt_3g_weld_start_orientation", lambda scan: None)
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda *a, **kw: None)
    folder = fp.ensure_scan_pass_3g(scan, 2)
    assert sorted(p.name for p in folder.glob("pass_*.yaml")) == ["pass_2.yaml"]
    path = folder / "pass_2.yaml"
    doc = yaml.safe_load(path.read_text())
    assert doc["requires_ik"] is True
    doc["generated_from"]["touch_correction"] = {"test": "preserved"}
    path.write_text(yaml.safe_dump(doc))
    corrected = path.read_bytes()
    assert fp.ensure_scan_pass_3g(scan, 2) == folder
    assert path.read_bytes() == corrected
    fp.ensure_scan_pass_3g(scan, 1)
    assert path.read_bytes() == corrected
    # Re-estimating the same scan invalidates its old target, retaining a backup.
    est = scan / "hongik_estimate/estimate.json"
    est.write_text(est.read_text() + "\n")
    fp.ensure_scan_pass_3g(scan, 2)
    assert "touch_correction" not in yaml.safe_load(path.read_text())["generated_from"]
    assert next((folder / "generation_backup").glob("pass_2_*.yaml")).read_bytes() == corrected


def test_3g_teaching_carries_the_1g_torch_angles_and_lifts_the_waits_off_the_plate(teaching, monkeypatch):
    scan1, scan3 = write_four_pass_estimate(teaching), write_3g_estimate(teaching)
    seed = (NAMES, [0.1 * i for i in range(6)])
    frame1 = fp.seam_frame_doc(scan1)
    for passes, q in (((1, 3), Q13), ((2,), Q2), ((4,), Q4)):
        fp.save_pass_orientation(passes, q, seed, (0, -1.7, 0.6), "taught", seam_frame=frame1)
    orientations = fp.load_pass_orientations()
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan1 if name == frame1["scan"] else None)
    monkeypatch.setattr(fp, "check_estimate_length", lambda scan: None, raising=False)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: None)
    seed3 = (NAMES, [0.5] * 6)
    folder, targets = fp.write_four_pass_teaching(scan3, None, orientations, position="3G", ik_seed=seed3)
    assert folder.name == "scan_four_pass_scan3g_3G" and len(list(folder.glob("pass_*.yaml"))) == 4
    angles1 = fp.orientation_angles(scan1, orientations)
    angles3 = fp.orientation_angles(scan3, {k: {"quat": targets[k]["start"][1]} for k in fp.PASSES})
    for k in fp.PASSES:
        np.testing.assert_allclose(angles3[k], angles1[k], atol=1e-6)
        start = np.asarray(targets[k]["aim_start"])
        wait = aim_from_tcp(targets[k]["start_wait"][0], targets[k]["start"][1], sc.wire_tip_model(L))
        np.testing.assert_allclose(wait - start, [0, fp.WAIT_LIFT_M, 0], atol=2e-6)      # off the plate, not World Z
    doc = yaml.safe_load((folder / "pass_1.yaml").read_text())
    assert doc["poses"]["weld_start"]["joint_state"]["positions_rad"] == [0.5] * 6
    assert doc["generated_from"]["weld_position"] == "3G"
    with pytest.raises(ValueError, match="re-teach"):                    # the 1G path still refuses a 90 deg turn
        fp.four_pass_targets(scan3, None, orientations)


def test_a_downhill_3g_estimate_is_refused(teaching, monkeypatch):
    """2026-11-06: the 3G estimate ran E -> S (start at the top) and the passes welded downhill; 3G welds uphill."""
    scan3 = write_3g_estimate(teaching)
    for k in DZ:
        path = scan3 / "hongik_estimate" / "kiro" / f"pass_{k}_info.yaml"
        doc = yaml.safe_load(path.read_text())
        aims = doc["derived"]["frames"]["aim_point_World_m"]
        aims["start"], aims["goal"] = aims["goal"], aims["start"]
        path.write_text(yaml.safe_dump(doc))
        pose_path = scan3 / "hongik_estimate" / "kiro" / f"pass_{k}.yaml"
        pose = yaml.safe_load(pose_path.read_text())
        pose["current_start"], pose["current_goal"] = pose["current_goal"], pose["current_start"]
        pose_path.write_text(yaml.safe_dump(pose))
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    with pytest.raises(ValueError, match="downhill"):
        fp.four_pass_targets(scan3, None, {k: {"quat": TILTED} for k in fp.PASSES}, position="3G")


def test_the_3g_weld_direction_starts_at_the_lower_plate_end(tmp_path):
    from construct_robot.application.kiro_estimate import uphill_direction

    def scan(z0, z1):
        folder = tmp_path / f"s{z0}_{z1}"
        folder.mkdir()
        (folder / "scan.json").write_text(json.dumps({"scan_start_tcp": {"position_m": [0, -1.4, z0]},
                                                      "scan_end_tcp": {"position_m": [0, -1.4, z1]}}))
        return folder
    assert uphill_direction(scan(0.632, 0.987)) == "S->E"          # scanned upward: S is the lower end
    assert uphill_direction(scan(0.987, 0.632)) == "E->S"
    with pytest.raises(ValueError, match="not a vertical"):
        uphill_direction(scan(0.80, 0.81))


def test_a_3g_orientation_taught_at_the_standing_plate_is_used_as_taught(teaching, monkeypatch):
    """2026-11-07: the 1G orientation carried to 3G turned the wrist ~180 deg (j6 -4.7 rad); a 3G-taught orientation
    (own file) is used with its own roll, the 1G file stays for the passes not taught at 3G."""
    scan1, scan3 = write_four_pass_estimate(teaching), write_3g_estimate(teaching)
    seed = (NAMES, [0.1 * i for i in range(6)])
    fp.save_pass_orientation((1, 2, 3, 4), Q13, seed, (0, -1.7, 0.6), "1G", seam_frame=fp.seam_frame_doc(scan1))
    q3 = np.array([0.046389991986145664, 0.7634324813876935, -0.5618482521268634, -0.31519098430593434])
    path = fp.save_pass_orientation((1, 3), q3, seed, (0, -1.65, 0.88), "I/J", seam_frame=fp.seam_frame_doc(scan3),
                                    weld_position="3G")
    assert path.name == "pass_orientations_3g.yaml"
    orientations = fp.load_pass_orientations(weld_position="3G")
    assert [orientations[k]["weld_position"] for k in fp.PASSES] == ["3G", "1G", "3G", "1G"]
    assert set(fp.load_pass_orientations()) == set(fp.PASSES) and fp.load_pass_orientations()[1]["weld_position"] == "1G"
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: {scan1.name: scan1, scan3.name: scan3}.get(name))
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: None)
    targets = fp.four_pass_targets(scan3, None, orientations, position="3G")
    for k in (1, 3):
        q = np.asarray(targets[k]["start"][1])
        assert abs(float(q @ q3)) == pytest.approx(1.0, abs=1e-9)          # same specimen: exactly as taught
    np.testing.assert_allclose(fp.orientation_angles(scan3, {2: {"quat": targets[2]["start"][1]}})[2],
                               fp.orientation_angles(scan1, {2: orientations[2]})[2], atol=1e-6)


def test_a_standing_plate_keeps_the_estimate_normal_sign():
    from construct_robot.core.scan_reference import SeamFrame
    for nz in (0.0007, -0.0007):
        frame = SeamFrame.from_estimate([0.0, 0.0, 1.0], [-0.0126, 0.9999, nz])
        assert frame.n[1] > 0.99                     # toward the robot either way (was flipped for nz < 0)
    assert SeamFrame.from_estimate([0, -1.0, 0], [0, 0, -1.0]).n[2] == 1.0     # a lying plate: up


def test_a_1g_specimen_turned_over_keeps_the_torch_toward_the_bevel(teaching, monkeypatch):
    """Operator 2026-11-06: the specimen turned over - bevel and 90 deg face swap sides; the work angle must
    still lean the torch toward the bevel (a plain rotation would lean it toward the face)."""
    scan1 = write_four_pass_estimate(teaching)
    seed = (NAMES, [0.1 * i for i in range(6)])
    frame1 = fp.seam_frame_doc(scan1)
    for passes, q in (((1, 3), Q13), ((2,), Q2), ((4,), Q4)):
        fp.save_pass_orientation(passes, q, seed, (0, -1.7, 0.6), "taught", seam_frame=frame1)
    orientations = fp.load_pass_orientations()
    flipped = teaching / "flipped"
    import shutil
    shutil.copytree(scan1, flipped)
    est = json.loads((flipped / "hongik_estimate" / "estimate.json").read_text())
    (flipped / "hongik_estimate" / "estimate.json").write_text(json.dumps(dict(est, bevel_sign_w=1)))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan1 if name == frame1["scan"] else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: None)
    targets = fp.four_pass_targets(flipped, None, orientations)
    angles1 = fp.orientation_angles(scan1, orientations)
    angles2 = fp.orientation_angles(flipped, {k: {"quat": targets[k]["start"][1]} for k in fp.PASSES})
    for k in fp.PASSES:
        np.testing.assert_allclose(angles2[k], angles1[k], atol=1e-6)
    same = fp.four_pass_targets(scan1, None, orientations)                 # not turned over: unchanged rule
    np.testing.assert_allclose(same[2]["start"][1], orientations[2]["quat"], atol=1e-9)


def test_matrix_quat_is_exact_near_half_turns():
    from construct_robot.core.scan_reference import matrix_quat, quat_matrix
    rng = np.random.default_rng(3)
    mats = [np.diag([-1.0, 1.0, -1.0]) @ np.eye(3), np.diag([-1.0, -1.0, 1.0])]
    c, s = np.cos(np.radians(15)), np.sin(np.radians(15))
    mats.append(np.array([[-1.0, 0, 0], [0, c, s], [0, s, -c]]))           # det +1, trace -1
    for _ in range(50):
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        mats.append(quat_matrix(q))
    for M in mats:
        np.testing.assert_allclose(quat_matrix(matrix_quat(M)), M, atol=1e-12)


def test_3g_root_centre_probe_moves_across_the_world_y_search(teaching):
    """Operator 2026-11-08: the 3G start touch searches World -Y (1G: -Z); the root pass's sideways move to the groove
    centre has no part along that axis (seek_start_touch refuses one), also on a specimen turned 10 deg."""
    import construct_robot.application.kiro_estimate as ke
    scan3 = write_3g_estimate(teaching)
    path = scan3 / "hongik_estimate" / "estimate.json"
    yaw = np.radians(10.0)
    est = dict(json.loads(path.read_text()), estimator="kiro", n_plate=[np.sin(yaw), np.cos(yaw), 0.0],
               weld_direction="S->E", groove={"root_gap_mm": 5.0},
               ends={"S": {"point_m": [0.0, -1.69, 0.904]}, "E": {"point_m": [-0.003, -1.69, 1.104]}})
    path.write_text(json.dumps(est))
    offset = np.asarray(ke.groove_centre_probe_offset(scan3, 1, up=(0.0, 1.0, 0.0)))
    assert abs(offset[1]) < 1e-12 and np.linalg.norm(offset) > 1e-3
    assert abs(ke.groove_centre_probe_offset(scan3, 1)[2]) < 1e-12        # 1G: horizontal, as before


def test_1g_and_3g_four_pass_results_are_kept_apart(teaching):
    """Operator 2026-11-08: 3G results go to weld_feedback/3g; the latest of each position is its own (an older 3G
    folder left in weld_feedback itself counts as 3G by its pass files), and a Welding tab loads only its own."""
    from types import SimpleNamespace
    from construct_robot.application.multipass_controller import MultipassController
    root = teaching / "weld_feedback"

    def made(folder, position):
        folder.mkdir(parents=True)
        (folder / "pass_1.yaml").write_text(yaml.safe_dump({"generated_from": {"weld_position": position}}))
        return folder
    one = made(root / "scan_four_pass_a", "1G")
    legacy3 = made(root / "scan_four_pass_b_3G", "3G")
    assert fp.latest_four_pass_dir("1G") == one and fp.latest_four_pass_dir("3G") == legacy3
    assert fp.four_pass_dir("x", "3G") == root / "3g" / "scan_four_pass_x_3G"
    new3 = made(fp.four_pass_dir("c", "3G"), "3G")
    import os
    os.utime(new3 / "pass_1.yaml", (2e9, 2e9))
    assert fp.latest_four_pass_dir("3G") == new3 and fp.latest_four_pass_dir("1G") == one
    errors = []
    host = SimpleNamespace(welding_position="1G", four_pass_folder=SimpleNamespace(get=lambda: str(new3)),
                           error=errors.append)
    host.four_pass_references, host.four_pass_loaded_folder = {}, None
    assert MultipassController.load_references(SimpleNamespace(host=host)) is False
    assert "3G four-pass result" in errors[0] and "Welding · 1G loads only 1G" in errors[0]


def test_latest_pass_lookup_stops_at_newest_match_and_observes_rewrites(teaching, monkeypatch):
    import os
    from unittest.mock import Mock

    root = teaching / "weld_feedback"
    folders = []
    for name, position, stamp in (("old", "3G", 100), ("new", "3G", 200),
                                  ("other", "1G", 300)):
        folder = root / f"scan_four_pass_{name}"
        folder.mkdir(parents=True)
        path = folder / "pass_1.yaml"
        path.write_text(yaml.safe_dump({"generated_from": {"weld_position": position}}))
        os.utime(path, (stamp, stamp))
        folders.append(folder)
    read_position = Mock(wraps=fp.four_pass_position)
    monkeypatch.setattr(fp, "four_pass_position", read_position)
    assert fp.latest_four_pass_dir("3G") == folders[1]
    assert [call.args[0] for call in read_position.call_args_list] == [folders[2], folders[1]]
    # Rewriting an older pass must win even though its folder timestamp is unchanged.
    os.utime(folders[0] / "pass_1.yaml", (400, 400))
    read_position.reset_mock()
    assert fp.latest_four_pass_dir("3G") == folders[0]
    read_position.assert_called_once_with(folders[0])
    (folders[0] / "pass_1.yaml").unlink()
    assert fp.latest_four_pass_dir("3G") == folders[1]


def test_3g_passes_take_the_torch_posture_taught_at_welding_3g_i(teaching, monkeypatch):
    """Operator 2026-11-08: the 3G torch posture is the I (weld_start) teaching; the estimate stores it for P1-P4 on the
    scanned seam and the passes use it exactly (same specimen)."""
    scan3 = write_3g_estimate(teaching)
    q = np.array([-0.2638, -0.585, 0.7662, 0.0339])
    q /= np.linalg.norm(q)
    i_file = teaching / "weld_start.yaml"
    i_file.write_text(yaml.safe_dump({"joint_state": {"names": list(NAMES), "positions_rad": [0.3] * 6},
                                      "capture_provenance": {"capture_source": "measured_joint_fk"},
                                      "tcp_pose_world": {"position_m": {"x": 0.001, "y": -1.787, "z": 0.868},
                                                         "orientation_xyzw": dict(zip("xyzw", map(float, q)))}}))
    assert fp.adopt_3g_weld_start_orientation(scan3, i_file).startswith("Welding 3G I (weld_start)")
    orientations = fp.load_pass_orientations(weld_position="3G")
    assert all(orientations[k]["weld_position"] == "3G" for k in fp.PASSES)
    assert list(orientations[1]["joints"][1]) == [0.3] * 6
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan3 if name == scan3.name else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: None)
    targets = fp.four_pass_targets(scan3, None, orientations, position="3G")
    for k in fp.PASSES:
        assert abs(float(np.asarray(targets[k]["start"][1]) @ q)) == pytest.approx(1.0, abs=1e-9)
    assert fp.adopt_3g_weld_start_orientation(scan3, teaching / "missing.yaml") is None
    derived = yaml.safe_load(i_file.read_text())
    derived["capture_provenance"] = {"capture_source": "shifted_along_scanned_seam"}
    i_file.write_text(yaml.safe_dump(derived))
    assert fp.taught_3g_pose("weld_start", i_file) is None


def test_3g_root_pass_runs_on_the_groove_centre_line(teaching, monkeypatch):
    """Operator 2026-11-08: the 3G root (weaving) starts / ends on the groove centre (root corner + half the gap toward
    the 90 deg face), its waits over it; the fill passes keep the design layout."""
    scan3 = write_3g_estimate(teaching)
    q = np.array([-0.2647, -0.5847, 0.7662, 0.0334])
    q /= np.linalg.norm(q)
    fp.save_pass_orientation(fp.PASSES, q, (NAMES, [0.3] * 6), (0, -1.787, 0.868), "I", weld_position="3G",
                             seam_frame=fp.seam_frame_doc(scan3))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan3 if name == scan3.name else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    shift = np.array([-0.0025, 0.0, 0.0])
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: np.asarray(p, float) + shift
                        if from_bevel_corner_m == fp.ROOT_AIM_FROM_BEVEL_CORNER_3G_M else None)
    orientations = fp.load_pass_orientations(weld_position="3G")
    centred = fp.four_pass_targets(scan3, None, orientations, position="3G")
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: None)
    plain = fp.four_pass_targets(scan3, None, orientations, position="3G")
    for end in ("start", "goal"):
        np.testing.assert_allclose(np.subtract(centred[1][f"aim_{end}"], plain[1][f"aim_{end}"]), shift, atol=1e-12)
        np.testing.assert_allclose(np.subtract(centred[1][end][0], plain[1][end][0]), shift, atol=1e-12)
        np.testing.assert_allclose(np.subtract(centred[1][f"{end}_wait"][0], plain[1][f"{end}_wait"][0]), shift, atol=1e-12)
        np.testing.assert_allclose(centred[3][f"aim_{end}"], plain[3][f"aim_{end}"], atol=1e-12)


def test_3g_root_aim_rule_gap_centre_or_bevel_corner(teaching, monkeypatch, tmp_path):
    """Operator 2026-11-12: root_aim gap_centre (B) aims the root at the middle of the measured gap - only when the
    estimate's gap came from the specimen model; root_aim bevel_corner (A, also the default) keeps 2.25 mm."""
    scan3 = write_3g_estimate(teaching)
    q = np.array([-0.2647, -0.5847, 0.7662, 0.0334])
    q /= np.linalg.norm(q)
    fp.save_pass_orientation(fp.PASSES, q, (NAMES, [0.3] * 6), (0, -1.787, 0.868), "I", weld_position="3G",
                             seam_frame=fp.seam_frame_doc(scan3))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan3 if name == scan3.name else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    calls = []
    monkeypatch.setattr(ke, "to_groove_centre", lambda scan, p, bevel_bias_m=0.0, from_bevel_corner_m=None: (
        calls.append(from_bevel_corner_m), np.asarray(p, float))[1])
    adjustment = tmp_path / "adjustment.yaml"
    monkeypatch.setattr(fp, "adjustment_path", lambda position="3G": adjustment)
    orientations = fp.load_pass_orientations(weld_position="3G")
    estimate = scan3 / "hongik_estimate" / "estimate.json"

    def run(mode, method):
        adjustment.write_text("" if mode is None else f"root_aim: {mode}\n")
        doc = json.loads(estimate.read_text())
        doc["groove"] = {"method": method}
        estimate.write_text(json.dumps(doc))
        calls.clear()
        rows = fp.four_pass_targets(scan3, None, orientations, position="3G")
        return rows[1]["root_aim_3g"], calls[:2]
    assert run(None, "specimen model") == ("bevel_corner", [fp.ROOT_AIM_FROM_BEVEL_CORNER_3G_M] * 2)
    assert run("gap_centre", "specimen model") == ("gap_centre", [None, None])
    assert run("gap_centre", "specimen outline (bevel plate edge + plate ends; the opening is covered)")[0] == "gap_centre"
    assert run("gap_centre", "groove interior (the specimen model failed)") == (
        "bevel_corner", [fp.ROOT_AIM_FROM_BEVEL_CORNER_3G_M] * 2)
    # wall_nominal: half the nominal gap from the 90 deg face = (measured - nominal / 2) from the bevel root corner
    doc = json.loads(estimate.read_text())
    doc["specimen"] = {"root_gap_mm": 5.0}
    estimate.write_text(json.dumps(doc))
    adjustment.write_text("root_aim: wall_nominal\n")
    doc["groove"] = {"method": "specimen model", "root_gap_mm": 5.16}
    estimate.write_text(json.dumps(doc))
    calls.clear()
    rows = fp.four_pass_targets(scan3, None, orientations, position="3G")
    assert rows[1]["root_aim_3g"] == "wall_nominal"
    np.testing.assert_allclose(calls[:2], [0.00266, 0.00266], atol=1e-12)
    adjustment.write_text("root_aim: middle\n")
    with pytest.raises(ValueError):
        fp.root_aim_mode_3g()


def test_3g_target_adjustment_moves_every_pose_and_the_goal_side(teaching, monkeypatch):
    """Operator 2026-11-09: the real (bent, long) wire -> every TCP shifted; the goal end predicted 0.2 mm high."""
    scan3 = write_3g_estimate(teaching)
    q = np.array([-0.2647, -0.5847, 0.7662, 0.0334])
    q /= np.linalg.norm(q)
    fp.save_pass_orientation(fp.PASSES, q, (NAMES, [0.3] * 6), (0, -1.787, 0.868), "I", weld_position="3G",
                             seam_frame=fp.seam_frame_doc(scan3))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan3 if name == scan3.name else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    orientations = fp.load_pass_orientations(weld_position="3G")
    plain = fp.four_pass_targets(scan3, None, orientations, position="3G")
    fp.adjustment_path("3G").write_text("tcp_shift_world_mm: [1.18, 2.34, -3.78]\nstart_shift_world_mm: [0, 0, 0.5]\n"
                                        "goal_shift_world_mm: [0, 0, -0.2]\n")
    moved = fp.four_pass_targets(scan3, None, orientations, position="3G")
    tcp, start, goal = (np.array(v) * 1e-3 for v in ([1.18, 2.34, -3.78], [0, 0, 0.5], [0, 0, -0.2]))
    for k in fp.PASSES:
        # operator 2026-11-12 22:2x: the 3G cap places its own ends (kiro_estimate.cap_aim_3g) - no end shift
        cap = k in fp.CAP_PASSES_3G and "cap_aim_3g" in moved[k]
        s_end, g_end = (np.zeros(3), np.zeros(3)) if cap else (start, goal)
        for name in ("start", "start_wait", "weld_wait"):
            np.testing.assert_allclose(moved[k][name][0] - plain[k][name][0], tcp + s_end, atol=1e-12)
        for name in ("goal", "goal_wait", "weld_finish"):
            np.testing.assert_allclose(moved[k][name][0] - plain[k][name][0], tcp + g_end, atol=1e-12)
        np.testing.assert_allclose(np.subtract(moved[k]["aim_start"], plain[k]["aim_start"]), s_end, atol=1e-12)
        np.testing.assert_allclose(np.subtract(moved[k]["aim_goal"], plain[k]["aim_goal"]), g_end, atol=1e-12)
    assert fp.load_target_adjustment("1G") is None                       # 1G has none: unchanged
    # P2's operator placement correction translates both ends and all waits;
    # shared calibration, P1/P3/P4, orientations and working length stay intact.
    adj_path = fp.adjustment_path("3G")
    adj_path.write_text(adj_path.read_text() + "pass_translation_world_mm: {2: [0, 0, 7.9]}\n")
    translated = fp.four_pass_targets(scan3, None, orientations, position="3G")
    for k in fp.PASSES:
        for name in fp.START_SIDE_POSES + fp.GOAL_SIDE_POSES:
            np.testing.assert_allclose(translated[k][name][0] - moved[k][name][0],
                                       [0, 0, .0079] if k == 2 else [0, 0, 0], atol=1e-12)
            np.testing.assert_allclose(translated[k][name][1], moved[k][name][1])
    # the waits stand on the scanned plate normal: wait -> pass end parallel to the 90 deg face
    from construct_robot.application.scan_correction import load_estimate_detail
    normal = np.asarray(load_estimate_detail(scan3)["plate_normal_world"], float)
    normal = np.asarray(normal) / np.linalg.norm(normal) * np.sign(normal[1])
    for k in fp.PASSES:
        for end, wait in (("start", "start_wait"), ("goal", "goal_wait")):
            d = moved[k][wait][0] - moved[k][end][0]
            if k not in fp.CENTRE_WAIT_PASSES:
                np.testing.assert_allclose(d, normal * fp.WAIT_LIFT_M, atol=1e-9)
    fp.adjustment_path("3G").write_text("tcp_shift_world_mm: [0, 7, 0]\n")
    with pytest.raises(ValueError, match="6 mm"):
        fp.four_pass_targets(scan3, None, orientations, position="3G")


def test_load_resyncs_a_3g_folder_to_the_edited_adjustment_file(tmp_path, monkeypatch):
    """Operator 2026-11-09: an edited four_pass_adjustment_3g.yaml shows on Load 4 references (the folder's pass files
    move by current - recorded), with a backup; 1G folders and an unchanged file are left alone."""
    adj = tmp_path / "four_pass_adjustment_3g.yaml"
    adj.write_text("tcp_shift_world_mm: [1.0, 2.0, -3.0]\nstart_shift_world_mm: [0, 0, 0.8]\n"
                   "goal_shift_world_mm: [0, 0, 1.0]\n")
    monkeypatch.setattr(fp, "adjustment_path", lambda position="3G": adj)
    folder = tmp_path / "scan_four_pass_x_3G"
    folder.mkdir()
    names = [n for ns in fp.FILE_POSES.values() for n in ns]
    pose = lambda: {"tcp_pose_world": {"position_m": {"x": 0.0, "y": -1.8, "z": 1.0},
                                       "orientation_xyzw": {"x": 0, "y": 0, "z": 0, "w": 1}}}
    for k in fp.PASSES:
        doc = {"pass": k, "poses": {n: pose() for n in names},
               "generated_from": {"weld_position": "3G",
                                  "target_adjustment": {"tcp_shift_world_m": [0.001, 0.002, -0.003],
                                                        "goal_shift_world_m": [0, 0, -0.0004]}}}
        (folder / f"pass_{k}.yaml").write_text(yaml.safe_dump(doc))
    lines = fp.sync_target_adjustment(folder, "3G", stamp="T")
    assert len(lines) == 4
    doc = yaml.safe_load((folder / "pass_2.yaml").read_text())
    z = {n: doc["poses"][n]["tcp_pose_world"]["position_m"]["z"] for n in names}
    for n in fp.FILE_POSES["start"]:
        assert z[n] == pytest.approx(1.0008)
    for n in fp.FILE_POSES["goal"]:
        assert z[n] == pytest.approx(1.0014)
    assert doc["poses"]["weld_start"]["tcp_pose_world"]["position_m"]["y"] == pytest.approx(-1.8)
    assert doc["generated_from"]["target_adjustment"]["goal_shift_world_m"] == pytest.approx([0, 0, 0.001])
    assert (folder / "adjustment_backup" / "pass_2_T.yaml").is_file()
    assert fp.sync_target_adjustment(folder, "3G") == []                    # already current: no change
    snapshots = {k: (folder / f"pass_{k}.yaml").read_bytes() for k in fp.PASSES}
    adj.write_text(adj.read_text() + "pass_translation_world_mm: {2: [0, 0, 7.9]}\n")
    assert len(fp.sync_target_adjustment(folder, "3G", stamp="P2")) == 1
    updated = yaml.safe_load((folder / "pass_2.yaml").read_text())
    for name in names:
        assert updated["poses"][name]["tcp_pose_world"]["position_m"]["z"] == pytest.approx(z[name] + .0079)
    for k in (1, 3, 4):
        assert (folder / f"pass_{k}.yaml").read_bytes() == snapshots[k]
    assert fp.sync_target_adjustment(folder, "3G") == []
    assert updated["requires_ik"] is True


@pytest.mark.parametrize("value", ["{5: [0, 0, 1]}", "{2: [0, 0, 10.01]}",
                                   "{2: [.nan, 0, 0]}", "{2: [0, 1]}", "[]"])
def test_invalid_pass_translation_rejected(tmp_path, value):
    path = tmp_path / "adjustment.yaml"
    path.write_text("pass_translation_world_mm: " + value)
    with pytest.raises(ValueError):
        fp.load_target_adjustment(path=path)


def test_3g_end_margin_follows_working_seam_for_all_passes_and_reloads_once(teaching, monkeypatch):
    """Generation and cached loading agree, including cap with its own end corrections.
    A later touch rotation must also rotate the margin, not pull the ends along World Z.
    """
    import construct_robot.application.kiro_estimate as ke
    scan = write_3g_estimate(teaching)
    fp.save_pass_orientation(fp.PASSES, Q13, (NAMES, [0.1] * 6), (0, -1.7, 0.9), "I",
                             weld_position="3G", seam_frame=fp.seam_frame_doc(scan))
    orientations = fp.load_pass_orientations(weld_position="3G")
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda *a, **kw: None)
    adj = fp.adjustment_path("3G")
    config = {"tcp_shift_world_mm": [1, 2, 3], "start_shift_world_mm": [0.2, 0.1, 0.9],
              "goal_shift_world_mm": [-0.2, -0.1, -1.1], "end_inset_mm": 0}
    adj.write_text(yaml.safe_dump(config))
    plain = fp.four_pass_targets(scan, None, orientations, position="3G")
    estimate_before = (scan / "hongik_estimate/estimate.json").read_bytes()
    config["end_inset_mm"] = 0.5
    adj.write_text(yaml.safe_dump(config))
    moved = fp.four_pass_targets(scan, None, orientations, position="3G")
    folder = teaching / "cached"
    folder.mkdir()
    for k in fp.PASSES:
        row = plain[k]
        direction = row["goal"][0] - row["start"][0]
        direction /= np.linalg.norm(direction)
        for end, names in (("start", fp.START_SIDE_POSES), ("goal", fp.GOAL_SIDE_POSES)):
            shift = (1 if end == "start" else -1) * 0.0005 * direction
            for name in names:
                np.testing.assert_allclose(moved[k][name][0] - row[name][0], shift, atol=1e-12)
                np.testing.assert_array_equal(moved[k][name][1], row[name][1])
            np.testing.assert_allclose(np.subtract(moved[k][f"aim_{end}"], row[f"aim_{end}"]), shift, atol=1e-12)
        doc = {"pass": k, "requires_ik": False, "weave_geometry": row["weave_geometry"],
               "generated_from": {"weld_position": "3G", "target_adjustment": row["target_adjustment"]}, "poses": {}}
        if "cap_aim_3g" in row:
            doc["generated_from"]["cap_aim_3g"] = row["cap_aim_3g"]
        for end, aliases in (("start", fp.START_SIDE_POSES), ("goal", fp.GOAL_SIDE_POSES)):
            for alias, name in zip(aliases, fp.FILE_POSES[end]):
                doc["poses"][name] = {"tcp_pose_world": fp._pose_doc(*row[alias])}
        (folder / f"pass_{k}.yaml").write_text(yaml.safe_dump(doc))
    assert len(fp.sync_target_adjustment(folder, "3G", stamp="margin")) == 4
    for k in fp.PASSES:
        doc = yaml.safe_load((folder / f"pass_{k}.yaml").read_text())
        assert doc["requires_ik"] is True
        for end, aliases in (("start", fp.START_SIDE_POSES), ("goal", fp.GOAL_SIDE_POSES)):
            for alias, name in zip(aliases, fp.FILE_POSES[end]):
                np.testing.assert_allclose([doc["poses"][name]["tcp_pose_world"]["position_m"][a] for a in "xyz"],
                                           moved[k][alias][0], atol=1e-12)
    assert fp.sync_target_adjustment(folder, "3G") == []
    assert (scan / "hongik_estimate/estimate.json").read_bytes() == estimate_before

    # Rotate the CURRENT corrected cache (as touch registration would), then change only the margin.
    rotation = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)
    path = folder / "pass_1.yaml"
    doc = yaml.safe_load(path.read_text())
    for value in doc["poses"].values():
        xyz = value["tcp_pose_world"]["position_m"]
        xyz.update(zip("xyz", map(float, rotation @ [xyz[a] for a in "xyz"])))
    doc["weave_geometry"]["normal_world"] = (rotation @ doc["weave_geometry"]["normal_world"]).tolist()
    path.write_text(yaml.safe_dump(doc))
    config["end_inset_mm"] = 0.8
    adj.write_text(yaml.safe_dump(config))
    fp.sync_target_adjustment(folder, "3G", stamp="rotated", passes=(1,))
    updated = yaml.safe_load(path.read_text())
    direction = rotation @ (plain[1]["goal"][0] - plain[1]["start"][0])
    direction /= np.linalg.norm(direction)
    for end, aliases in (("start", fp.START_SIDE_POSES), ("goal", fp.GOAL_SIDE_POSES)):
        for alias, name in zip(aliases, fp.FILE_POSES[end]):
            expected = rotation @ moved[1][alias][0] + (1 if end == "start" else -1) * 0.0003 * direction
            actual = updated["poses"][name]["tcp_pose_world"]["position_m"]
            np.testing.assert_allclose([actual[a] for a in "xyz"], expected, atol=1e-12)
    assert fp.sync_target_adjustment(folder, "3G", passes=(1,)) == []


@pytest.mark.parametrize("inset", [-0.1, 5.1, float("nan"), float("inf")])
def test_end_margin_rejects_invalid_settings(tmp_path, inset):
    path = tmp_path / "adjustment.yaml"
    path.write_text(yaml.safe_dump({"end_inset_mm": inset}))
    with pytest.raises(ValueError, match="end_inset_mm"):
        fp.load_target_adjustment(path=path)


def test_end_margin_cannot_reverse_short_or_degenerate_seams():
    for goal in ([0, 0, 0], [0, 0, 0.001], [float("nan"), 0, 0]):
        with pytest.raises(ValueError, match="working seam"):
            fp._end_inset_shifts([0, 0, 0], goal, 0.0005)



def test_3g_passes_take_their_own_pass_posture(teaching, monkeypatch, tmp_path):
    """Operator 2026-11-12 22:3x: each 3G pass welds in its own posture (P1 root, P2 fill, P3 cap): the pass target
    uses the newest posture's weld_start orientation and its TCP puts the wire tip on the same aim."""
    from construct_robot.application import pass_postures as pp
    scan3 = write_3g_estimate(teaching)
    q = np.array([-0.2647, -0.5847, 0.7662, 0.0334])
    q /= np.linalg.norm(q)
    fp.save_pass_orientation(fp.PASSES, q, (NAMES, [0.3] * 6), (0, -1.787, 0.868), "I", weld_position="3G",
                             seam_frame=fp.seam_frame_doc(scan3))
    monkeypatch.setattr(fp, "reference_scan_dir", lambda name: scan3 if name == scan3.name else None)
    import construct_robot.application.kiro_estimate as ke
    monkeypatch.setattr(ke, "check_estimate_length", lambda scan: None)
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda scan, k=1, up=None: None)
    orientations = fp.load_pass_orientations(weld_position="3G")
    plain = fp.four_pass_targets(scan3, None, orientations, position="3G")
    folder = tmp_path / "postures"
    monkeypatch.setattr(pp, "posture_directory", lambda position: folder)
    root = compose(quat_axis_angle((0, 0, 1), 3.0), q)
    for name, quat in (("root", root), ("fill", q), ("cap", q)):
        pp.record_posture_state("3G", name, "weld_start", "right_manipulator", NAMES, [0.3] * 6,
                                SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                                                orientation=SimpleNamespace(**dict(zip("xyzw", quat)))))
    moved = fp.four_pass_targets(scan3, None, orientations, position="3G")
    assert moved[1]["posture_3g"].startswith("root_") and moved[3]["posture_3g"].startswith("cap_")
    assert abs(float(np.asarray(moved[1]["start"][1]) @ np.asarray(root))) == pytest.approx(1.0, abs=1e-9)
    for k in (1, 2, 3):
        for end in ("start", "goal"):
            np.testing.assert_allclose(moved[k][f"aim_{end}"], plain[k][f"aim_{end}"], atol=1e-9)   # same wire tip
    assert "posture_3g" not in moved[4]                                       # no P4 posture: as before


def test_p2_reference_updates_aim_and_wait_height_without_affecting_other_passes(teaching, monkeypatch):
    import construct_robot.application.kiro_estimate as ke
    scan = write_3g_estimate(teaching)
    path = scan / 'hongik_estimate/estimate.json'
    est = json.loads(path.read_text())
    est.update(corner2={'S': [0,-1.69,.904], 'E': [0,-1.69,1.104]},
               groove={'root_gap_mm':5}, n_plate=[0,1,0])
    path.write_text(json.dumps(est))
    monkeypatch.setattr(ke, 'groove_centre_probe_offset', lambda *a,**kw: None)
    monkeypatch.setattr(ke, 'to_groove_centre', lambda *a,**kw: None)
    monkeypatch.setattr(ke, 'fill_aim_3g', lambda scan,end,aim,pts: (aim,{'method':'bevel_bead_toe'}))
    q=np.array([-.2647,-.5847,.7662,.0334]);q/=np.linalg.norm(q)
    fp.save_pass_orientation(fp.PASSES,q,(NAMES,[.3]*6),(0,-1.787,.868),'I',weld_position='3G',
                             seam_frame=fp.seam_frame_doc(scan))
    monkeypatch.setattr(fp,'reference_scan_dir',lambda name:scan)
    orientations=fp.load_pass_orientations(weld_position='3G')
    raw=fp.four_pass_targets(scan,None,orientations,position='3G')
    ref={'file':'reference.yaml','id':'IJ','reference_scan':str(scan),'baseline_method':'bevel_bead_toe',
         'residual_inward_bevel_normal_mm':{'start':[1,2,-3],'goal':[.5,1,-4]}}
    monkeypatch.setattr(fp,'load_fill_reference',lambda:ref)
    corrected=fp.four_pass_targets(scan,None,orientations,position='3G')
    for k in (1,3,4):
        for name in fp.START_SIDE_POSES+fp.GOAL_SIDE_POSES:
            np.testing.assert_array_equal(corrected[k][name][0],raw[k][name][0])
    for end,names,delta in [('start',fp.START_SIDE_POSES,[-.002,-.003,.001]),
                           ('goal',fp.GOAL_SIDE_POSES,[-.001,-.004,-.0005])]:
        for name in names:
            np.testing.assert_allclose(corrected[2][name][0]-raw[2][name][0],delta,atol=1e-12)
        np.testing.assert_allclose(np.array(corrected[2]['aim_'+end])-raw[2]['aim_'+end],delta,atol=1e-12)
        np.testing.assert_array_equal(corrected[2][end][1],raw[2][end][1])
        assert 'taught_reference' in corrected[2]['fill_aim_3g'][end]


def test_lazy_1g_pass_keeps_corrections_and_never_adopts_3g_posture(teaching, monkeypatch):
    import construct_robot.application.kiro_estimate as ke
    from unittest.mock import Mock
    scan = write_four_pass_estimate(teaching)
    fp.save_pass_orientation(fp.PASSES, Q13, (NAMES, [.1]*6), (0, 0, .6), '1G taught', weld_position='1G')
    monkeypatch.setattr(fp, 'reference_scan_dir', lambda name: scan)
    monkeypatch.setattr(ke, 'check_estimate_length', lambda scan: None)
    monkeypatch.setattr(ke, 'groove_centre_probe_offset', lambda *a, **kw: None)
    adopt = Mock(side_effect=AssertionError('must not touch 3G posture'))
    monkeypatch.setattr(fp, 'adopt_3g_weld_start_orientation', adopt)
    folder = fp.ensure_scan_pass(scan, 4, '1G')
    assert folder == fp.four_pass_dir(scan, '1G')
    path = folder/'pass_4.yaml'
    doc = yaml.safe_load(path.read_text())
    assert doc['generated_from']['weld_position'] == '1G'
    doc['generated_from']['touch_correction'] = {'test': 'retain'}
    path.write_text(yaml.safe_dump(doc))
    before = path.read_bytes()
    assert fp.ensure_scan_pass(scan, 4, '1G') == folder
    assert path.read_bytes() == before
    adopt.assert_not_called()


def test_surface_band_estimate_cannot_generate_root_or_fill(teaching):
    scan = write_four_pass_estimate(teaching)
    path = scan / 'hongik_estimate/estimate.json'
    est = json.loads(path.read_text())
    est['groove'] = {'allowed_passes': [3]}
    path.write_text(json.dumps(est))
    teach_all()
    orientations = fp.load_pass_orientations()
    for k in (1, 2, 4):
        with pytest.raises(ValueError, match='P3 cap only'):
            fp.four_pass_targets(scan, None, orientations, passes=(k,))
    assert set(fp.four_pass_targets(scan, None, orientations, passes=(3,))) == {3}


def test_plate_1g_p2_uses_the_groove_layout_and_separate_taught_angles(teaching, monkeypatch):
    from construct_robot.application import kiro_estimate as ke

    scan = write_four_pass_estimate(teaching)
    monkeypatch.setattr(sc, "load_design_layout", lambda: {2: [0., .005, .005]})
    postures = {2: {"states": {
        name: {"orientation_xyzw": quat, "names": NAMES, "positions": [0.] * 6,
               "position_m": [0.8, -1.1, 0.3]}
        for name, quat in (("weld_start", Q13), ("weld_end", Q2))
    }}}
    offsets = {"start": [0., .002, .003], "goal": [0., .003, .004]}
    monkeypatch.setattr(ke, "adjust_plate_aim_to_bead", lambda _, end, aim, points, cap: (
        aim + [0., 0., .0005], {"method": "bead_height_trim", "normal_shift_mm": .5},
    ))
    targets = fp.four_pass_targets(scan, None, teach_all(), passes=(2,), plate_postures=postures,
                                   plate_after_pass=1, plate_offsets=offsets)
    frame = sc.load_estimate_detail(scan)["frame"]
    for end, quat in (("start", Q13), ("goal", Q2)):
        tcp, actual_quat = targets[2][end]
        np.testing.assert_allclose(actual_quat, quat)
        expected = AIM[end] + [.005, 0., .0055] + frame.to_world(offsets[end])
        np.testing.assert_allclose(aim_from_tcp(tcp, quat, L), expected, atol=1e-10)
        assert targets[2]["rescan_bead_adjustment"][end]["normal_shift_mm"] == .5


def test_plate_1g_cap_trims_the_geometric_aim_without_a_defect_search(teaching, monkeypatch):
    from construct_robot.application import kiro_estimate as ke

    scan = write_four_pass_estimate(teaching)
    path = scan / "hongik_estimate/estimate.json"
    est = json.loads(path.read_text())
    est["groove"] = {"allowed_passes": [4]}
    path.write_text(json.dumps(est))
    teach_all()
    orientations = fp.load_pass_orientations()
    postures = {4: {"states": {"weld_start": {
        "orientation_xyzw": DOWN, "names": NAMES, "positions": [0.] * 6,
    }}}}
    nominal = {end: AIM[end] + [.002, 0., .011] for end in AIM}
    monkeypatch.setattr(ke, "estimate_points", lambda _: np.empty((0, 3)))
    def cap_aim(_, end, aim, points):
        assert not len(points)
        return nominal[end], {"alignment_source": "measured_bead_edges"}

    def trim(_, end, aim, points, cap):
        assert cap
        np.testing.assert_allclose(aim, nominal[end])
        return aim + [0., 0., -.0002], {"normal_shift_mm": -.2}

    monkeypatch.setattr(ke, "cap_aim_3g", cap_aim)
    monkeypatch.setattr(ke, "adjust_plate_aim_to_bead", trim)
    goals = fp.four_pass_targets(scan, None, orientations, passes=(4,), plate_postures=postures, plate_after_pass=3)
    for end in AIM:
        np.testing.assert_allclose(goals[4][f"aim_{end}"], nominal[end] + [0., 0., -.0002])
        assert goals[4]["cap_aim_1g"][end]["alignment_source"] == "measured_bead_edges"


def test_pre_weld_plate_3g_exports_three_passes_with_independent_touch_offsets(teaching, monkeypatch):
    from construct_robot.application import kiro_estimate as ke

    scan = write_3g_estimate(teaching)
    estimate_path = scan / "hongik_estimate/estimate.json"
    est = json.loads(estimate_path.read_text())
    est.update(estimator="kiro", weld_direction="S->E",
               ends={k: {"point_m": p} for k, p in (("S", [0., -1.69, .904]), ("E", [-.003, -1.69, 1.104]))},
               corner2={"S": [0., -1.69, .904], "E": [-.003, -1.69, 1.104]},
               groove={"root_gap_mm": 5., "depth_mm": 10., "bevel_deg_from_vertical": 30.})
    estimate_path.write_text(json.dumps(est))
    monkeypatch.setattr(ke, "groove_centre_probe_offset", lambda *args, **kwargs: None)
    monkeypatch.setattr(ke, "estimate_points", lambda *_: pytest.fail("pre-weld fill/cap must not use bead point scoring"))
    orientations = {k: {"source": "plate", "captured_for": [k], "weld_position": "3G",
                         "joints": (NAMES, [0.0] * 6)} for k in (1, 2, 3)}
    postures = {k: {"source": "saved posture", "states": {
        "weld_start": {"orientation_xyzw": Q13, "names": NAMES, "positions": [0.1] * 6},
        "weld_end": {"orientation_xyzw": Q2, "names": NAMES, "positions": [0.2] * 6},
    }} for k in (1, 2, 3)}
    plain = fp.four_pass_targets(scan, None, orientations, position="3G", passes=(1, 2, 3), plate_postures=postures)
    legacy = {"file": "old_3g.yaml", "note": "", "end_inset_m": 0.,
              "tcp_shift_world_m": np.array([.001, .004, -.002]),
              "start_shift_world_m": np.array([.001, .002, .003]), "goal_shift_world_m": np.zeros(3),
              "pass_translation_world_m": {2: np.array([0., 0., .0079])}}
    monkeypatch.setattr(fp, "load_target_adjustment", lambda _: legacy)
    offsets = {"start": [.003, .002, .001], "goal": [.001, -.004, .002]}
    folder, targets = fp.write_four_pass_teaching(
        scan, None, orientations, position="3G", passes=(1, 2, 3), out_dir=teaching / "plate",
        archive=False, plate_offsets=offsets, plate_postures=postures,
    )
    frame = sc.load_estimate_detail(scan)["frame"]
    for k, targets_k in targets.items():
        for end, side_pose in (("start", "weld_wait"), ("goal", "weld_finish")):
            delta = frame.to_world(offsets[end])
            np.testing.assert_allclose(targets_k[end][0] - plain[k][end][0], delta, atol=1e-10)
            np.testing.assert_allclose(targets_k[side_pose][0] - plain[k][side_pose][0], delta, atol=1e-10)
            if k == 1:
                seam_end = np.asarray(est["ends"]["S"]["point_m"])
                for name in (f"{end}_wait", side_pose):
                    tip = aim_from_tcp(*targets_k[name], L)
                    assert (tip - seam_end - delta) @ frame.w == pytest.approx(.0025)
        doc = yaml.safe_load((folder / f"pass_{k}.yaml").read_text())
        assert doc["generated_from"]["plate_touch_offsets_seam_m"] == offsets
        assert "target_adjustment" not in doc["generated_from"]
        assert doc["poses"]["weld_end"]["joint_state"]["positions_rad"] == [0.2] * 6
        assert "target_review_required" not in doc
        assert doc["poses"]["weld_end"]["capture_provenance"]["plate_after_pass"] == 0
    assert not (sc.history_dir(scan) / "four_pass_3G").exists()

    monkeypatch.setattr(ke, "estimate_points", lambda *_: np.zeros((1, 3)))
    monkeypatch.setattr(ke, "fill_aim_3g", lambda *args: pytest.fail("flat plate must use the nominal fill layout"))
    measured = fp.four_pass_targets(scan, None, orientations, position="3G", passes=(2, 3),
                                    plate_postures=postures, plate_after_pass=1)
    for end in AIM:
        assert measured[2]["rescan_bead_adjustment"][end]["method"] == "nominal"
        np.testing.assert_allclose(measured[2][end][0], plain[2][end][0], atol=1e-10)
    assert "target_review_required" not in measured[2]
    assert "rescan_bead_adjustment" not in measured[3]

    cap_reference = {"file": "cap_geometry.yaml", "id": "taught", "reference_scan": "old",
                     "ends": {end: {"inset_mm": 4., "opening_fraction": .5, "above_top_mm": 1.} for end in AIM}}
    monkeypatch.setattr(fp, "load_cap_reference", lambda: cap_reference)
    cap_args = dict(position="3G", passes=(3,), plate_postures=postures, plate_after_pass=2, plate_offsets=offsets)
    cap = fp.four_pass_targets(scan, None, orientations, **cap_args)[3]
    cap_reference["origin_offset_travel_bevel_normal_mm"] = [2., -3., 4.]
    corrected_cap = fp.four_pass_targets(scan, None, orientations, **cap_args)[3]
    for end in AIM:
        assert corrected_cap["cap_aim_3g"][end]["method"] == "cap_taught_rule"
        np.testing.assert_allclose(corrected_cap[f"aim_{end}"], cap[f"aim_{end}"], atol=1e-10)

    # Loading all references in Welding must also leave a flat-plate file unmodified.
    saved = folder / "pass_2.yaml"
    doc = yaml.safe_load(saved.read_text())
    doc["generated_from"]["target_adjustment"] = {"tcp_shift_world_m": [.002, .003, .004]}
    saved.write_text(yaml.safe_dump(doc))
    previous = saved.read_bytes()
    assert fp.sync_target_adjustment(folder, "3G") == []
    assert saved.read_bytes() == previous
