from concurrent.futures import Future
from copy import deepcopy
from time import monotonic
from types import SimpleNamespace
import threading
from unittest.mock import Mock
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from construct_robot.application import hbeam_sequence
from construct_robot.application import hongik_hbeam_development as dev
from construct_robot.application import hongik_hbeam_program as program
from construct_robot.application.hbeam_scan_fixture import DESIGN_ID, POCKET_ID
from construct_robot.application.hbeam_pass_arrival import NODES, WAIT_NODES, tcp
from construct_robot.application.hbeam_sensing import HBeamFiles, read_report, write_report
from construct_robot.application.hongik_hbeam_runtime import HongikHBeamRuntime
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.core.scan_reference import matrix_quat


def test_imported_passes_keep_production_order_and_traverse():
    setup = program.load_program()
    assert setup["stages"] == [[row.kind, row.position, row.k] for row in hbeam_sequence.STAGES]
    counts = {("1G", "1"): 13, ("1G", "2"): 13, ("3G", "1"): 12, ("3G", "2"): 13}
    for (position, number), count in counts.items():
        record = setup["positions"][position]["passes"][number]
        rows = program.build_pass(position, record, record["states"], resolve_ik=True)
        assert len(rows) == count
        assert rows[0]["weld_scenario_stage"] == "weld_wait"
        assert rows[0]["keep_moveit_collision_checking"]
        traverse = next(row for row in rows if row.get("start_touch_probe"))
        assert traverse["weld_scenario_stage"] == "start_contact"
        retreats = [row for row in rows if row.get("resolve_target_tcp_ik")]
        assert {row["pose_name"] for row in retreats} <= {"weld_start_wait", "weld_goal_wait"}


def test_apply_snapshot_reuses_archived_3g_p1_with_its_original_fit(tmp_path, monkeypatch):
    files = HBeamFiles(tmp_path, "web")
    files.work.mkdir()
    reference, capture, posture = (files.work / f"{name}.json" for name in ("reference", "capture", "posture"))
    for path in (reference, capture, posture):
        write_report(path, {})
    write_report(dev.scans.reference_path(files), {})
    root = source_record(posture)
    wire = np.array([0., 0., .02])
    fit_path = files.work / "root_touch_p1.json"
    fit = dict(reference=source_record(reference), posture=root, root_posture=root, wire_tcp_m=wire.tolist(),
               ends={"start": {}, "goal": {}}, fit={"base_from_scan": []})
    write_report(fit_path, fit)
    target_path = files.work / "development_p1.json"
    target = dict(joint="web", pass_index=1, posture=root, wire_tcp_m=wire.tolist(),
                  capture=source_record(capture), reference=source_record(dev.scans.reference_path(files)),
                  fit=source_record(fit_path), sources=[source_record(capture)])
    write_report(target_path, target)
    write_report(dev.scans.target_path(files, 1), source_record(target_path))
    setup = {"positions": {"3G": {"passes": {"1": {"source": root}}}}}
    monkeypatch.setattr(dev.scans, "reference_result", lambda _: reference)
    monkeypatch.setattr(dev.scans, "_scan", lambda *_: SimpleNamespace(request={"stage": "pre_weld"}))

    assert dev._apply_corrected_root(files, setup, wire) == (target_path, target)
    write_report(fit_path, dict(fit, wire_tcp_m=[0., 0., .018]))
    with pytest.raises(ValueError, match="기록이 변경되었습니다"):
        dev._apply_corrected_root(files, setup, wire)


def test_scan_design_checks_physical_geometry_when_magnet_pocket_is_rebuilt(tmp_path):
    robot = ET.fromstring("<robot name='test'/>")

    def capture(name, pocket, physical=1.0):
        model = tmp_path / f"{name}_design.json"
        write_report(model, dict(id=DESIGN_ID, pieces=[dict(id="plate", vertices_m=[[0., 0., physical]]),
                                                      dict(id=POCKET_ID, vertices_m=[[0., pocket, 0.]])]))
        spec = tmp_path / f"{name}_joint.json"
        write_report(spec, dict(scene=dict(model=source_record(model)), groove=dict(thickness_mm=8), length_mm=290))
        request = dict(joint_spec=source_record(spec), base_frame="base", tcp_frame="tcp", tcp_from_wire_mm=[])
        return SimpleNamespace(request=request, signature=dev.scans._request_signature(request, robot))

    reference = capture("reference", .01)
    current = capture("current", .02)
    assert reference.signature["model"] != current.signature["model"]
    dev._check_scan_setup(reference, current.request, current.signature)
    with pytest.raises(ValueError, match="센서 장착"):
        dev._check_scan_setup(reference, current.request, dict(current.signature, mount="changed sensor mount"))
    changed = capture("replaced", .02, physical=1.001)
    with pytest.raises(ValueError, match="시험체 설계"):
        dev._check_scan_setup(reference, changed.request, changed.signature)


def test_pose_comparison_uses_loaded_goals_and_omits_unavailable_correction():
    from builtin_interfaces.msg import Time
    from visualization_msgs.msg import Marker
    from construct_robot.nodes.hbeam_scan_result_viz import development_comparison_markers

    setup = program.load_program()
    wire = np.asarray(setup["wire_tcp_m"])
    first, second = (setup["positions"]["3G"]["passes"][str(number)]["states"] for number in (1, 2))
    target = deepcopy(first)
    target[NODES["start"]]["position_m"][0] += .004
    markers = development_comparison_markers(
        [("3G", 1, first, target, "new-capture"), ("3G", 2, second, None, None)], {}, wire, Time()).markers
    assert markers[0].action == Marker.DELETEALL
    assert not any(marker.ns == "3G Corrected P2" for marker in markers)
    line = next(marker for marker in markers if marker.ns == "3G Corrected P1" and marker.type == Marker.LINE_STRIP)
    start = tcp(target[NODES["start"]]) @ np.r_[wire, 1.]
    assert [line.points[0].x, line.points[0].y, line.points[0].z] == pytest.approx(start[:3])
    assert any(marker.text == "3G P1  new-capture" for marker in markers)


@pytest.mark.parametrize(("joint", "shared"), (("web", True), ("web", False), ("top_flange", True)))
def test_cap_uses_the_matching_calibration_and_keeps_taught_waits(tmp_path, monkeypatch, joint, shared):
    # these synthetic scans have no raw laser legs: the corner-touch fit alone (the raw registration has its own tests)
    monkeypatch.setattr(dev, "scan_registration", lambda _files, _scan, fit: dev.scans._matrix(fit["base_from_scan"]))
    setup = program.load_program()
    files = HBeamFiles(tmp_path, joint)
    top_flange = joint == "top_flange"
    wire = np.asarray(setup["wire_tcp_m"])
    root, cap = (dev._config(files, setup, number) for number in (1, 2))
    if not shared:
        angle = np.deg2rad(2.)
        c, s = np.cos(angle), np.sin(angle)
        tilt = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        start = cap["states"]["weld_start"]
        start["orientation_xyzw"] = matrix_quat(tilt @ tcp(start)[:3, :3]).tolist()
    if not top_flange:
        assert dev.calibration_pass(files, setup, 2, wire) == (1 if shared else 2)
    cases = {}
    files.work.mkdir()
    dev.scans.reference_path(files).write_text("{}")
    (files.work / "spec.json").write_text(
        '{"rough":{"sigma_along_m":0.003,"sigma_across_m":0.003,"sigma_normal_m":0.003,"tilt_sigma_rad":0.02}}')
    robot = "<robot name='test'><link name='World'/></robot>"
    view = ("w2neg", -1)
    rig = dict(base="World")
    origin = np.array([.115, -2.00, 1.065] if top_flange else [0., -1.385, 0.])
    along, across = np.eye(3)[:2]
    if top_flange:
        along, across = across, -along
    up = np.array([0., 0., 1.])
    length = .2 if top_flange else .290

    def scan(name, shift):
        run = files.work / "runs" / name
        (run / "robot").mkdir(parents=True)
        (run / "ends").mkdir()
        (run / "robot/robot_description.urdf").write_text(robot)
        wire_tf = np.eye(4)
        wire_tf[2, 3] = 18.
        request = dict(stage="pre_weld", captures=[name], base_frame="World", tcp_frame="tcp",
                       tcp_from_wire_mm=wire_tf.tolist(), joint_spec=source_record(files.work / "spec.json"))
        write_report(run / "ends/request.json", request)
        result = run / "LAB_HBEAM_RESULT.json"
        write_report(result, dict(joint=joint, run_dir=str(run), capture=dict(status="OK")))
        basis = np.eye(4)
        basis[:3, 3] = shift
        start = origin + shift
        end = start + length * along
        measured = dict(ends={"S": {"point_m": start.tolist()}, "E": {"point_m": end.tolist()}},
                        sections=[{dev.DATUM_FIELDS[joint][0]: point.tolist()} for point in (start, end)],
                        centerline={"n": up.tolist()}, section_planes={
                            "top": {"N": up.tolist(), "c": float(start @ up + .010)},
                            "floor": {"N": up.tolist(), "c": float(start @ up)},
                            "square": {"N": across.tolist(), "c": float(start @ across - .003)},
                            "bevel": {"N": (-across).tolist(), "c": float(-start @ across - .003)}})
        cases[result] = SimpleNamespace(path=result, request=request, signature=rig, world_from_base=np.eye(4),
                                        basis=basis, estimate={}, measured=measured, sources=(source_record(result),))
        return result

    shift = .004 * across + .001 * up
    before = scan("reference", np.zeros(3))
    current = scan("pre_root", shift)
    post = scan("post_root", shift)
    monkeypatch.setattr(dev.scans, "_scan", lambda _files, capture: cases[capture])
    monkeypatch.setattr(dev, "load_reference", lambda _files: cases[before])
    monkeypatch.setattr(dev, "_touch_view", lambda _path: view)
    monkeypatch.setattr(dev, "_fixed_1g_view", lambda _path: dict(standoff_mm=380., pitch_deg=-5.,
                                                                 incidence_across_deg=23.77, incidence_tilt_deg=0.))
    monkeypatch.setattr(dev.scans, "_request_signature", lambda request, robot: rig)
    monkeypatch.setattr(dev.scans, "_check_scan_setup", lambda a, b: a == b)

    def fit_for(record, correction):
        frame = correction @ dev._registration_frame(files, cases[before])
        targets = {end: np.linalg.solve(frame, tcp(record["states"][name])).tolist() for end, name in NODES.items()}
        return dict(base_from_scan=correction.tolist(), tcp_in_seam=targets, weave_in_seam=record["weave_direction"])

    def save_fit(number, record, correction):
        _, state = dev.touch_state(files, setup, number)
        state.update(wire_tcp_m=wire.tolist(), ends={end: root["states"][name] for end, name in NODES.items()},
                     fit=fit_for(record, correction))
        write_report(dev._touch_file(files, number), state)

    monkeypatch.setattr(dev, "_fit_pass", lambda *_: fit_for(cap, np.eye(4)))
    save_fit(1, root, np.eye(4))
    p1 = dev.calculate_root(files, setup, current, wire)
    dev.require_cap_inputs(files, setup, wire, skip_rescan_correction=True)
    with pytest.raises(ValueError, match="별도로 수집"):
        dev.calculate_p2_from_root(files, setup, wire, current, expected_root=source_record(p1))
    p2_from_root = dev.calculate_p2_from_root(files, setup, wire, post, expected_root=source_record(p1))
    _, target = dev.load_target(files, setup, 2, wire, skip_rescan_correction=True)
    p1_target = read_report(p1)
    expected, recipe = dev._relative_p2_layout(files, p1_target["states"], wire)
    assert target["capture"] == p1_target["capture"] == source_record(current)
    assert target["fit"] == p1_target["fit"]
    assert target["p2_from_root"] == dict(recipe=recipe, recorded_rescan=source_record(post))
    assert p2_from_root.parent == p1.parent
    for end, name in NODES.items():
        np.testing.assert_allclose(tcp(target["states"][name]), tcp(expected[name]), atol=1e-12)
        assert target["states"][WAIT_NODES[end]] == cap["states"][WAIT_NODES[end]]
    assert not (files.work / "root_complete.json").exists()
    with pytest.raises(ValueError, match="재스캔 보정 사용 설정"):
        dev.load_target(files, setup, 2, wire, skip_rescan_correction=False)
    monkeypatch.setattr(dev, "SESSION", files.session)
    monkeypatch.setattr(program, "load_program", lambda: setup)
    legacy = HBeamFiles(tmp_path / "legacy_session", joint)
    dev.save_apply_corrected(legacy)
    active, applied = dev.load_apply_corrected(legacy, 2)
    assert active == p2_from_root and "재스캔은 기록용" in applied["registration"]
    assert applied["states"]["weld_end"] == target["states"]["weld_end"]
    dev.scans.invalidate_target(files, 2)
    if top_flange:
        dev.require_cap_inputs(files, setup, wire)
        _, preview = dev.load_apply_corrected(legacy, 2)
        assert preview["schema"] == dev.scans.P2_FROM_P1_SCHEMA
        dev.root_done(files, p1, True)
        with pytest.raises(ValueError, match="실제 루트 용접"):
            dev.prepare_cap(files, setup, post, wire)
    dev.root_done(files, p1, False)
    if top_flange:
        with pytest.raises(ValueError, match="재스캔"):
            dev.load_apply_corrected(legacy, 2)
    if not shared:
        # operator 2026-11-28: a missing P2 corner touch falls back to the scan as measured instead of stopping
        assert dev.registration_note(files, setup, 2, wire) == "3G P2 모서리 터치 보정 없음 · 스캔값 그대로 목표 계산"
        c2 = np.eye(4)
        c2[:3, 3] = [.001, -.002, .003]
        save_fit(2, cap, c2)
    inputs = dev.prepare_cap(files, setup, post, wire)
    request = read_report(post.parent / "ends/request.json")
    assert request["stage"] == "post_weld"
    programme = read_report(dev.scans.checked_path(inputs["previous"]))
    assert [row["pass_index"] for row in programme["passes"]] == [1, 2]
    row = programme["passes"][1]
    corrections = {"start": .002, "goal": -.001 if top_flange else .002}
    row["rescan_correction"] = {"ends": {end: {"method": "filled_cap", "lateral_shift_m": 0., "height_change_m": height}
                                            for end, height in corrections.items()}}
    for end in NODES:
        offset = np.asarray(programme["probe_offsets_base_m"][end])
        assert offset @ along == offset @ up == 0.
        pose = dev.scans._pose_mm(row[f"{end}_tcp_pose_base_mm"])
        scanner_tip = pose[:3, 3] + pose[:3, :3] @ np.array([0., 0., .018])
        assert scanner_tip @ across == pytest.approx((origin + shift) @ across)
        row[f"{end}_tcp_pose_base_mm"][2][3] += corrections[end] * 1000.
    cases[post].request = request
    cases[post].estimate = dict(passes=[row], rescan_registration=dict(D_base_mm=np.eye(4).tolist()),
                               rescan_correction=dict(applied=True, reference_estimate=inputs["previous"]))
    if top_flange:
        ends = row["rescan_correction"]["ends"]
        observed_goal = ends.pop("goal")
        with pytest.raises(ValueError, match="채워진 비드"):
            dev.calculate_cap(files, setup, post, wire, inputs)
        assert not dev.scans.target_path(files, 2).exists()
        ends["goal"] = observed_goal
        estimate_file = post.parent / "ends/end_estimate.json"
        write_report(estimate_file, cases[post].estimate)
        comparison_file = post.parent / "ends" / dev.CAP_SURFACE_COMPARISON
        comparison = dict(estimate=source_record(estimate_file), reference=inputs["previous"],
                          ends=dict(start=dict(bead_supported=True),
                                    goal=dict(bead_supported=False, height_increase_m=.00001)))
        write_report(comparison_file, comparison)
        with pytest.raises(ValueError, match="기존 표면과 구별"):
            dev.calculate_cap(files, setup, post, wire, inputs)
        assert not dev.scans.target_path(files, 2).exists()
        comparison["ends"]["goal"]["bead_supported"] = True
        write_report(comparison_file, comparison)
    path = dev.calculate_cap(files, setup, post, wire, inputs)
    _, target = dev.load_target(files, setup, 2, wire, skip_rescan_correction=False)
    with pytest.raises(ValueError, match="재스캔 보정 사용 설정"):
        dev.load_target(files, setup, 2, wire, skip_rescan_correction=True)
    assert path.name == "development_p2.json"
    fit_file = dev._touch_file(files, 1 if shared else 2)
    assert target["fit"] == inputs["fit"] == source_record(fit_file)
    assert dev._touch_file(files, 2).is_file() != shared
    for end, name in NODES.items():
        expected = tcp((preview if top_flange else cap)["states"][name])
        expected[:3, 3] += corrections[end] * up
        if not top_flange:
            expected[:3, 3] += shift
        np.testing.assert_allclose(tcp(target["states"][name]), expected, atol=1e-12)
        wait = WAIT_NODES[end]
        assert target["states"][wait] == cap["states"][wait]
    assert target["states"]["robot_start"] == cap["states"]["robot_start"]
    assert target["states"]["weld_wait"] == cap["states"]["weld_wait"]
    assert dev._touch_file(files, 1).is_file()
    if top_flange:
        apply_path, applied = dev.load_apply_corrected(legacy, 2)
        assert apply_path == path
        assert applied["cap_rescan"]["ends"] == row["rescan_correction"]["ends"]
        assert applied["states"]["weld_end"] == target["states"]["weld_end"]
        assert "재스캔" in applied["registration"]
    dev.invalidate_cap(files)
    with pytest.raises(ValueError, match="P2"):
        dev.load_target(files, setup, 2, wire)


@pytest.mark.parametrize("joint", ("top_flange", "web"))
def test_corner_touches_register_geometry_and_preserve_the_recipe(tmp_path, monkeypatch, joint):
    # these synthetic scans have no raw laser legs: the corner-touch fit alone (the raw registration has its own tests)
    monkeypatch.setattr(dev, "scan_registration", lambda _files, _scan, fit: dev.scans._matrix(fit["base_from_scan"]))
    pytest.importorskip("hongik_scan_ros.lab_hbeam_touch")
    files = HBeamFiles(tmp_path, joint)
    files.work.mkdir()
    setup = program.load_program()
    wire = np.asarray(setup["wire_tcp_m"])
    root, cap = (dev._config(files, setup, number) for number in (1, 2))
    root_tips = dev.scans._wire_tips(dev.scans._end_poses(root["states"]), wire)
    world_from_base = np.eye(4)
    world_from_base[:3, 3] = [.10, -.20, .15]
    # Exercise reversed S/E and a one-end estimate's translation of the reference stations.
    inferred_shift = np.array([0., .002, .003])
    s_e = np.asarray([root_tips["goal"], root_tips["start"]]) - world_from_base[:3, 3]
    normal = np.array([0., 0., 1.] if joint == "top_flange" else [0., 1., 0.])
    basis = dev.scans._groove_frame(s_e, normal)
    across = basis[:3, 1]
    width = .006
    bevel = s_e - width * across * (.25 if joint == "top_flange" else 1.)
    physical = {"bevel_root_m": bevel, "square_root_m": bevel + width * across, "groove_top_m": bevel + .01 * normal}
    sections = [{key: value[i] - inferred_shift for key, value in physical.items()} for i in range(2)]
    ref_path, now_path = (files.work / name for name in ("reference.json", "now.json"))
    for path in (ref_path, now_path):
        write_report(path, {})
    reference = SimpleNamespace(path=ref_path, signature={}, world_from_base=world_from_base, basis=basis,
                                request={"stage": "pre_weld"}, sources=[source_record(ref_path)],
                                estimate={"touch_candidate": {"translation_m": inferred_shift.tolist()}},
                                measured={"sections": sections, "section_planes": {name: {"N": normal} for name in ("floor", "top")}})
    np.testing.assert_allclose(dev._root_aim(files, reference), s_e, atol=1e-12)
    datum = dev._registration_frame(files, reference)
    feature = "groove_top_m" if joint == "top_flange" else "square_root_m"
    edge = "square_root_m" if joint == "top_flange" else "groove_top_m"
    np.testing.assert_allclose(datum[:3, 3], physical[edge].mean(axis=0), atol=1e-12)
    current = SimpleNamespace(**vars(reference))
    current.path, current.sources = now_path, [source_record(now_path)]
    fixture_shift = np.array([-.003, .001, .002])
    angle = np.deg2rad(6.)
    c, s = np.cos(angle), np.sin(angle)
    fixture_rotation = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    current.basis, current.estimate = basis.copy(), {}
    current.basis[:3, :3] = fixture_rotation @ basis[:3, :3]
    current.basis[:3, 3] += fixture_shift
    centre = datum[:3, 3]
    moved = {key: (value - centre) @ fixture_rotation.T + centre + fixture_shift for key, value in physical.items()}
    moved[feature] += .002 * (fixture_rotation @ across)
    current.measured = {"sections": [{key: value[i] for key, value in moved.items()} for i in range(2)],
                        "section_planes": {name: {"N": fixture_rotation @ normal} for name in ("floor", "top")}}
    monkeypatch.setattr(dev, "load_reference", lambda _files: reference)
    monkeypatch.setattr(dev, "_recipe_normal", lambda *_: normal)
    monkeypatch.setattr(dev.scans, "_scan", lambda _files, _path: current)
    monkeypatch.setattr(dev.scans, "_request_signature", lambda _request, _robot: {})
    monkeypatch.setattr(dev.scans, "_check_scan_setup", lambda a, b: a == b)
    monkeypatch.setattr(dev, "_touch_view", lambda _path: ("w2neg", 1))
    monkeypatch.setattr(dev, "_fixed_1g_view", lambda _path: dict(standoff_mm=380., pitch_deg=-5.,
                                                                 incidence_across_deg=23.77, incidence_tilt_deg=0.))
    dev.scans.reference_path(files).write_text("{}")
    write_report(files.work / "root_touch_p1.json", dict(reference=reference.sources[0], posture=root["source"],
                 base_from_scan=np.eye(4).tolist(), wire_tcp_m=wire.tolist()))
    if joint == "top_flange":
        write_report(files.work / "corner_touch_p1.json", dict(geometry_rule="hbeam_corner_landmarks/1", landmark="bevel_root_m",
                     reference=reference.sources[0], posture=root["source"], root_posture=root["source"],
                     wire_tcp_m=wire.tolist(), ends={end: root["states"][key] for end, key in NODES.items()}, fit={"valid": True}))
    # operator 2026-11-28: no corner touch yet -> the scan as measured (scan-only fit), with a note
    assert "모서리 터치 보정 없음" in dev.registration_note(files, setup, 1, wire)

    # The cap welding direction can be opposite to P1 while both postures touch the same physical ends.
    cap_states = cap["states"]
    start, goal = NODES.values()
    cap_states[start], cap_states[goal] = cap_states[goal], cap_states[start]
    local_poses = {}
    for number, record in enumerate((root, cap), start=1):
        calibration = dev.calibration_pass(files, setup, number, wire)
        touch_shift = np.array([.008, -.004, .005]) * calibration
        mapping = dev.pass_ends_by_root(files, setup, number, wire)
        assert mapping["start"] == ("start" if number == 1 else "goal")
        if calibration == number:
            for root_end, pass_end in mapping.items():
                sample = dict(record["states"][NODES[pass_end]])
                orientation = tcp(sample)[:3, :3]
                if number == 1:
                    angle = np.deg2rad(.15)
                    c, s = np.cos(angle), np.sin(angle)
                    orientation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) @ orientation
                    sample["orientation_xyzw"] = matrix_quat(orientation).tolist()
                station = 1 if root_end == "start" else 0
                touch_world = physical[feature][station] + world_from_base[:3, 3] + touch_shift
                sample["position_m"] = (touch_world - orientation @ wire).tolist()
                dev.record_touch(files, setup, number, root_end, sample, "<robot name='test'/>", wire)
            dev.fit_touch(files, setup, number, wire)
        _, fit = dev.require_fit(files, setup, number, wire)
        assert fit["metrics"]["left_at_points_mm"] == pytest.approx([0., 0.], abs=1e-9)
        np.testing.assert_allclose(np.asarray(fit["base_from_scan"])[:3, 3], touch_shift, atol=1e-12)
        if record["weave_direction"] is not None:
            np.testing.assert_allclose(datum[:3, :3] @ fit["weave_in_seam"], record["weave_direction"], atol=1e-12)
        local_poses[number] = {end: np.asarray(fit["tcp_in_seam"][pass_end]) for end, pass_end in mapping.items()}

    first, second = (dev.scans._wire_tips(local_poses[number], wire) for number in (1, 2))
    imported_cap = dev.scans._wire_tips(dev.scans._end_poses(cap["states"]), wire)
    for end, other in mapping.items():
        np.testing.assert_allclose(datum[:3, :3] @ (second[end] - first[end]), imported_cap[other] - root_tips[end], atol=1e-12)
        old_r1, old_r2 = (tcp(record["states"][NODES[key]])[:3, :3] for record, key in ((root, end), (cap, other)))
        new_r1, new_r2 = (local_poses[number][end][:3, :3] for number in (1, 2))
        np.testing.assert_allclose(new_r1.T @ new_r2, old_r1.T @ old_r2, atol=1e-12)
        station = 1 if end == "start" else 0
        root_from_touch = datum[:3, :3] @ first[end] + centre - physical[feature][station]
        expected_offset = width * across / 4 - .010 * normal if joint == "top_flange" else 0.
        np.testing.assert_allclose(root_from_touch, expected_offset, atol=1e-12)

    dev.calculate_root(files, setup, now_path, wire)
    _, target = dev.load_target(files, setup, 1, wire)
    centre_world = centre + world_from_base[:3, 3]
    for end, state_name in NODES.items():
        pose = tcp(target["states"][state_name])
        tip = dev.scans._wire_tips({end: pose}, wire)[end]
        expected = centre_world + [.008, -.004, .005] + fixture_shift + fixture_rotation @ (root_tips[end] - centre_world)
        np.testing.assert_allclose(tip, expected, atol=1e-12)
        # the taught torch attitude is kept; only the wire tip follows the registered scan
        np.testing.assert_allclose(pose[:3, :3], tcp(root["states"][state_name])[:3, :3], atol=1e-12)
        assert target["states"][WAIT_NODES[end]] == root["states"][WAIT_NODES[end]]


def test_1g_reference_controls_repeat_scan_distance_and_angles(tmp_path, monkeypatch):
    files = HBeamFiles(tmp_path, "top_flange")
    setup = program.load_program()
    source = tmp_path / "global.json"
    placement = setup["positions"]["1G"]["placement"]
    write_report(source, placement)
    spec = tmp_path / "joint.json"
    write_report(spec, {"global_input": source_record(source)})
    view = dict(standoff_mm=380.3, pitch_deg=-5., incidence_across_deg=23.77, incidence_tilt_deg=0.,
                arm_configuration="w2neg", tool_yaw_along_SE=1)
    ref, repeat = tmp_path / "reference.json", tmp_path / "repeat.json"
    views = {ref: view, repeat: dict(view)}
    monkeypatch.setattr(dev, "_fixed_1g_view", views.__getitem__)
    monkeypatch.setattr(dev, "_touch_view", lambda _path: ("w2neg", 1))
    outputs = dev.scan_inputs(files, setup, SimpleNamespace(path=ref, request={"joint_spec": source_record(spec)}))
    assert read_report(outputs[0]) == placement
    assert read_report(outputs[1])["scan_view"] == view
    dev._require_same_view(files, ref, repeat)
    views[repeat]["standoff_mm"] = 406.2
    with pytest.raises(ValueError, match="380.3 → 406.2 mm"):
        dev._require_same_view(files, ref, repeat)
    views[repeat].update(standoff_mm=380.3, pitch_deg=-9.)
    with pytest.raises(ValueError, match="피치"):
        dev._require_same_view(files, ref, repeat)
    # the planner's own incidence choice: a few degrees are accepted with a note, more is refused
    views[repeat].update(pitch_deg=-5., incidence_across_deg=21.55)
    assert "입사각" in dev._require_same_view(files, ref, repeat)
    views[repeat].update(incidence_across_deg=23.77)
    assert dev._require_same_view(files, ref, repeat) == ""
    views[repeat].update(incidence_across_deg=30.)
    with pytest.raises(ValueError, match="관측 조건"):
        dev._require_same_view(files, ref, repeat)


def test_1g_uses_the_original_wait_and_traverse_for_a_corrected_endpoint():
    from construct_robot.application.scan_start_touch import start_touch_policy

    recipe = program.load_program()["positions"]["1G"]["passes"]["1"]
    states = deepcopy(recipe["states"])
    states[NODES["start"]]["position_m"][0] += .002
    rows = program.build_pass("1G", recipe, states)
    contact = next(row for row in rows if row.get("start_touch_probe"))
    assert contact["touch_guard"] and contact["collision_checking"]
    assert contact["start_touch_probe"] == start_touch_policy("1G")
    assert "start_touch_via" not in contact
    nominal = contact["start_touch_nominal"].position
    assert [nominal.x, nominal.y, nominal.z] == pytest.approx(states[NODES["start"]]["position_m"])
    for name in WAIT_NODES.values():
        wait = next(row for row in rows if row.get("pose_name") == name)
        _, _, joints, pose = program.state_pose(recipe["states"][name])
        assert wait["positions"] == joints and wait["tcp_pose"] == pose
        assert not wait.get("resolve_target_tcp_ik")


@pytest.mark.parametrize(("position", "number"), (("1G", 2), ("3G", 1), ("3G", 2)))
def test_scanned_waits_drive_checked_entry_and_exit(tmp_path, monkeypatch, position, number):
    setup = program.load_program()
    files = HBeamFiles(tmp_path, program.JOINTS[position])
    record = dev._config(files, setup, number)
    wire = np.asarray(setup["wire_tcp_m"])
    poses = dev.scans._end_poses(record["states"])
    tips = dev.scans._wire_tips(poses, wire)
    along = tips["goal"] - tips["start"]
    along /= np.linalg.norm(along)
    normal = np.array([0., 0., 1.] if position == "1G" else [0., 1., 0.])
    normal -= (normal @ along) * along
    normal /= np.linalg.norm(normal)
    across = np.cross(normal, along)
    sections = [dict(groove_top_m=(tip + .005 * normal + .008 * across).tolist(),
                     bevel_root_m=(tip - .005 * normal + .003 * across).tolist(),
                     square_root_m=(tip - .005 * normal - .002 * across).tolist())
                for tip in tips.values()]
    measured = dict(sections=sections, centerline=dict(u=along, n=normal),
                    section_planes=dict(top=dict(N=normal, c=normal @ tips["start"] + .005)))
    basis = np.eye(4)
    basis[:3, 2] = normal
    scan = SimpleNamespace(world_from_base=np.eye(4), basis=basis, measured=measured, estimate={})
    monkeypatch.setattr(dev.scans, "_scan", lambda *_: scan)
    fit, capture = tmp_path / "fit.json", tmp_path / "capture.json"
    write_report(fit, dict(fit=dict(base_from_scan=np.eye(4).tolist())))
    write_report(capture, {})
    original = dict(states=record["states"], wire_tcp_m=wire.tolist(), capture=source_record(capture),
                    fit=source_record(fit))
    planned = dev.plan_scanned_waits(files, original, wire)
    rows = program.build_pass(position, record, planned["states"], scan_target=planned)
    steps = {row["weld_scenario_stage"]: row for row in rows}
    assert "weld_wait" not in steps
    assert rows[0]["keep_moveit_collision_checking"]
    assert steps["start_wait"]["resolve_target_tcp_ik"] and steps["start_wait"]["touch_guard"]
    assert steps["start_contact"]["hbeam_scan_entry"] and steps["start_contact"]["collision_checking"]
    assert steps["goal_wait"]["hbeam_scan_exit"] and steps["goal_wait"]["collision_checking"]
    end, start = steps["start_contact"]["points"][-1], steps["weld_motion"]["points"][0]
    assert [getattr(end.position, axis) for axis in "xyz"] == pytest.approx(
        [getattr(start.position, axis) for axis in "xyz"], abs=1e-12)
    assert program.quaternion_angular_distance(end.orientation, start.orientation) == pytest.approx(0., abs=1e-7)
    wait = tcp(planned["states"][WAIT_NODES["start"]])
    offset = wait[:3, 3] - poses["start"][:3, 3]
    np.testing.assert_allclose(wait[:3, :3], poses["start"][:3, :3], atol=1e-12)
    # the taught FINISH follows the scanned goal WAIT (orientation kept) and is reached by IK
    goal_shift = (tcp(planned["states"][WAIT_NODES["goal"]])[:3, 3]
                  - tcp(record["states"][WAIT_NODES["goal"]])[:3, 3])
    finish, taught_finish = (tcp(states["weld_finish"]) for states in (planned["states"], record["states"]))
    np.testing.assert_allclose(finish[:3, 3] - taught_finish[:3, 3], goal_shift, atol=1e-12)
    np.testing.assert_allclose(finish[:3, :3], taught_finish[:3, :3], atol=1e-12)
    assert steps["finish"]["resolve_target_tcp_ik"]
    from construct_robot.application import hbeam_sequence_trace as trace
    layer = trace.plan_layer(rows, planned["states"], wire)
    labels = [node["label"] for node in layer["nodes"]]
    assert labels[0] == "INITIAL" and labels[-1] == "FINISH"
    assert {"START WAIT", "START", "GOAL", "GOAL WAIT"} <= set(labels) and layer["lines"]
    np.testing.assert_allclose(layer["nodes"][-1]["tip"], finish[:3, 3] + finish[:3, :3] @ wire, atol=1e-6)
    if position == "3G":
        assert float(offset @ -poses["start"][:3, 2]) == pytest.approx(np.linalg.norm(offset))
    else:
        assert len(steps["start_contact"]["points"]) == 3
        assert offset @ normal >= .005 - 1e-9


def test_root_approach_uses_the_checked_corridor_for_entry_and_exit(monkeypatch, tmp_path):
    from construct_robot.core.sequence_model import validate_managed_weld_sequence

    setup = program.load_program()
    record = setup["positions"]["1G"]["passes"]["1"]
    states = record["states"]
    routes = {}
    for end, target in NODES.items():
        goal = tcp(states[target])
        above = goal.copy()
        above[2, 3] += .015
        near = goal.copy()
        near[2, 3] += .0005
        anchor = "robot_start" if end == "start" else WAIT_NODES[end]
        routes[end] = dict(anchor=anchor, nominal=goal.tolist(), transit=[tcp(states[anchor]).tolist(), above.tolist()],
                           near=near.tolist(), probe_depth_m=.003)
    plan = dict(noncontact=False, normal_world=[0., 0., 1.], routes=routes)
    rows = program.build_pass("1G", record, states, root_approach=plan)
    assert validate_managed_weld_sequence(rows, require_complete=True)
    stages = {row["weld_scenario_stage"]: row for row in rows}
    original = {row["weld_scenario_stage"]: row for row in program.build_pass("1G", record, states)}
    assert "weld_wait" not in stages and rows[0]["keep_moveit_collision_checking"]
    assert stages["start_wait"]["positions"] == tuple(states["robot_start"]["positions"])
    assert stages["weld_motion"]["points"] == original["weld_motion"]["points"]
    entry = stages["start_contact"]
    assert entry["hbeam_scan_entry"] and entry["collision_checking"]
    assert entry["start_touch_probe"]["max_descent_m"] == .003
    assert entry["points"][0] == stages["start_safe"]["points"][-1]
    exit_step = stages["goal_wait"]
    assert exit_step["hbeam_scan_exit"] and exit_step["collision_checking"]
    assert exit_step["points"][0].position.z - stages["weld_motion"]["points"][-1].position.z == pytest.approx(.015)

    guarded = Mock(return_value=(True, "guarded transfer"))
    from contextlib import nullcontext
    monkeypatch.setattr("construct_robot.application.hongik_hbeam_runtime.endpoint_touch_enable", Mock(return_value=nullcontext()))
    monkeypatch.setattr("construct_robot.application.hongik_hbeam_runtime.guarded_move", guarded)
    gui = SimpleNamespace(node=Mock(), log=Mock(), error=Mock(), _set_fastech_output_sync=Mock())
    runtime = HongikHBeamRuntime(gui, tmp_path, threading.Event(), False, Mock())
    assert runtime._run_sequence_step(stages["start_safe"], True) == (True, "guarded transfer")
    assert guarded.call_args.args[1]["touch_guard"]
    assert not guarded.call_args.args[1]["continue_after_touch"]

    routes["start"].update(blocked_at="target", witness=dict(tool_link="gas_nozzle", piece="column_flange"))
    with pytest.raises(ValueError, match="START.*gas_nozzle / column_flange"):
        program.build_pass("1G", record, states, root_approach=plan)


def test_fixture_clearance_checks_swept_parts_and_only_exempts_wire_backing_contact():
    from itertools import product
    from construct_robot.application.hongik_hbeam_root_approach import FixtureClearance

    pytest.importorskip("scan_l0.capture_standoff")
    box = np.asarray(list(product((-.001, .001), repeat=3)))
    first, last = np.eye(4), np.eye(4)
    last[0, 3] = .020
    between = box + [.010, 0., 0.]
    test = FixtureClearance([("nozzle", False, box)], [("column", between)])
    assert test.segment(first, first)[0] == pytest.approx(.008)
    assert test.segment(last, last)[0] == pytest.approx(.008)
    assert test.segment(first, last)[2] == "column"
    assert test.segment(first, last)[0] == pytest.approx(0.)
    backing = FixtureClearance([("wire", True, box)], [("backing", between), ("column", between + [.004, 0., 0.])])
    assert backing.segment(first, last, wire_contact="backing")[2] == "column"
    solid = FixtureClearance([("nozzle", False, box)], [("backing", between)])
    assert solid.segment(first, last, wire_contact="backing")[2] == "backing"


def test_runtime_uses_private_state_and_does_not_change_builder_rows(tmp_path, monkeypatch):
    builder = object()
    node = SimpleNamespace(run_sequence_named_pose=lambda *_: (True, "at position"))
    gui = SimpleNamespace(node=node, log=lambda _: None, error=pytest.fail, post=lambda fn, *args: fn(*args),
                          sequence_model=builder, sequence_stop_requested=False,
                          sequence_steps=[{"type": "builder row"}], hicomm_client=None,
                          execution_allowed=True, fastech_connected=True, hicomm_connected=False,
                          robot_connected={"right": True}, _set_fastech_output_sync=lambda *_: (True, "ok"))
    runtime = HongikHBeamRuntime(gui, tmp_path, threading.Event(), True, lambda _: None)
    rows = [{"type": "named_pose", "planning_group": "right_manipulator", "parallel_slot": 1}]
    saved = deepcopy(rows)
    runtime.run_rows(rows, "1G")
    assert runtime.sequence_model.status == "complete"
    assert gui.sequence_model is builder and gui.sequence_steps == [{"type": "builder row"}]
    assert not gui.sequence_stop_requested
    assert rows == saved


@pytest.mark.parametrize("position", ("1G", "3G"))
def test_fake_arc_with_no_hicomm_completes_clearance_pass_without_touch_probe(tmp_path, monkeypatch, position):
    from construct_robot.application import scan_start_touch

    setup = program.load_program()
    record = setup["positions"][position]["passes"]["1"]
    states = record["states"]
    weld = program.build_pass(position, record, states, resolve_ik=True)
    dry = program.build_pass(position, record, states, resolve_ik=True, noncontact=True)
    traverse = next(row for row in weld if row.get("start_touch_probe"))
    outward = np.asarray(scan_start_touch.search_up(traverse["start_touch_probe"]))
    clearance = outward * record["scenario"]["safe_approach_mm"] * .001
    original_motion, dry_motion = (next(row for row in batch if row.get("weld_scenario_stage") == "weld_motion")
                                   for batch in (weld, dry))
    for original, lifted in zip(original_motion["points"], dry_motion["points"], strict=True):
        assert [getattr(lifted.position, a) - getattr(original.position, a) for a in "xyz"] == pytest.approx(clearance)
        assert lifted.orientation == original.orientation
    if position == "3G":
        stages = {row.get("weld_scenario_stage"): row for row in dry}
        for stage, end in (("start_wait", "start"), ("goal_wait", "goal")):
            wait = stages[stage]
            assert wait["type"] == "motion" and wait["collision_checking"]
            point = wait["points"][-1].position
            original_wait = tcp(states[WAIT_NODES[end]])[:3, 3]
            assert [point.x, point.y, point.z] == pytest.approx(original_wait + clearance)
        approach = stages["start_safe"]["points"][-1].position
        original_wait = tcp(states[WAIT_NODES["start"]])[:3, 3]
        assert [approach.x, approach.y, approach.z] == pytest.approx(original_wait + clearance)

    measured = program.state_pose(states["weld_start_wait"])[-1]

    def cartesian_motion(row, execute):
        nonlocal measured
        if execute:
            assert row["touch_guard"] and not row["continue_after_touch"]
            measured = row["points"][-1]
        return True, "at TCP target"

    probe = Mock(side_effect=RuntimeError("unexpected physical Traverse"))
    monkeypatch.setattr(scan_start_touch, "seek_start_touch", probe)
    node = SimpleNamespace(run_sequence_cartesian_motion=Mock(side_effect=cartesian_motion),
                           run_sequence_named_pose=Mock(return_value=(True, "at WAIT")),
                           _current_tcp_pose=lambda _: measured, node_touch_input_states={"right": False},
                           fastech_touch_input_at=monotonic(), cancel_active_motion=Mock())
    client = Mock(connected=False)
    client.latest_status.return_value = None
    gui = SimpleNamespace(node=node, log=Mock(), error=Mock(), post=lambda fn, *args: fn(*args),
                          hicomm_client=client, hicomm_connected=False, fastech_connected=True,
                          fastech_previous_state=SimpleNamespace(connected=True, digital_out=[True]),
                          execution_allowed=True, robot_connected={"right": True}, _set_fastech_output_sync=Mock())
    runtime = HongikHBeamRuntime(gui, tmp_path, threading.Event(), True, Mock())
    for hook in ("_begin_weld_feedback_record", "_finish_weld_feedback_record", "_record_actual_tcp_until_motion_done"):
        monkeypatch.setattr(runtime, hook, Mock())

    with pytest.raises(RuntimeError, match="feedback confirming ARC OFF"):
        runtime.run_rows(weld, position)
    runtime.run_rows(dry, position, noncontact=True)
    assert runtime.sequence_model.status == "complete"
    assert runtime.weld_arc_established_event.is_set()
    assert any(call.args[0]["weld_scenario_stage"] == "weld_motion" and call.args[1]
               for call in node.run_sequence_cartesian_motion.call_args_list)
    probe.assert_not_called()
    gui._set_fastech_output_sync.assert_not_called()
    client.allow_outputs.assert_not_called()
    client.update_setpoints.assert_not_called()
    with pytest.raises(RuntimeError, match="Hi-COMM before wire feed"):
        runtime.run_rows(program.cleaner_rows(setup, .3), position)
    real = HongikHBeamRuntime(gui, tmp_path, threading.Event(), False, Mock())
    with pytest.raises(RuntimeError, match="Connect Hi-COMM"):
        real.run_rows(weld, position)
    gui.fastech_previous_state.digital_out[0] = False
    with pytest.raises(RuntimeError, match="Fastech DO0 ON"):
        runtime.run_rows(dry, position, noncontact=True)
    gui.fastech_connected = False
    with pytest.raises(RuntimeError, match="Connect Fastech Ethernet"):
        runtime.run_rows(dry, position, noncontact=True)


def test_development_automatically_confirms_only_the_current_scan_execution():
    from construct_robot.gui.hongik_hbeam_development_panel import HongikHBeamDevelopmentPanel

    future = Future()
    future.set_result(SimpleNamespace(success=True))
    client = Mock()
    client.service_is_ready.return_value = True
    client.call_async.return_value = future
    panel = HongikHBeamDevelopmentPanel.__new__(HongikHBeamDevelopmentPanel)
    panel.command = Mock()
    panel.sequence_panel = None
    panel.stopped = threading.Event()
    panel.gui = SimpleNamespace(post=lambda fn, *args: fn(*args), execution_allowed=True,
                                node=Mock(), post_latest=Mock())
    panel.sensing = SimpleNamespace(confirm_service=client)
    panel._message = Mock()

    panel._line(panel.command, "CONFIRM bf_scan: ready", confirm_scan=False)
    panel._line(Mock(), "CONFIRM bf_scan: ready", confirm_scan=True)
    client.call_async.assert_not_called()
    panel._line(panel.command, "CONFIRM bf_scan: ready", confirm_scan=True)
    client.call_async.assert_called_once()
    assert client.call_async.call_args.args[0].data is True
    panel._message.assert_called_with("스캔 이동 자동 승인")
    panel.stopped.set()
    panel._line(panel.command, "CONFIRM bf_scan: ready", confirm_scan=True)
    client.call_async.assert_called_once()


def test_baseline_scan_reports_preplanning_feedback_timeout(monkeypatch):
    from construct_robot.gui import hongik_hbeam_development_panel as dev_panel

    implementation = dev_panel.HongikHBeamDevelopmentPanel
    panel = implementation.__new__(implementation)
    panel.stopped = threading.Event()
    panel._line = Mock()

    def run(args, callback):
        callback('capture rc 1: {"status":"REFUSED","message":"back-and-forth REFUSED: bf_approach: '
                 'move_group not answering (no /joint_states on /joint_states within 0.5 s before planning: '
                 'nothing sent) - nothing sent"}')
        return 1

    command = Mock(run=Mock(side_effect=run))
    monkeypatch.setattr(dev_panel, "HBeamCommand", lambda _: command)
    with pytest.raises(RuntimeError, match=r"관절 피드백\(/joint_states\).*이동 명령 미전송"):
        panel._command("scan-tool", ["top_flange", "scan"], confirm_scan=True)
    command.run.assert_called_once()
    assert panel.command is None


def test_development_tab_has_its_own_stages_and_controls(monkeypatch, tmp_path):
    import tkinter as tk
    from construct_robot.gui import hongik_hbeam_development_panel as development_gui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        gui = SimpleNamespace(root=root, hbeam_sequence_panel=object(), hicomm_connected=True)
        sensing = SimpleNamespace(gui=gui, files=HBeamFiles(tmp_path, "top_flange"))
        panel = development_gui.HongikHBeamDevelopmentPanel(sensing, root)
        assert panel.listbox.size() == 39
        assert "1G 재스캔 기록 · P1 스캔으로 P2 계산" in panel.listbox.get(10)
        assert "3G 재스캔 기록 · P1 스캔으로 P2 계산" in panel.listbox.get(29)
        correction = next(control for control, _ in panel.controls if "text" in control.keys()
                          and control["text"] == "재스캔 보정 사용")
        assert not panel.use_rescan_correction.get()
        correction.invoke()
        assert panel.use_rescan_correction.get()
        assert "1G P1 후 재스캔 · P2 보정" in panel.listbox.get(10)
        assert "3G P1 후 재스캔 · P2 보정" in panel.listbox.get(29)
        correction.invoke()
        assert not panel.use_rescan_correction.get()
        assert "재스캔 기록" in panel.listbox.get(10) and "재스캔 기록" in panel.listbox.get(29)
        assert {"모서리 시작 기록", "모서리 끝 기록", "선택 자세 모서리 2점 보정"} <= {
            str(control["text"]) for control, _ in panel.controls if "text" in control.keys()}
        assert not hasattr(panel, "approve_scan")
        assert panel.fake_arc.get() and not panel.active
        monkeypatch.setattr(development_gui.messagebox, "askyesno", lambda *_args, **_kwargs: True)
        panel._run = Mock()
        panel._begin = lambda work, **_options: work()
        panel.start(10, only=True)
        panel._run.assert_called_once_with(10, 10, True, False, tmp_path, True, 1.)
    finally:
        root.destroy()


def test_development_record_only_rescans_collect_data_and_use_p1_targets(monkeypatch, tmp_path):
    from construct_robot.gui import hongik_hbeam_development_panel as gui

    setup = program.load_program()
    panel = object.__new__(gui.HongikHBeamDevelopmentPanel)
    panel.stages = tuple(hbeam_sequence.Stage(*row) for row in setup["stages"])
    panel.gui = object()
    panel.stopped = threading.Event()
    panel._message = Mock()
    panel._movement = Mock()
    caps = [tmp_path / f"scan_{i}.json" for i in (1, 2, 3, 4)]
    panel._capture = Mock(side_effect=caps)
    panel._estimate = Mock()
    panel._publish_comparison = Mock()
    panel._trace_scan = Mock()
    panel._trace_weld = Mock()
    panel._trace_plan = Mock()
    panel._prepare_root_approach = Mock()
    panel._files = lambda position: HBeamFiles(tmp_path, program.JOINTS[position])
    receipt = tmp_path / "target.json"
    write_report(receipt, {})

    def target(files, settings, number, wire, *, skip_rescan_correction=None):
        assert skip_rescan_correction is True
        return receipt, dict(states={"corrected": (files.joint, number)}, weave_direction=None)

    monkeypatch.setattr(dev, "require_fit", Mock())
    monkeypatch.setattr(dev, "registration_note", Mock(return_value=""))
    monkeypatch.setattr(dev, "view_note", Mock(return_value=""))
    monkeypatch.setattr(dev, "require_cap_inputs", Mock())
    monkeypatch.setattr(dev, "load_reference", Mock(return_value=object()))
    baseline = Mock(return_value=(receipt, object()))
    monkeypatch.setattr(dev, "root_baseline", baseline)
    monkeypatch.setattr(dev, "load_target", target)
    monkeypatch.setattr(dev, "calculate_root", Mock(return_value=receipt))
    monkeypatch.setattr(dev, "save_apply_corrected", Mock())
    from_root = Mock(return_value=receipt)
    monkeypatch.setattr(dev, "calculate_p2_from_root", from_root)
    monkeypatch.setattr(dev, "plan_scanned_waits", lambda _files, target, _wire: target)
    real_correction = Mock(side_effect=AssertionError("record-only rescan must never estimate a cap"))
    monkeypatch.setattr(dev, "prepare_cap", real_correction)
    monkeypatch.setattr(dev, "invalidate_cap", Mock())
    monkeypatch.setattr(dev, "root_done", Mock())
    monkeypatch.setattr(program, "build_pass", Mock(return_value=[]))
    runtime = Mock()
    monkeypatch.setattr(gui, "HongikHBeamRuntime", Mock(return_value=runtime))

    panel._run(0, len(panel.stages) - 1, True, False, tmp_path, True)

    assert [call.args[0].joint for call in panel._capture.call_args_list] == ["top_flange", "top_flange", "web", "web"]
    assert [call.args[1] for call in panel._estimate.call_args_list] == caps[::2]
    assert [call.args[3] for call in from_root.call_args_list] == caps[1::2]
    assert [call.kwargs["require_weld"] for call in baseline.call_args_list] == [False, False]
    assert [(call.args[0], call.args[2]["corrected"]) for call in program.build_pass.call_args_list] == [
        (position, (program.JOINTS[position], number))
        for position in ("1G", "3G") for number in (1, 2)]
    real_correction.assert_not_called()
    runtime.feedback.shutdown.assert_called_once()
