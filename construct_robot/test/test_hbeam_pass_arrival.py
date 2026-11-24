from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from construct_robot.application import hbeam_pass_arrival as arrival
from construct_robot.application.hbeam_sensing import write_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel


@pytest.mark.parametrize(("geometric_exit", "requested_mm", "distances"), [
    (0.0, 20, (.02, .02)), (.008, 20, (.02, .02)), (.05, 20, (.05, .02)), (.05, 0, (.05, 0.0)),
])
def test_pass_stop_short_is_kept_without_an_expanded_scene(geometric_exit, requested_mm, distances):
    assert arrival.pass_stop_distances(geometric_exit, requested_mm, .10) == pytest.approx(distances)


def test_pass_stop_short_cannot_exceed_reach():
    with pytest.raises(ValueError, match="접근 범위"):
        arrival.pass_stop_distances(0.0, 120.0, .10)


def test_arrival_candidates_deduplicate_whole_turns_without_changing_the_order():
    hongik = pytest.importorskip("hongik_scan_ros.lab_hbeam_arrive")
    measured = np.zeros(6)
    first = np.array([.1, .2, .3, .4, .5, .6])
    second = np.array([.1, .2, .3, -2.7, -.5, -2.5])
    wrap = np.array([0., 0., 0., 2. * np.pi, 0., -2. * np.pi])
    limits = np.full(6, 2. * np.pi)
    chosen = hongik.arrival_candidates([second, first + wrap, first], measured, measured, -limits, limits)

    np.testing.assert_allclose(chosen, [first, second])


@pytest.fixture
def root_collision_session():
    hongik = pytest.importorskip("hongik_scan_ros.lab_hbeam_arrive")
    from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix
    from construct_robot.core.collision_matrix import acm_allowing

    tool = ["hongik_welding_wire_link", "hongik_gas_nozzle_link", "hongik_contact_tip_link",
            "hongik_eoat_scanner_link", "hongik_eoat_bracket_link"]
    parts = ["cell/bevel", "cell/floor", "cell/column", "hongik_hbeam_link"]
    names = [*tool, *parts]
    base = AllowedCollisionMatrix(entry_names=names, entry_values=[
        AllowedCollisionEntry(enabled=[i == j for j in range(len(names))]) for i in range(len(names))
    ])
    session = hongik.Session.__new__(hongik.Session)
    platform = session.plat = Mock()
    platform.robot_description = "".join(f'<link name="{name}"/>' for name in names)
    platform._acm_read.return_value = base
    platform._acm_with.side_effect = lambda matrix, left, right, **_: acm_allowing(
        matrix, [(a, b) for a in left for b in right])
    platform._acm_set.return_value = True
    session.weld_on, session.weld_keep, session.nominal_objs = False, False, []
    session.weld_acm = session.acm_base = session.root_collision = None
    session.scene_ids, session.prefix = parts[:-1], "cell/"
    session.scene_rec = {"joints": {"top_flange": {"pieces": ["bevel", "floor"]}}}
    session.v_line, session.acc, session.log, session.be = .01, .1, {}, Mock()
    return session, base, tool, parts


def test_p1_changes_only_wire_groove_pairs_during_the_final_line(root_collision_session):
    session, base, tool, parts = root_collision_session
    session.set_root_contact("top_flange", ["bevel", "floor"])
    session.plat._acm_set.assert_not_called()
    assert session.log["moveit_collision_checking"] is True
    assert session.v_line == .0005
    q, target = np.zeros(6), np.eye(4)

    session.line_from(q, target, "pre-touch", wire_contact=False)
    session.plat._acm_set.assert_not_called()
    session.line_from(q, target, "root-touch")
    allowed, restored = [call.args[0] for call in session.plat._acm_set.call_args_list]
    pairs = set()
    names = list(allowed.entry_names)
    for link in tool:
        for part in parts:
            if allowed.entry_values[names.index(link)].enabled[names.index(part)]:
                pairs.add((link, part))
    assert pairs == {(tool[0], part) for part in ("cell/bevel", "cell/floor", "hongik_hbeam_link")}
    assert restored == base and not session.weld_on


def test_p1_restores_collision_checks_when_the_final_line_check_raises(root_collision_session):
    session, base, _, _ = root_collision_session
    session.set_root_contact("top_flange", ["bevel", "floor"])
    session.be.check_linear_sequence_from.side_effect = RuntimeError("planner error")

    with pytest.raises(RuntimeError, match="planner error"):
        session.line_from(np.zeros(6), np.eye(4), "root-touch")

    session.plat._acm_set.assert_called_with(base)
    assert not session.weld_on


def test_p1_refuses_a_scene_with_scanner_collision_already_exempted(root_collision_session):
    session, base, tool, parts = root_collision_session
    names = list(base.entry_names)
    base.entry_values[names.index(tool[3])].enabled[names.index(parts[2])] = True
    hongik = pytest.importorskip("hongik_scan_ros.lab_hbeam_arrive")
    with pytest.raises(hongik.Stop, match="hongik_eoat_scanner_link, cell/column"):
        session.set_root_contact("top_flange", ["bevel", "floor"])
    session.plat._acm_set.assert_not_called()


def file(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def report(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_report(path, values)
    return source_record(path)


@pytest.fixture
def scan(tmp_path, monkeypatch):
    def build(joint, run=None, baseline=None):
        run = tmp_path / (run or joint)
        flange = file(run / "robot/robot_description.urdf", '''<robot name="test"><link name="World"/>
          <link name="base"/><joint name="base_joint" type="fixed"><origin xyz="0 0.5 0"/>
          <parent link="World"/><child link="base"/></joint></robot>''')
        poses = {}
        for end, x in (("start", 150.0), ("goal", 0.0)):
            M = np.diag([1.0, -1.0, -1.0, 1.0])
            M[:3, 3] = [x, 0.0, 20.0]
            poses[f"{end}_tcp_pose_base_mm"] = M.tolist()
        wire = np.eye(4)
        wire[2, 3] = 18.0
        programme = report(tmp_path / "programme.json", arrival=dict(pass_role="root", wire_mm=18.0, nozzle_to_point_mm=20.0))
        request = dict(base_frame="base", tcp_frame="tcp", wire={"length_mm": 18.0},
                       source_programme=programme, tcp_from_wire_mm=wire.tolist())
        measured = report(run / "ends/measured_joint.json", joint_id=joint, frame="base")
        estimate = report(run / "ends/end_estimate.json", frame="base", status="ENDS_ESTIMATED", endpoints_ready=True,
                          request=request, seam_frame={"u": [1, 0, 0]},
                          passes=[dict(poses, weld_direction=dict(travel="E->S", sign_t=-1))])
        result_fields = dict(run_dir=str(run), joint=joint, capture={"status": "OK"}, end_estimate=estimate,
                             platform_config={"path": "platform.yaml"})

        def pose(x, y, z):
            return dict(group="right_manipulator", position_m=[x, y, z], orientation_xyzw=[0, 0, 0, 1])

        saved = {
            "hbeam_p1": {"weld_start": pose(.10, .5, .1), "weld_end": pose(0, .5, .1),
                         "weld_start_wait": pose(.10, .5, .108), "weld_goal_wait": pose(0, .5, .11)},
            "hbeam_p2": {"weld_start": pose(.09, .506, .103), "weld_end": pose(.02, .508, .104)},
        }
        monkeypatch.setattr(arrival, "load_pass_posture_poses", lambda pos, name: {
            "source": file(tmp_path / f"{pos}_{name}.yaml", name), "states": saved[name]})
        if baseline:
            expected = {"weld_start": pose(.17, .507, .11), "weld_end": pose(.02, .509, .112)}
            p2 = report(run / "ends/p2_correction.json", schema="construct_robot.hbeam_p2_correction/1",
                        status="REVIEW_REQUIRED", run=run.name, baseline=str(baseline), states=expected, sources=[])
            result_fields.update(p1_rescan=True, p2_correction=p2)
        result = report(run / "LAB_HBEAM_RESULT.json", **result_fields)
        if not baseline:
            C = np.eye(4)
            C[0, 3] = .010
            touches = file(run / "gui_touches.yaml", "touch poses")
            report(run / "gui_correction.json", schema="hongik.lab_hbeam_touch_correction/2", joint=joint,
                   wire_mm=18.0, robot_model_sha256=source_record(flange)["sha256"],
                   C_base_m=C.tolist(), frame="base", tcp_frame="tcp", records=source_record(touches),
                   reference_scan={"result": result, "measured_joint": measured},
                   points=[{"end": e, "record": {"label": label}} for e, label in zip(("S", "E"), ("end_a", "end_b"))])
        return Path(result["path"])
    return build


@pytest.mark.parametrize("joint", ["top_flange", "web"])
@pytest.mark.parametrize("end,x,p2_y,p2_z", [("start", .15, .006, .003), ("goal", 0, .008, .004)])
def test_pass_targets_use_the_selected_teaching_and_seam_end(scan, joint, end, x, p2_y, p2_z, monkeypatch):
    from construct_robot.application import hbeam_p1_root

    def corners(_result, _measured, angles, direction, wire, *, waits):
        assert direction["travel"] == "E->S"
        assert waits["start"][:3, 3] == pytest.approx([0, 0, .008])
        assert waits["goal"][:3, 3] == pytest.approx([0, 0, .01])
        targets = {}
        for name, station in (("start", .15), ("goal", 0)):
            point = np.array([station, 0, 0])
            pose = np.eye(4)
            pose[:3, :3] = angles[name]
            pose[:3, 3] = point + [0, .001, .002] - pose[:3, :3] @ wire
            targets[name] = {"poses": [(pose, 0.0)], "point": point}
        return targets

    monkeypatch.setattr(hbeam_p1_root, "corner_targets", corners)
    result = scan(joint)
    for number, y, z in ((1, 0, 0), (2, p2_y, p2_z)):
        inp, path = arrival.pass_arrival_inputs(result, end, number)
        assert path == result.parent / "gui_correction.json"
        # The laboratory programme points downward; both selected pass teachings point upward.
        assert inp["T_tcp"][:3, :3] == pytest.approx(np.eye(3))
        assert inp["design_point_m"] == pytest.approx([x, y, z])
        exact_root = joint == "top_flange" and number == 1
        if exact_root:
            assert inp["T_tcp"][:3, 3] == pytest.approx([x, .001, .002 - .018])
            assert inp["wire_end_m"] == pytest.approx([x, .001, .002])
        else:
            assert inp["T_tcp"][:3, 3] == pytest.approx([x, y, z - .018])
        assert inp["arrival"]["wire_touches_the_point"] is exact_root
        assert inp["weld_direction"]["travel"] == "E->S"


def test_post_p1_p2_arrival_uses_the_report_exactly_once(scan):
    baseline = scan("web")
    result = scan("web", run="post", baseline=baseline)
    inp, correction = arrival.pass_arrival_inputs(result, "goal", 2)
    assert correction == baseline.parent / "gui_correction.json"
    assert inp["T_tcp"][:3, 3] == pytest.approx([.010, .009, .112])
    assert inp["arrival"]["source"]["path"].endswith("ends/p2_correction.json")
    with pytest.raises(ValueError, match="3G P2"):
        arrival.pass_arrival_inputs(result, "goal", 1)


def test_post_p1_p2_arrival_uses_frozen_correction_after_new_fit(scan):
    baseline = scan("web")
    result = scan("web", run="post", baseline=baseline)
    original = baseline.with_name("gui_correction.json")
    frozen = file(result.parent / "rescan_reference/touch_correction.json", original.read_text())
    correction_path = result.parent / "ends/p2_correction.json"
    p2 = arrival.read_report(correction_path)
    p2["touch_correction"] = source_record(frozen)
    result_doc = arrival.read_report(result)
    result_doc["p2_correction"] = report(correction_path, **p2)
    report(result, **result_doc)
    original.write_text("{}")

    inp, chosen = arrival.pass_arrival_inputs(result, "goal", 2)
    assert chosen == frozen
    assert inp["T_tcp"][:3, 3] == pytest.approx([.010, .009, .112])


def test_arrival_refuses_changed_touch_records(scan):
    result = scan("top_flange")
    (result.parent / "gui_touches.yaml").write_text("changed after correction")
    with pytest.raises(ValueError, match="두 끝점"):
        arrival.pass_arrival_inputs(result, "start", 1)


def test_one_end_programme_uses_touch_candidate_geometry_without_mutating_original(monkeypatch, tmp_path):
    delivery = pytest.importorskip("scan_l0.kiro_joint_delivery")
    export = Mock(return_value={"passes": ["root"]})
    monkeypatch.setattr(delivery, "export_estimate", export)
    candidate = {"status": "SENSING_INCOMPLETE", "touch_ready": True, "task_ends": {
        "S": {"point_base_mm": [5, 0, 290]}, "E": {"point_base_mm": [5, 0, 0]}}}
    section = {"endpoints_ready": False, "ends": {"S": {"observed": False}, "E": {"observed": True}}}
    assert arrival.estimated_pass(candidate, section, {}, tmp_path) == {"passes": ["root"]}
    passed, _, destination = export.call_args.args
    assert passed["ends"]["S"] == {"point_m": [.005, 0., .29], "observed": False}
    assert not section["endpoints_ready"] and "point_m" not in section["ends"]["S"]
    assert destination == tmp_path / "ends"


def test_gui_dispatches_a_supervised_pass_approach():
    result = Mock()
    result.parent = Path("/scan/web/runs/post")
    panel = SimpleNamespace(command=None, result=result, arrival=None, p1_rescan=True, p2_report={"available": True},
                            approach_target=SimpleNamespace(get=lambda: "P2"), node_name=SimpleNamespace(get=lambda: "goal"),
                            stop_short=SimpleNamespace(get=lambda: "20"), files=SimpleNamespace(reference="ref.yaml"),
                            _start=Mock())
    HBeamSensingPanel._arrive(panel, False)
    args = panel._start.call_args.args
    assert args[:7] == ("arrive", "--result", result, "--node", "goal", "--weld-pass", 2)
    assert panel._start.call_args.kwargs == {"execute": False}
