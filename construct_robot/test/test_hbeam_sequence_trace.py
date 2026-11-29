from types import SimpleNamespace

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Pose
import numpy as np

from construct_robot.application import hbeam_sequence_trace as trace
from construct_robot.application.hongik_hbeam_runtime import HongikHBeamRuntime
from construct_robot.nodes.hbeam_scan_result_viz import sequence_trace_markers

WIRE = (0., 0., .02)
PREDICTED = {"start": [.130, -2.012, 1.063], "goal": [.135, -1.812, 1.071]}


def _nominal():
    pose = Pose()
    pose.orientation.w = 1.
    return pose


def _weld(samples=()):
    start_tcp = np.asarray(PREDICTED["start"]) - WIRE
    rows = [{"weld_scenario_stage": "start_safe"},
            {"weld_scenario_stage": "start_contact", "start_touch_nominal": _nominal(),
             "start_touch_result": {"delta_world_m": [0., 0., -.0015],
                                    "touch_tcp_world_m": (start_tcp + [0., 0., -.0015]).tolist()}}]
    return trace.weld_layer(rows, list(samples), WIRE, PREDICTED, fake_arc=True, result="ok")


def test_weld_layer_keeps_contact_touch_shift_and_actual_ends():
    samples = [((.1, -2. + .001 * i, 1.08), (0., 0., 0., 1.)) for i in range(1001)]
    layer = _weld(samples)
    assert np.allclose(layer["contact"], np.asarray(PREDICTED["start"]) + [0., 0., -.0015])
    assert np.allclose(layer["registered"]["goal"], np.asarray(PREDICTED["goal"]) + [0., 0., -.0015])
    assert layer["delta_mm"] == [0., 0., -1.5]
    assert len(layer["path"]) <= trace.MAX_PATH_POINTS + 1
    assert np.allclose(layer["path"][0], [.1, -2., 1.1]) and np.allclose(layer["path"][-1], [.1, -1., 1.1])


def test_weld_layer_without_touch_or_samples_has_only_the_result():
    layer = trace.weld_layer([{"weld_scenario_stage": "start_contact"}], [], WIRE, PREDICTED, fake_arc=False,
                             result="failed: STOP")
    assert set(layer) == {"time", "fake_arc", "result"} and layer["result"] == "failed: STOP"


def test_new_scan_replaces_the_pass_entry_and_weld_is_added(tmp_path):
    trace.record_scan(tmp_path, "1G", 1, {"capture": "a", "predicted": PREDICTED})
    trace.record_weld(tmp_path, "1G", 1, _weld())
    assert set(trace.load(tmp_path)["positions"]["1G"]["1"]) == {"scan", "weld"}
    trace.record_scan(tmp_path, "1G", 1, {"capture": "b", "predicted": PREDICTED})
    entry = trace.load(tmp_path)["positions"]["1G"]["1"]
    assert set(entry) == {"scan"} and trace.scan_entry(tmp_path, "1G", 1)["capture"] == "b"


def test_markers_show_every_layer_with_distances_to_the_prediction():
    sections = np.zeros((3, 4, 3)) + np.arange(3)[:, None, None] * [0., .1, 0.] + np.arange(4)[None, :, None] * .005
    doc = {"positions": {"1G": {"1": {
        "scan": {"predicted": PREDICTED, "taught": PREDICTED, "touches": PREDICTED,
                 "estimated_sections": sections.tolist(), "registered_sections": (sections + .01).tolist()},
        "weld": _weld([((.130, -2.012, 1.043), (0., 0., 0., 1.)), ((.135, -1.812, 1.051), (0., 0., 0., 1.))]),
    }}}}
    markers = sequence_trace_markers(doc, Time()).markers
    namespaces = {marker.ns for marker in markers[1:]}
    assert namespaces == {f"1G P1 {name}" for name in (
        "groove estimated", "groove registered", "corner touch", "taught", "predicted", "start contact",
        "touch shifted", "actual path")}
    assert len({(marker.ns, marker.id) for marker in markers[1:]}) == len(markers) - 1
    texts = {marker.text for marker in markers if marker.text}
    assert "1G P1 START CONTACT (1.5 mm)" in texts and "1G P1 GOAL ACTUAL (0.0 mm)" in texts
    groove = next(marker for marker in markers if marker.ns == "1G P1 groove estimated")
    assert len(groove.points) == 2 * (2 * 3 + 4 * 2)


def test_runtime_keeps_weld_tcp_samples_only_during_a_feedback_session():
    recorded = []
    runtime = SimpleNamespace(feedback=SimpleNamespace(record_tcp_sample=lambda pose, **_: recorded.append(pose)),
                              active_weld_feedback_session=None, actual_tcp=[])
    pose = _nominal()
    HongikHBeamRuntime.record_weld_tcp_sample(runtime, pose, phase="ACTUAL_TF")
    runtime.active_weld_feedback_session = {}
    for _ in range(2):
        HongikHBeamRuntime.record_weld_tcp_sample(runtime, pose, phase="ACTUAL_TF")
    assert len(recorded) == 3 and runtime.actual_tcp == [((0., 0., 0.), (0., 0., 0., 1.))]


def test_refused_plan_shows_the_states_and_its_reason():
    states = {name: dict(group="right_manipulator", position_m=[.1 * i, 0., 1.], orientation_xyzw=[0., 0., 0., 1.])
              for i, name in enumerate(trace.PLAN_LABELS)}
    layer = trace.plan_layer(None, states, WIRE, source="target states", error="blocked",
                             obstacles=[[0., 0., 0.], [0., 0., .1]])
    assert [node["label"] for node in layer["nodes"]] == list(trace.PLAN_LABELS.values())
    assert len(layer["joint_links"]) == len(states) - 1 and not layer["lines"]
    doc = {"positions": {"1G": {"1": {"plan": layer}}}}
    markers = sequence_trace_markers(doc, Time()).markers
    texts = [marker.text for marker in markers if marker.text]
    assert "1G P1 NOT BUILT: target states" in texts and "1G P1 FINISH (states)" in texts
    assert any(marker.ns == "1G P1 plan obstacles" for marker in markers)


def test_missing_corner_touch_uses_a_stable_scan_only_fit(tmp_path, monkeypatch):
    import pytest
    from construct_robot.application import hongik_hbeam_development as dev
    from construct_robot.application import hongik_hbeam_program as program
    from construct_robot.application.hbeam_sensing import HBeamFiles

    setup = program.load_program()
    wire = np.asarray(setup["wire_tcp_m"])
    files = HBeamFiles(tmp_path, "web")
    files.work.mkdir(parents=True)
    reference = SimpleNamespace(sources=[{"path": "ref", "sha256": "0"}])
    monkeypatch.setattr(dev, "touch_state", lambda *_: (reference, {"ends": {}}))
    calls = []
    monkeypatch.setattr(dev, "_fit_pass", lambda *args: calls.append(args[-1]) or {"base_from_scan": np.eye(4).tolist()})
    assert dev.registration_note(files, setup, 1, wire) == "3G P1 모서리 터치 보정 없음 · 스캔값 그대로 목표 계산"
    _, fit = dev.require_fit(files, setup, 1, wire)
    assert fit == {"base_from_scan": np.eye(4).tolist()} and calls == [None]
    path = dev._calibration_file(files, setup, 1, wire)
    saved = path.read_bytes()
    dev.require_fit(files, setup, 1, wire)
    assert path.name == "scan_only_fit_p1.json" and path.read_bytes() == saved and calls == [None]
    doc = dev.read_report(path)
    assert doc["registration"] == "scan_only" and doc["ends"] == {}
    assert doc["root_posture"] == dev._config(files, setup, 1)["source"]
    with pytest.raises(KeyError):
        doc["fit"]["metrics"]


def test_accepted_target_contacts_are_reported():
    from construct_robot.application.hongik_hbeam_root_approach import accepted_contacts_note, require_routes

    routes = {"start": {"accepted_contacts": [{"tool_link": "bracket", "piece": "COLUMN_flange"}]}, "goal": {}}
    assert require_routes({"routes": routes}) is routes
    assert accepted_contacts_note({"routes": routes}).endswith("START bracket / COLUMN_flange")
    assert accepted_contacts_note({"routes": {"start": {}, "goal": {}}}) == ""


def test_fixture_clearance_can_ignore_accepted_pieces():
    from itertools import product
    import pytest
    from construct_robot.application.hongik_hbeam_root_approach import FixtureClearance

    pytest.importorskip("scan_l0.capture_standoff")
    box = np.asarray(list(product((-.001, .001), repeat=3)))
    test = FixtureClearance([("bracket", False, box)], [("column", box), ("plate", box + [.010, 0., 0.])])
    assert test.segment(np.eye(4), np.eye(4))[2] == "column"
    gap, _link, piece = test.segment(np.eye(4), np.eye(4), ignore=frozenset({"column"}))
    assert piece == "plate" and gap == pytest.approx(.008)


def test_scan_view_reads_the_capture_plan_without_lab_hbeam_touch(tmp_path):
    import json
    from construct_robot.application import hongik_hbeam_development as dev

    plan = dict(arm_configuration=dict(chosen="w2neg", tool_yaw_along_SE=1), incidence_across_deg=23.8,
                view_pitch=dict(chosen_deg=-5.), capture_standoff=dict(chosen_m=.38))
    (tmp_path / "run_log.json").write_text(json.dumps(dict(plan=plan)))
    (tmp_path / "capture.json").write_text(json.dumps(dict(out_dir=str(tmp_path))))
    (tmp_path / "LAB_HBEAM_RESULT.json").write_text(json.dumps(dict(run_dir=str(tmp_path))))
    assert dev._fixed_1g_view(tmp_path / "LAB_HBEAM_RESULT.json") == dict(
        arm_configuration="w2neg", tool_yaw_along_SE=1, standoff_mm=380., pitch_deg=-5.,
        incidence_across_deg=23.8, incidence_tilt_deg=0.)


def test_launch_takes_the_connection_tab_wire_unless_the_environment_sets_one(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "weld_gui_launch_wire", Path(__file__).parents[1] / "launch/weld_action_gui.launch.py")
    gui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gui)
    offset = tmp_path / "wire_tip_offset.yaml"
    offset.write_text("stickout_mm: 23.0\n")
    monkeypatch.delenv("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", raising=False)
    assert gui._development_wire_stickout_mm(offset) == "23"
    assert gui._development_wire_stickout_mm(tmp_path / "missing.yaml") is None
    offset.write_text("stickout_mm: 60\n")
    assert gui._development_wire_stickout_mm(offset) is None
    monkeypatch.setenv("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", "18")
    assert gui._development_wire_stickout_mm(offset) is None


def test_programme_wire_follows_the_connection_tab(tmp_path):
    from construct_robot.application import hongik_hbeam_program as program

    offset = tmp_path / "wire_tip_offset.yaml"
    offset.write_text("stickout_mm: 23.0\n")
    assert program.load_program(stickout_path=offset)["wire_tcp_m"] == [0., 0., .023]


def test_weld_truth_records_the_tip_bias_against_the_unbiased_target(tmp_path, monkeypatch):
    import pytest
    from construct_robot.application import hongik_hbeam_development as dev
    from construct_robot.application import hongik_hbeam_program as program
    from construct_robot.application.hbeam_pass_arrival import NODES
    from construct_robot.application.hbeam_sensing import HBeamFiles, write_report

    setup = program.load_program()
    wire = np.asarray(setup["wire_tcp_m"])
    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir(parents=True)
    states = dev._config(files, setup, 1)["states"]
    target_path = tmp_path / "target.json"
    write_report(target_path, {})
    applied = [.001, 0., 0.]
    target = dict(states=states, capture={"path": "c", "sha256": "0"}, tip_bias=dict(world_m=applied))
    monkeypatch.setattr(dev, "load_target", lambda *_args, **_kw: (target_path, target))
    anchors = []
    monkeypatch.setattr(dev, "_truth_anchor", lambda _f, _s, _n, doc, capture: anchors.append(
        (sorted(doc["ends"]), capture)) or {"rule": dev.ANCHOR_RULE})
    measured = dict(states[NODES["start"]], position_m=list(np.add(states[NODES["start"]]["position_m"], [.002, -.003, .004])))
    assert dev.weld_tip_bias(files, setup, 1, wire)[1] is None
    bias, deltas = dev.record_weld_truth(files, setup, 1, "start", measured, wire)
    # the delta is taken against the target without the bias it already carries
    np.testing.assert_allclose(bias, [.003, -.003, .004], atol=1e-12)
    np.testing.assert_allclose(deltas["start"], [3., -3., 4.], atol=1e-9)
    found, record = dev.weld_tip_bias(files, setup, 1, wire)
    np.testing.assert_allclose(found, bias) and None
    assert record["path"].endswith("weld_truth_p1.json")
    assert anchors == [(["start"], target["capture"])]          # the 1G anchor is rebuilt on this scan
    tilted = dict(measured, orientation_xyzw=[0., 0., 0., 1.])
    with pytest.raises(ValueError, match="토치 각도"):
        dev.record_weld_truth(files, setup, 1, "goal", tilted, wire)


def test_weld_truth_of_another_wire_rebases_on_the_next_target(tmp_path):
    from construct_robot.application import hongik_hbeam_development as dev
    from construct_robot.application import hongik_hbeam_program as program
    from construct_robot.application.hbeam_pass_arrival import NODES, tcp
    from construct_robot.application.hbeam_sensing import HBeamFiles, write_report

    setup = program.load_program()
    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir(parents=True)
    states = dev._config(files, setup, 1)["states"]
    measured = states[NODES["start"]]
    write_report(dev.weld_truth_file(files, 1), dict(
        schema=dev.WELD_TRUTH_SCHEMA, posture=dev._config(files, setup, 1)["source"], wire_tcp_m=[0., 0., .02],
        ends={"start": dict(measured=measured, delta_m=[.001, 0., 0.])}, bias_world_m=[.001, 0., 0.]))
    wire23 = np.array([0., 0., .023])
    assert dev.weld_tip_bias(files, setup, 1, wire23)[1] is None          # no target to re-base on yet
    unbiased = {name: dict(state) for name, state in states.items()}
    unbiased[NODES["start"]] = dict(measured, position_m=list(np.add(measured["position_m"], [0., .002, 0.])))
    bias, record = dev.weld_tip_bias(files, setup, 1, wire23, unbiased_states=unbiased)
    np.testing.assert_allclose(bias, [0., -.002, 0.], atol=1e-12)
    doc = dev.read_report(dev.weld_truth_file(files, 1))
    assert doc["wire_tcp_m"] == wire23.tolist() and doc["rebased"]["from_wire_tcp_m"] == [0., 0., .02]
    pose = tcp(measured)
    np.testing.assert_allclose(doc["ends"]["start"]["measured_tip_m"], pose[:3, 3] + pose[:3, :3] @ wire23)
    np.testing.assert_allclose(dev.weld_tip_bias(files, setup, 1, wire23)[0], bias)     # stays once re-based


def test_weld_end_offset_is_stored_per_end_and_bounded(tmp_path):
    import pytest
    from construct_robot.application import hongik_hbeam_development as dev
    from construct_robot.application.hbeam_sensing import HBeamFiles

    files = HBeamFiles(tmp_path, "top_flange")
    files.work.mkdir(parents=True)
    assert dev.weld_end_offsets(files, 1) == ({}, None)
    dev.set_weld_end_offset(files, 1, "goal", [.002, 0., 0.])
    offsets, record = dev.weld_end_offsets(files, 1)
    assert offsets == {"goal": [.002, 0., 0.]} and record["path"].endswith("weld_end_offset_p1.json")
    with pytest.raises(ValueError):
        dev.set_weld_end_offset(files, 1, "goal", [.02, 0., 0.])
    with pytest.raises(ValueError):
        dev.set_weld_end_offset(files, 1, "middle", [0., 0., 0.])


def _synthetic_groove(shift_w=0., shift_n=0.):
    """Sections of a 1G groove: top face n 10 (w < 0), bevel to the root (5.7, 0), floor to the wall at w 11."""
    rng = np.random.default_rng(1)
    rows = []
    for u in np.arange(0., 200.5, .25):
        w = np.r_[np.linspace(-40., 0., 160), np.linspace(0., 5.7, 40), np.linspace(5.7, 11., 30)]
        n = np.r_[np.full(160, 10.), np.linspace(10., 0., 40), np.zeros(30)]
        wall_n = np.linspace(0., 50., 100)
        w, n = np.r_[w, np.full(100, 11.)], np.r_[n, wall_n]
        rows.append(np.c_[np.full(len(w), u), w + shift_w, n + shift_n + rng.normal(0., .02, len(w))])
    return np.concatenate(rows)


def test_raw_groove_sections_find_the_lip_and_root_and_their_move():
    from construct_robot.application import hbeam_raw_groove as raw

    corner, root = raw.section(_synthetic_groove(), 100.)
    np.testing.assert_allclose(corner, [0., 10.], atol=.3)
    np.testing.assert_allclose(root, [5.7, 0.], atol=.3)
    before, after = raw.groove_ends(_synthetic_groove()), raw.groove_ends(_synthetic_groove(2., -.5))
    for end in ("S", "E"):
        np.testing.assert_allclose(after[end][1] - before[end][1], [2., -.5], atol=.3)


def test_raw_registration_puts_the_estimated_groove_on_the_raw_one(tmp_path, monkeypatch):
    import json
    from construct_robot.application import hbeam_raw_groove as raw

    ends = tmp_path / "ends"
    ends.mkdir()
    frame = dict(S_mm=[100., 200., 300.], u=[0., 1., 0.], w=[1., 0., 0.], n=[0., 0., 1.])
    (ends / "end_estimate.json").write_text(json.dumps(dict(seam_frame=frame)))
    origin = np.array([.1, .2, .3])
    along = np.linspace(0., .2, 17)
    # the estimator's groove sits 9 mm toward -w of the raw one and 1 mm high
    est = lambda w_mm, n_mm: origin + np.c_[np.full(17, (w_mm - 9.) * .001), along, np.full(17, (n_mm + 1.) * .001)]
    np.savez(ends / "sections.npz", groove_top_m=est(0., 10.), bevel_root_m=est(5.7, 0.))
    monkeypatch.setattr(raw, "capture_points", lambda _path, _frame: _synthetic_groove())
    result = tmp_path / "LAB_HBEAM_RESULT.json"
    doc = raw.registration(result)
    transform = np.asarray(doc["base_from_scan"])
    np.testing.assert_allclose(transform[:3, 3], [.009, 0., -.001], atol=4e-4)
    np.testing.assert_allclose(transform[:3, :3], np.eye(3), atol=5e-3)
    assert max(doc["residual_mm"]) < .5 and abs(doc["seam_direction_S_to_E_base"][1]) > .999
    assert raw.registration(result) == json.loads((ends / "raw_registration.json").read_text())      # cached


def _raw_doc():
    land = dict(lip=[0., 0., .010], root=[.0057, 0., 0.], wall_corner=[.011, 0., 0.], floor_centre=[.00835, 0., 0.],
                rule_1g_p1=[.007025, 0., 0.])
    raw = dict(ends={"E": dict(landmarks=land, points=[[0., 0., 0.], [.001, 0., 0.]])},
               axes=dict(w=[1., 0., 0.], n=[0., 0., 1.]), end_of={"start": "E"})
    return {"positions": {"1G": {"1": {"scan": {"raw": raw, "predicted": {"start": [.007025, 0., .001]}}}}}}


def test_live_tip_reports_across_and_up_to_the_target_and_landmarks():
    from construct_robot.nodes.hbeam_scan_result_viz import live_tip_markers

    doc = _raw_doc()
    markers = live_tip_markers(np.array([.004, 0., .003]), doc, Time()).markers
    text = next(marker.text for marker in markers if marker.type == markers[0].TEXT_VIEW_FACING)
    assert text.startswith("1G P1 TIP-TARGET 3.6 mm (across -3.0, up +2.0)")
    assert "ROOT 3.4 (across -1.7, up +3.0)" in text and "WALL CORNER" in text
    assert markers[0].color.r == 1.                       # more than 1 mm off: red
    near = live_tip_markers(np.array([.007, 0., .0012]), doc, Time()).markers
    assert near[0].color.g == 1.
    far = live_tip_markers(np.array([1., 1., 1.]), doc, Time()).markers
    assert "no scanned groove" in far[1].text


def test_raw_layer_markers_flag_a_target_off_the_rule():
    doc = _raw_doc()
    doc["positions"]["1G"]["1"]["scan"]["predicted"] = {"start": [.003, 0., .003]}
    markers = sequence_trace_markers(doc, Time()).markers
    texts = [marker.text for marker in markers if marker.text]
    assert any(text.startswith("1G P1 START TARGET-RULE 5.0 mm (across -4.0, up +3.0)") for text in texts)
    assert {"1G P1 raw section", "1G P1 raw landmarks", "1G P1 target vs rule"} <= {marker.ns for marker in markers}


def test_touch_history_keeps_the_start_contact_deltas(tmp_path):
    for delta in ([0., 0., -.5], [0., 0., -1.5]):
        doc = trace.record_weld(tmp_path, "1G", 1, dict(time="t", fake_arc=True, result="ok", delta_mm=delta))
    assert [row["delta_mm"] for row in doc["touch_history"]] == [[0., 0., -.5], [0., 0., -1.5]]
    assert trace.touch_summary(doc, "1G", 1).startswith("1G P1 START 터치 차이 1.5 mm · 최근 2회 평균 1.0 mm")
    assert trace.touch_summary(doc, "3G", 1) == ""


def test_programme_cleaner_follows_hbeam_cleaner_teaching():
    """A re-taught H-beam cleaner (Torch Cleaner tab, HBEAM) applies on the next run, not the import's frozen poses."""
    from construct_robot.application import hongik_hbeam_program as program
    from construct_robot.io.teaching_yaml import load_initial_state_yaml

    setup = program.load_program()
    taught = list(load_initial_state_yaml(program.cleaner_folder() / "clear1_3.yaml")[2])
    assert taught in [list(row["positions"]) for row in setup["cleaner"] if row["type"] == "named_pose"]
    assert setup["cleaner_source"]["path"].endswith("torch_cleaner_teaching_hbeam/sequence.yaml")
