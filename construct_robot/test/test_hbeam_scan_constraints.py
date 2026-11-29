import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


PROJECT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("hbeam_pipeline", PROJECT / "tools/hbeam_pipeline.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


def test_site_uses_the_same_tool_order_for_scan_transit_and_preview(tmp_path):
    platform_file = tmp_path / "platform.yaml"
    params = {"kiro": {"robot_constraints": "kiro/site/robot_constraints.yaml", "tcp_frame": "torch_tcp"}}
    platform = {"/**": {"ros__parameters": params}}
    pipeline.write_yaml(platform_file, platform)

    scan_file = pipeline.scan_platform_config(platform_file)

    assert pipeline.read_yaml(platform_file) == platform
    assert scan_file.parent == platform_file.parent
    params["kiro"]["robot_constraints"] = str(pipeline.SCAN_CONSTRAINTS)
    assert pipeline.read_yaml(scan_file) == platform
    rows = pipeline.read_yaml(pipeline.SCAN_CONSTRAINTS)["constraints"]
    scanner_order, = (row for row in rows if row["active"])
    assert scanner_order["kind"] == "tool_order_along_gravity"
    assert scanner_order["above_frame"] == "laser_link"
    assert scanner_order["below_frame"] == "torch_tcp"
    assert set(scanner_order["applies_to"]) == {"scan", "transit", "dry_run"}


@pytest.mark.parametrize("joint", ("top_flange", "web"))
def test_hbeam_scan_job_uses_the_launch_stickout(tmp_path, monkeypatch, joint):
    lab = pytest.importorskip("hongik_scan_ros.lab_hbeam")
    geometry = pytest.importorskip("scan_core.wire_geometry")
    monkeypatch.setenv("CONSTRUCT_HBEAM_WIRE_STICKOUT_MM", "20")
    tcp = "torch_tcp"
    wire = dict(format_version=1, frame=tcp, tip_tcp_m=[0., 0., .018], wire_direction_tcp=[0., 0., 1.],
                stickout_mm_at_calibration=18., stickout_mm=18.)
    wire_file = tmp_path / "wire.yaml"
    pipeline.write_yaml(wire_file, wire)
    basis = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]
    start = dict(R_tool_world=basis, tip_mm=[0., 0., 28.], tcp_mm=[0., 0., 10.])
    end = dict(R_tool_world=basis, tip_mm=[0., 200., 28.], tcp_mm=[0., 200., 10.])
    source = tmp_path / "programme.json"
    document = dict(seam_frame=dict(rows_world=basis), passes=[dict(start=start, goal=end)])
    source.write_text(json.dumps(document))
    platform = tmp_path / "platform.yaml"
    params = dict(kiro=dict(tcp_frame=tcp, programme=dict(wire_tip_offset=wire_file.name, by_joint={joint: source.name})))
    pipeline.write_yaml(platform, {"/**": {"ros__parameters": params}})
    args = SimpleNamespace(platform_config=str(platform), out_root=str(tmp_path / "runs"), joint=joint)

    selected = pipeline.scan_run_platform(lab, args, use_launch_stickout=True)
    programme = pipeline.read_yaml(selected)["/**"]["ros__parameters"]["kiro"]["programme"]
    configured_wire = Path(programme["wire_tip_offset"])
    saved = pipeline.read_yaml(configured_wire)
    measured = geometry.from_wire_record(saved, tcp, path=configured_wire)
    assert measured.tip_mm.tolist() == [0., 0., 20.]
    assert saved["stickout_mm_at_calibration"] == 18.
    adjusted = json.loads(Path(programme["by_joint"][joint]).read_text())
    assert adjusted["passes"][0]["goal"]["tip_mm"] == end["tip_mm"]
    assert adjusted["passes"][0]["goal"]["tcp_mm"] == [0., 200., 8.]
    assert pipeline.read_yaml(wire_file) == wire
    assert json.loads(source.read_text()) == document
    explicit = pipeline.scan_run_platform(lab, args, use_launch_stickout=False)
    assert pipeline.read_yaml(explicit)["/**"]["ros__parameters"]["kiro"]["programme"]["wire_tip_offset"] == wire_file.name


def test_real_capture_refuses_a_joint_outside_the_declared_placement_uncertainty():
    placement = {"lab_teach_placement": {"warnings": ["WARNING: another profile warning"]}}
    pipeline.check_scan_placement(placement)

    placement["lab_teach_placement"]["warnings"].append(
        "WARNING: the taught joint line lies [-88.2, -7.8] mm (across, normal) from the DECLARED "
        "placement's - beyond 3 x the declared translation sigma (16 mm): check the placement declaration (or the joint taught)"
    )
    with pytest.raises(ValueError, match="실기 수집을 중단"):
        pipeline.check_scan_placement(placement)


def test_scan_standoff_uses_joint_settings_and_allows_an_explicit_override(tmp_path):
    placement = tmp_path / "global_input_web.json"
    limits = (233.1, 544.0)
    assert pipeline.scan_standoff_mm(None, placement, limits) is None
    pipeline.write_yaml(tmp_path / "scan_settings.yaml", {"standoff_mm": 490})
    assert pipeline.scan_standoff_mm(None, placement, limits) == 490.0
    assert pipeline.scan_standoff_mm(500, placement, limits) == 500.0
    with pytest.raises(ValueError, match="sensor range"):
        pipeline.scan_standoff_mm(float("nan"), placement, limits)


def test_target_calculation_processes_a_raw_scan_before_writing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from construct_robot.application import hbeam_scan_weld as weld

    run = tmp_path / "top_flange/runs/live"
    run.mkdir(parents=True)
    result = run / "LAB_HBEAM_RESULT.json"
    result.write_text(json.dumps({"run_dir": str(run), "joint": "top_flange", "capture": {"status": "OK"}}))
    steps = []
    monkeypatch.setenv("R5_PYTHON", "/test/python")
    monkeypatch.setattr(weld, "check_scan_inputs", lambda *args: None)
    monkeypatch.setattr(weld, "invalidate_target", lambda *args: None)
    monkeypatch.setattr(pipeline, "estimate_with_weld_comparison",
                        lambda lab, args: steps.append(("estimate", args[0])) or 0)
    monkeypatch.setattr(weld, "write_targets", lambda files, path, number: (
        steps.append(("targets", number)) or path, {"wire_tcp_m": [0, 0, .020]}))
    lab = SimpleNamespace(JOINT_POSITION={"top_flange": 1},
                          build_parser=lambda: SimpleNamespace(parse_args=lambda args: args))
    args = ["--session", str(tmp_path), "--joint", "top_flange", "--pass-index", "1", "--result", str(result)]
    assert pipeline.scan_weld_step("weld-targets", args, lab, None, None, tmp_path) == 0
    assert steps == [("estimate", "estimate"), ("targets", 1)]


def test_top_flange_design_changes_only_the_1g_plate_and_its_section(tmp_path):
    overlay = json.loads(pipeline.TOP_FLANGE_GEOMETRY.read_text())
    backing = {"id": "backing", "vertices_m": [[0.0, 0.0, 1.003], [0.0, 0.0, 0.993]]}
    source_model = {
        "id": overlay["base_model"],
        "source": {},
        "joints": {
            "top_flange": {"groove": {"thickness_mm": 13.0, "backing_thickness_mm": 10.0, "hi_lo_mm": 500.0},
                           "root_line_m": [[0.21, 0.3, 1.003], [0.21, 0.5, 1.003]],
                           "section_centroid_offset_m": [0.0, 0.0, 0.007]},
            "web": {"groove": {"thickness_mm": 8.0}},
        },
        "pieces": [{"id": name, "vertices_m": [[0.22, 0.3, 1.016]]} for name in overlay["vertices_m"]] + [backing],
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps(source_model))
    adapted = pipeline.top_flange_design(path, tmp_path)
    model = json.loads(adapted.read_text())

    top = model["joints"]["top_flange"]
    assert top["groove"] == {"thickness_mm": 10.0, "backing_thickness_mm": 10.0, "hi_lo_mm": 503.0}
    assert top["root_line_m"] == source_model["joints"]["top_flange"]["root_line_m"]
    assert top["section_centroid_offset_m"] == overlay["section_centroid_offset_m"]
    assert model["joints"]["web"] == source_model["joints"]["web"]
    for piece in model["pieces"][:-1]:
        heights = [v[2] for v in piece["vertices_m"]]
        assert (min(heights), max(heights)) == (1.003, 1.013)
    assert model["pieces"][-1] == backing
    assert json.loads(path.read_text()) == source_model
    assert pipeline.top_flange_design(path, tmp_path) == adapted
    assert pipeline.top_flange_design(adapted, tmp_path) == adapted


@pytest.mark.parametrize(("allowed_links", "expected_ok", "recorded"), [
    ((), True, ()),
    ((4,), True, (4,)),
    ((4, 5), True, (4, 5)),
    ((3, 4, 5), False, (4, 5)),
    (None, False, ()),
])
def test_scan_follows_moveit_exceptions_for_the_two_cable_pairs(tmp_path, allowed_links, expected_ok, recorded):
    check = pytest.importorskip("hongik_scan_ros.kiro_cable_collision").check
    wrists = [f"right_manipulator_link{i}" for i in (3, 4, 5)]
    cable = {"link": "hongik_torch_cable", "checked_against": wrists}
    platform_file = tmp_path / "platform.yaml"
    pipeline.write_yaml(platform_file, {"kiro": {"cable_collision": cable}})
    scan_file = pipeline.scan_platform_config(platform_file)
    assert pipeline.read_yaml(platform_file)["kiro"]["cable_collision"] == cable
    scan_spec = pipeline.read_yaml(scan_file)["kiro"]["cable_collision"]
    assert scan_spec["follow_moveit_for"] == wrists[1:]

    robot = '<robot name="wrist">' + "".join(f'<link name="{wrist}"/>' for wrist in wrists)
    robot += ('<link name="hongik_torch_cable"><collision><geometry>'
              '<cylinder radius="0.02" length="0.2"/></geometry></collision></link>')
    for index, (parent, child) in enumerate(zip(wrists, [*wrists[1:], cable["link"]])):
        robot += (f'<joint name="j{index}" type="continuous"><parent link="{parent}"/>'
                  f'<child link="{child}"/></joint>')
    robot += '</robot>'

    def acm_allowed(_cable, link):
        if allowed_links is None:
            raise RuntimeError("MoveIt did not return an ACM")
        return link in [f"right_manipulator_link{i}" for i in allowed_links]

    report = check(robot, scan_spec, acm_allowed)
    assert report["ok"] is expected_ok
    assert [pair["pair"][1] for pair in report["pairs"] if pair.get("moveit_exception")] == [
        f"right_manipulator_link{i}" for i in recorded
    ]
    if allowed_links:
        assert not check(robot, cable, acm_allowed)["ok"]   # upstream policy without H-beam opt-in
