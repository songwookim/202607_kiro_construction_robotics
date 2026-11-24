from itertools import product
import json
from types import SimpleNamespace

import numpy as np
import pytest

from construct_robot.application.hbeam_scan_fixture import (
    POCKET_ID, column_recess_vertices, exclude_keepout_from_optics, exclude_magnet_returns,
)


def model():
    bounds = {
        "COLUMN_725_flange_lo": ((.820, .830), (.300, .500), (0., 1.)),
        "COLUMN_725_flange_hi": ((1., 1.010), (.300, .500), (0., 1.)),
        "COLUMN_725_web": ((.830, 1.), (.396, .404), (0., 1.)),
    }
    return {
        "pieces": [{"id": name, "vertices_m": list(product(*axes))} for name, axes in bounds.items()],
        "fabrication_tolerance": {"value_m": .001},
    }


def test_scan_collision_box_contains_the_recess_at_both_placements():
    measured = np.eye(4)
    measured[:3, 3] = [.01, -.004, .005]
    vertices = np.array(column_recess_vertices(model(), measured, np.eye(4)))
    assert len(vertices) == 8
    np.testing.assert_allclose(vertices.min(axis=0), [.830, .296, 0.])
    np.testing.assert_allclose(vertices.max(axis=0), [1.010, .396, 1.005])


def test_magnet_filter_preserves_the_groove_and_follows_the_measured_depth():
    optical = np.eye(4)
    optical[:3, :3] = [[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]]
    optical[:3, 3] = [.8, 0., .5]
    teach = {side: {"teach_point": {"T_base_opt": optical}} for side in ("start", "end")}
    x = np.array([[10., 19., 36., 50., 65., 94.]])
    profiles = {"start": (x, np.array([[322., 324., 320., 321., 322., 396.]])),
                "end": (x, np.array([[322., 324., 350., 351., 352., 396.]]))}
    filtered, removed = exclude_magnet_returns(teach, model(), {"T": np.eye(4)}, profiles)
    for side in ("start", "end"):
        assert removed[side]["columns"] == 3
        for current, original in zip(filtered[side], profiles[side]):
            np.testing.assert_array_equal(np.isnan(current), [[False, False, True, True, True, False]])
            assert np.isfinite(original).all()
    assert removed["start"]["depth_model_mm"] < removed["end"]["depth_model_mm"]


def test_optical_scene_contains_physical_pieces_and_retains_the_joint_spec(tmp_path):
    path = tmp_path / "joint_spec.json"
    path.write_text('{"name": "web"}\n')
    scene_path = path.with_name("assembly_scene.json")
    scene = {"id": "cell", "pieces": [{"id": "flange"}, {"id": POCKET_ID}]}
    scene_path.write_text(json.dumps(scene))
    request = {"joint_spec": {"path": str(path), "sha256": "copied"}}
    exclude_keepout_from_optics(request, tmp_path)

    copied = tmp_path / "optical_geometry" / path.name
    assert request["joint_spec"] == {"path": str(copied), "sha256": "copied"}
    assert copied.read_bytes() == path.read_bytes()
    assert json.loads(copied.with_name(scene_path.name).read_text())["pieces"] == [{"id": "flange"}]
    assert json.loads(scene_path.read_text()) == scene


def test_scan_planner_filters_the_magnet_keepout_only_from_optics(monkeypatch):
    bf = pytest.importorskip("scan_l0.scan_back_forth")
    from scan_l0 import capture_standoff

    scan = bf.ScanBackForth.__new__(bf.ScanBackForth)
    pocket = SimpleNamespace(id=f"hongik/assembly/{POCKET_ID}")
    flange = SimpleNamespace(id="hongik/assembly/COLUMN_725_flange_lo")
    scene = [pocket, flange]
    scan._scene_solids = lambda: scene
    scan.job = SimpleNamespace(pitch_deg=-5., start=[0., 0., 0.], end=[0., 0., 1.], safe_clearance_m=.05)
    scan.policy = SimpleNamespace(pose_tol_m=.001)
    scan.rough_hit = {"plate_top_above_rough_m": .01}
    scan.spec = None
    scan._line = lambda *args, **kwargs: {}
    scan._sensor_window = lambda: (.24, .54)
    scan._has_assembly = lambda: False
    scan._rough_normal_m = lambda: .003
    scan._near_placement = lambda: None
    monkeypatch.setattr("scan_l0.cell_world.hit_face_m", lambda _: .01)
    monkeypatch.setattr(capture_standoff, "view_geometry", lambda *args, **kwargs: None)

    def check_sensor(_geometry, solids, **kwargs):
        assert solids == [flange]
        return {"admissible": [], "forbidden": [], "why": "physical flange"}

    monkeypatch.setattr(capture_standoff, "sensor_interval", check_sensor)
    result = scan._capture_view(("mount", None, None, None), "E->S", 1, 0., 1., screen=True)
    assert "physical flange" in result["why"]
    assert scan._scene_solids() == [pocket, flange]
