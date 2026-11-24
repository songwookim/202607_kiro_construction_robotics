"""H-beam 3G reference weld places as a prior for scan-based correction (operator 2026-11-23)."""

import numpy as np
import pytest
import yaml

from construct_robot.application import hbeam_reference_truth as rt


def _doc(tmp_path):
    world = {"start": [-0.46, -1.92, 0.95], "end": [-0.46, -1.92, 1.09], "contact": [-0.46, -1.9185, 0.95]}
    T = np.eye(4)
    T[:3, 3] = (-1.0, -2.0, 0.0)                                   # World <- model at teaching time
    model = {n: (np.linalg.inv(T) @ np.r_[v, 1.0])[:3].tolist() for n, v in world.items()}
    doc = {"schema": rt.SCHEMA, "welding_position": "3G", "passes": {1: {"world_m": world, "model_m": model}}}
    path = tmp_path / "ref.yaml"
    path.write_text(yaml.safe_dump(doc))
    return rt.load_reference("3G", path), T


def test_points_follow_a_re_seated_beam(tmp_path):
    doc, T = _doc(tmp_path)
    np.testing.assert_allclose(rt.reference_points(doc, 1)["start"], [-0.46, -1.92, 0.95])
    moved = T.copy()
    moved[:3, 3] += (0.003, 0.0, 0.0)                              # the beam put back 3 mm off in x
    np.testing.assert_allclose(rt.reference_points(doc, 1, moved)["start"], [-0.457, -1.92, 0.95], atol=1e-12)


def test_compare_splits_along_and_across_the_seam_and_gates(tmp_path):
    doc, _T = _doc(tmp_path)
    c = rt.compare(doc, 1, [-0.46, -1.918, 0.952], [-0.46, -1.92, 1.09])
    assert c["start"]["along_mm"] == pytest.approx(2.0) and c["start"]["across_mm"] == pytest.approx(2.0)
    assert c["reasons"] == []
    assert rt.compare(doc, 1, [-0.46, -1.905, 0.95], [-0.46, -1.92, 1.09])["reasons"]      # 15 mm off


def test_fuse_weights_by_sigma_and_drops_the_reference_beyond_the_gate(tmp_path):
    doc, _T = _doc(tmp_path)
    f = rt.fuse(doc, 1, [-0.46, -1.916, 0.95], [-0.46, -1.92, 1.09], scan_sigma_mm=2.0)
    assert f["weight_reference"] == pytest.approx(0.5)
    np.testing.assert_allclose(f["start"], [-0.46, -1.918, 0.95])
    far = rt.fuse(doc, 1, [-0.46, -1.90, 0.95], [-0.46, -1.92, 1.09], scan_sigma_mm=2.0)
    assert far["used_reference"] == {"start": False, "end": True}
    np.testing.assert_allclose(far["start"], [-0.46, -1.90, 0.95])


def test_the_saved_3g_reference_has_root_and_cap():
    if not rt.reference_path("3G").is_file():
        pytest.skip("no site reference file")
    doc = rt.load_reference("3G")
    assert set(doc["passes"]) == {1, 2}
    for k in (1, 2):
        p = rt.reference_points(doc, k)
        assert 100 < np.linalg.norm(p["end"] - p["start"]) * 1e3 < 200
