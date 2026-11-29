"""3G fill (P2) aim = the bevel face / root bead intersection read from the rescan (operator 2026-11-12 20:3x)."""

import json
import math

import numpy as np
import pytest

from construct_robot.core.bevel_toe import bevel_toe, section_profile, surface_height_at

GAP = 0.0047
TAN = math.tan(math.radians(30.0))


def bead_surface(across):
    """A root bead high at the wall (6 mm), a valley 4 mm at 6 mm across, meeting the bevel face at ~7.1 mm."""
    bead = 0.006 - 0.002 * np.clip((across - 0.003) / 0.003, 0.0, 1.0)
    face = (across - GAP) / TAN
    return np.where(across < 0.0, 0.010, np.maximum(bead, face))


def section_points(along=(0.0, 0.2), spacing=0.0001, noise=0.0, seed=1):
    rng = np.random.default_rng(seed)
    a = np.arange(along[0], along[1], 0.002)
    c = np.arange(-0.001, GAP + 0.008, spacing)
    A, C = np.meshgrid(a, c, indexing="ij")
    H = bead_surface(C) + rng.normal(0.0, noise, C.shape)
    return np.c_[A.ravel(), C.ravel(), np.minimum(H, 0.010).ravel()]       # (along, across, height) = world here


def test_toe_is_where_the_bead_meets_the_bevel_face():
    pts = section_points(noise=0.00005)
    centres, heights = section_profile(pts, np.zeros(3), np.eye(3)[0], np.eye(3)[1], np.eye(3)[2],
                                       (0.003, 0.033), (-0.001, GAP + 0.008), min_points=5)
    toe, reason = bevel_toe(centres, heights, GAP)
    assert reason == "ok"
    # analytic toe: face = 4 mm (the valley) -> across = GAP + 0.004 * tan30 = 7.01 mm
    assert toe[0] == pytest.approx(GAP + 0.004 * TAN, abs=0.0004)
    assert toe[1] == pytest.approx((toe[0] - GAP) / TAN, abs=1e-12)
    assert surface_height_at(centres, heights, toe[0] - 0.0007) == pytest.approx(0.004, abs=0.0003)


def test_no_bead_or_a_bead_up_to_the_top_is_not_a_toe():
    centres = np.arange(-0.001, GAP + 0.008, 0.00025) + 0.000125
    bare = np.maximum(0.0, (centres - GAP) / TAN)                 # bare groove: floor, then the face
    bare[centres < GAP] = 0.0
    toe, reason = bevel_toe(centres, bare, GAP)
    assert toe is None and "outside the groove" in reason      # the bare floor meets the face at the root
    full = np.full_like(centres, 0.0098)                          # filled to the top: never on the face line below 9 mm
    toe, reason = bevel_toe(centres, full, GAP)
    assert toe is None


@pytest.mark.parametrize('errors_mm,accepted', [
    ([.371, -.01, -.34], True),
    ([.401, -.01, -.34], False),
    ([.371, float('nan'), -.34], False),
])
def test_toe_tolerance_keeps_three_readable_consecutive_bins(errors_mm, accepted):
    centres = np.array([GAP, GAP+.0025, GAP+.00275, GAP+.003])
    face = (centres-GAP)/TAN
    heights = face + np.array([2.0, *errors_mm])*.001
    toe, _ = bevel_toe(centres, heights, GAP)
    assert (toe is not None) == accepted


def write_estimate(tmp_path):
    scan = tmp_path / "scan"
    (scan / "hongik_estimate").mkdir(parents=True)
    # frame: u = World X (along), w = World Y toward the bevel, n = World Z (bevel_sign_w +1: w = n x u)
    est = {"estimator": "kiro", "u": [1.0, 0.0, 0.0], "n_plate": [0.0, 0.0, 1.0], "bevel_sign_w": 1,
           "weld_direction": "S->E", "corner2": {"S": [0.0, 0.0, 0.0], "E": [0.2, 0.0, 0.0]},
           "groove": {"root_gap_mm": GAP * 1e3}}
    (scan / "hongik_estimate" / "estimate.json").write_text(json.dumps(est))
    return scan


def test_fill_aim_sits_on_the_bead_at_the_bevel_face_and_keeps_the_end_place(tmp_path):
    from construct_robot.application.kiro_estimate import TOE_WIRE_OFFSET_M, fill_aim_3g
    scan = write_estimate(tmp_path)
    pts = section_points(noise=0.00003)
    design = np.array([0.00115, -0.0003, 0.005])                 # the old P2: at the wall, 5 mm up, 1.15 mm in
    aim, info = fill_aim_3g(scan, "start", design, pts)
    assert info["method"] == "bevel_bead_toe"
    assert aim[0] == pytest.approx(0.00115)                       # along kept (end margin)
    assert aim[1] == pytest.approx(info["toe_across_mm"] * 1e-3 - TOE_WIRE_OFFSET_M)
    assert aim[2] == pytest.approx(float(bead_surface(np.array(aim[1]))), abs=0.0003)   # on the bead surface
    assert TOE_WIRE_OFFSET_M == pytest.approx(0.00155)             # 0.7 mm + the 0.85 mm scan bias (11-12 20:48)
    goal, info = fill_aim_3g(scan, "goal", np.array([0.1986, 0.0, 0.005]), pts)
    assert info["method"] == "bevel_bead_toe" and goal[0] == pytest.approx(0.1986)


def test_unreadable_section_goes_into_the_groove(tmp_path):
    from construct_robot.application.kiro_estimate import (FILL_FALLBACK_FROM_BEVEL_ROOT_M, FILL_FALLBACK_HEIGHT_M,
                                                           fill_aim_3g)
    scan = write_estimate(tmp_path)
    aim, info = fill_aim_3g(scan, "start", np.array([0.00115, -0.0003, 0.005]), np.zeros((0, 3)))
    assert info["method"] == "groove_fallback"
    assert aim[1] == pytest.approx(GAP + FILL_FALLBACK_FROM_BEVEL_ROOT_M)
    assert aim[2] == pytest.approx(FILL_FALLBACK_HEIGHT_M)
    # inside the groove: the bevel face at that height is beyond the wire (radius 0.6 mm)
    assert GAP + FILL_FALLBACK_HEIGHT_M * TAN - aim[1] > 0.0006


@pytest.mark.parametrize("direction", ["S->E", "E->S"])
def test_1g_p3_uses_the_same_observed_toe_rule_at_both_material_ends(tmp_path, direction):
    from construct_robot.application import kiro_estimate as ke
    scan = write_estimate(tmp_path)
    est = json.loads((scan / "hongik_estimate" / "estimate.json").read_text())
    est["weld_direction"] = direction
    est["groove"].update(depth_mm=10., bevel_deg_from_vertical=30., material_length_mm=197.)
    lateral = np.arange(0., .012, .00005)
    s, x = np.meshgrid(np.arange(0., .014, .00020), lateral, indexing="ij")
    surface = np.minimum(bead_surface(x), .010)
    for end in ("start", "goal"):
        origin, u, w, n, inward, length = ke._groove_end_frame(est, end)
        missing = 0. if end == "start" else .003
        end_height_change = .0006 if end == "start" else -.0006
        local_height = surface + np.where(s < .0012, end_height_change, 0.)
        points = (origin + (missing + s.ravel()[:, None]) * inward * u
                  + x.ravel()[:, None] * w + local_height.ravel()[:, None] * n)
        design = origin + .009 * w + .0065 * n
        actual, info = ke.plate_fill_toe_aim(est, end, design, points, 6.)
        assert "target_review_required" not in info
        np.testing.assert_allclose((actual-origin) @ np.c_[u*inward, w, n],
                                   [missing + .0006, GAP + .004*TAN, .004 + end_height_change], atol=.00025)
        for cloud, limit in ((points[s.ravel() < .0012], 6.), (points[s.ravel() > .0012], 6.), (points, .5)):
            blocked, info = ke.plate_fill_toe_aim(est, end, design, cloud, limit)
            assert info["target_review_required"]
            np.testing.assert_equal(blocked, design)


def cap_points(start_defect=0.012, crater=0.004, across=None, seed=2):
    """A flush-filled groove (surface 10 mm) with a low start (3 mm down over start_defect) and an end crater."""
    rng = np.random.default_rng(seed)
    a = np.arange(0.0, 0.2, 0.0005)
    c = np.arange(-0.002, 0.014, 0.0005)
    A, C = np.meshgrid(a, c, indexing="ij")
    H = np.full(A.shape, 0.010) + rng.normal(0.0, 0.0001, A.shape)
    H[A < start_defect] -= 0.003 * (1.0 - A[A < start_defect] / start_defect)
    H[A > 0.2 - crater] -= 0.006
    return np.c_[A.ravel(), C.ravel(), H.ravel()]


def test_cap_aim_rule_and_end_defects(tmp_path):
    """The cap follows the opening centre at plate top + 1 mm and moves inward past an under-filled end."""
    from construct_robot.application import kiro_estimate as ke
    scan = write_estimate(tmp_path)
    est = json.loads((scan / "hongik_estimate" / "estimate.json").read_text())
    est["groove"].update(depth_mm=10.0, bevel_deg_from_vertical=30.0)
    (scan / "hongik_estimate" / "estimate.json").write_text(json.dumps(est))
    opening = GAP + 0.010 * TAN
    pts = cap_points()
    start, info = ke.cap_aim_3g(scan, "start", np.array([0.0, 0.0, 0.0065]), pts)
    assert start[1] == pytest.approx(0.5 * opening) and start[2] == pytest.approx(0.011)
    # the start surface is back within 0.6 mm of the level ~0.8 * 12 = 9.6 mm in; + the 3 mm run search, + 1 mm
    assert 0.009 <= start[0] <= 0.013 and "inward" in info["reason"]
    goal, info = ke.cap_aim_3g(scan, "goal", np.array([0.2, 0.0, 0.0065]), pts)
    assert 0.2 - goal[0] == pytest.approx(0.005, abs=0.0011)
    registered = {**est, "groove": {**est["groove"], "post_weld_feature": "bead_edges", "material_length_mm": 196.}}
    goal, _ = ke.cap_aim_3g(scan, "goal", [.2, 0., .0065], np.empty((0, 3)), estimate=registered)
    assert goal[0] == pytest.approx(.196 - ke.CAP_MIN_END_INSET_M)
    # a sound end keeps the minimum inset; no recording: the design end (minimum inset) as well
    sound, info = ke.cap_aim_3g(scan, "start", np.array([0.0, 0.0, 0.0065]), cap_points(start_defect=0.0))
    assert sound[0] == pytest.approx(ke.CAP_MIN_END_INSET_M) and info["reason"] == "sound surface at the end"
    blind, _info = ke.cap_aim_3g(scan, "start", np.array([0.0, 0.0, 0.0065]), np.zeros((0, 3)))
    assert blind[0] == pytest.approx(ke.CAP_MIN_END_INSET_M) and blind[1] == pytest.approx(0.5 * opening)


@pytest.mark.parametrize('corners', [{}, {'S':[0,0,0]}, None])
def test_missing_wall_root_corner_does_not_crash_fill_or_cap(tmp_path, corners):
    from construct_robot.application.kiro_estimate import fill_aim_3g, cap_aim_3g, _groove_end_frame
    scan=write_estimate(tmp_path)
    path=scan/'hongik_estimate/estimate.json'
    est=json.loads(path.read_text())
    est['corner2']=corners
    est['ends']={'S':{'point_m':[0,GAP,0]}, 'E':{'point_m':[.2,GAP,0]}}
    path.write_text(json.dumps(est))
    design=np.array([.001,0,.005])
    aim,info=fill_aim_3g(scan,'start',design,np.zeros((0,3)))
    np.testing.assert_array_equal(aim,design)
    assert info['method']=='design_layout'
    assert 'S/E' in info['reason']
    # Use one coherent derived frame for both ends rather than mixing a measured
    # corner at one end with a derived corner at the other.
    origin,*_= _groove_end_frame(est,'start')
    np.testing.assert_allclose(origin,[0,0,0])
    cap,info=cap_aim_3g(scan,'goal',[.199,0,.005],np.zeros((0,3)))
    assert np.isfinite(cap).all() and info['method']=='cap_rule'
