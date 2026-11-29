"""Specimen-model groove estimate (3G, operator 2026-11-12): a turned / shifted specimen, a hidden interior and a
root bead do not move the root corners; a groove filled to the top is refused."""

import numpy as np
import pytest

from construct_robot.core.groove_estimate import (LASER_FAN_DEG, GrooveEstimateError, _opening_edge_points, estimate_groove_model,
                                                   estimate_groove_outline, fit_ends_to_length)

SPEC = {"thickness_mm": 10.0, "bevel_angle_deg": 30.0, "root_gap_mm": 5.0, "weld_length_mm": 200.0}
BEVEL_W = 10.0 * np.tan(np.radians(30.0))


OUTER_EDGE_LAT = 155.0          # the bevel plate's outer side edge (150 mm from root corner 1)


def _surface(lat, fill_depth=None):
    """Height (0 = plate top, -10 = backing) of the section: 90 deg face at lat 0, root corner 1 at lat 5, the bevel
    rising to the bevel-plate top at lat 5 + 5.77. fill_depth: a bead flat at that depth between the walls."""
    h = np.zeros_like(lat)
    floor = (lat >= 0.0) & (lat <= 5.0)
    bevel = (lat > 5.0) & (lat < 5.0 + BEVEL_W)
    h[floor] = -10.0
    h[bevel] = -10.0 + (lat[bevel] - 5.0) / np.tan(np.radians(30.0))
    if fill_depth is not None:
        h = np.maximum(h, np.where((lat >= 0.0) & (lat <= 5.0 + BEVEL_W), -fill_depth, h))
    return np.where(lat > OUTER_EDGE_LAT, np.nan, h)                 # past the outer edge: nothing (air)


def _scan(turn_deg=0.0, shift_mm=(0.0, 0.0), fill_depth=None, centre_x=15.0, standoff_m=0.45,
          length_mm=200.0):
    """A 3G scan: plate normal World +Y, seam about World +Z (turned by turn_deg about +Y, shifted in World x / z),
    profiles across the seam at constant World z every 1 mm from 30 mm below to 30 mm above the plate, seen by a
    sensor at standoff_m in front of World x centre_x with the real laser line (LASER_FAN_DEG)."""
    th = np.radians(turn_deg)
    u = np.array([np.sin(th), 0.0, np.cos(th)])                 # seam direction
    n = np.array([0.0, 1.0, 0.0])
    w = np.cross(n, u)                                          # lateral (+: toward the bevel plate)
    origin = np.array([shift_mm[0], -1880.0, 975.0 + shift_mm[1]]) * 1e-3   # 90 deg face top at the S end
    z_mm = standoff_m * 1e3
    reach = {k: standoff_m * np.tan(np.radians(b + c * (z_mm - 362.0))) for k, (b, c) in LASER_FAN_DEG.items()}
    xs = np.arange(centre_x * 1e-3 - reach[-1], centre_x * 1e-3 + reach[1], 0.1e-3)
    points, index, frames = [], [], []
    R = np.c_[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]        # optical x = World x, z = World -y
    for f, z in enumerate(np.arange(-30.0, length_mm + 31.0, 1.0) * 1e-3 + origin[2]):
        rel = np.c_[xs - origin[0], np.zeros_like(xs), np.full_like(xs, z - origin[2])]
        a, lat = rel @ u * 1e3, rel @ w * 1e3
        on = (a >= -1e-6) & (a <= length_mm + 1e-6)
        h = _surface(lat[on], fill_depth)
        keep = np.isfinite(h)
        on[np.flatnonzero(on)[~keep]] = False
        h = h[keep]
        world = origin + np.outer(a[on] * 1e-3, u) + np.outer(lat[on] * 1e-3, w) + np.outer(h * 1e-3, n)
        points.append(world)
        index.append(np.full(len(world), f))
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [centre_x * 1e-3, origin[1] + standoff_m, z]
        frames.append(T)
    truth = {"S": origin + 5e-3 * w - 10e-3 * n,
             "E": origin + length_mm * 1e-3 * u + 5e-3 * w - 10e-3 * n, "u": u, "w": w}
    frames = np.asarray(frames)
    return np.vstack(points), np.concatenate(index), frames[:, :3, 3], truth, frames


@pytest.mark.parametrize("turn_deg, shift_mm", [(0.0, (0.0, 0.0)), (8.0, (30.0, -12.0)), (-8.0, (-25.0, 15.0))])
@pytest.mark.parametrize("fill_depth", [None, 5.0])
def test_turned_shifted_specimen_and_root_bead_keep_the_root_corners(turn_deg, shift_mm, fill_depth):
    P, fi, O, truth, _T = _scan(turn_deg, shift_mm, fill_depth)
    g = estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0))
    assert g["bevel_side"] == "right" and g["bevel_side_source"] == "groove wall"
    assert np.degrees(np.arccos(min(1.0, g["u"] @ truth["u"]))) < 0.05
    assert abs(g["root_gap_mm"] - 5.0) < 0.2
    g = fit_ends_to_length(g, 200.0)
    frame = np.c_[truth["u"], truth["w"], (0.0, 1.0, 0.0)]
    for end in ("S", "E"):
        along, across, normal = (np.asarray(g[f"corner1_{end}"]) - truth[end]) @ frame * 1e3
        # along: the plate ends at 1 mm profile spacing (+-0.5 mm); across / normal: the opening edges
        assert abs(along) < 0.6 and abs(across) < 0.2 and abs(normal) < 0.1, (end, along, across, normal)
        for feature, expected_across in (("bevel_top", BEVEL_W), ("square_top", -5.0)):
            landmark = g["opening_landmarks_world_m"][feature][end]
            along, across, normal = (np.asarray(landmark) - truth[end]) @ frame * 1e3
            assert abs(along) < .7 and abs(across - expected_across) < .2 and abs(normal - 10.) < .1


@pytest.mark.parametrize("grouped", [False, True])
def test_opening_edge_search_preserves_profile_boundaries_and_rejects_ambiguous_gaps(grouped):
    left = np.linspace(-15., -10., 51)
    right = np.linspace(0., 5., 51)
    profiles = [np.r_[left, right], np.r_[left, right, right + 15.],
                np.r_[np.linspace(-11., -10., 51), right], np.r_[left[::5], right[::5]]]
    lateral = np.concatenate(profiles)
    frame = np.repeat([3, 7, 8, 10], [len(p) for p in profiles])
    order = np.random.default_rng(4).permutation(len(frame))
    if grouped:
        order = order[np.argsort(frame[order], kind="stable")]
    frame, lateral = frame[order], lateral[order]
    X = np.column_stack((np.zeros_like(lateral), lateral))
    lo, hi = _opening_edge_points(X, frame, np.ones(len(frame), dtype=bool), 10.0)
    assert frame[lo].tolist() == frame[hi].tolist() == [3]
    assert lateral[lo].tolist() == [-10.]
    assert lateral[hi].tolist() == [0.]


def test_the_bevel_side_comes_from_the_hint_when_the_walls_do_not_show_it():
    P, fi, O, truth, _T = _scan(fill_depth=0.8)          # walls hidden below 0.8 mm: no 60 deg face left to vote
    with pytest.raises(GrooveEstimateError, match="bevel edge"):
        estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0))
    g = fit_ends_to_length(estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0), bevel_side="right"), 200.0)
    assert g["bevel_side_source"] == "given"
    np.testing.assert_allclose(g["corner1_S"], truth["S"], atol=0.3e-3)


def test_a_groove_filled_to_the_top_is_refused():
    P, fi, O, _truth, _T = _scan(fill_depth=0.2)         # the bead is on the plate-top plane: no opening
    with pytest.raises(GrooveEstimateError, match="opening edges"):
        estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0), bevel_side="right")


@pytest.mark.parametrize("anchor", ["bevel_top", "square_top", "hidden", "partial"])
def test_single_exposed_face_registers_the_design_only_with_physical_support(anchor):
    points, fi, origins, truth, _ = _scan(turn_deg=3., shift_mm=(16., -2.),
                                          fill_depth=.9 if anchor == "hidden" else 4.)
    n = np.array([0., 1., 0.])
    u, w = truth["u"], truth["w"]
    square = truth["S"] - .005 * w + .010 * n
    along, lat = ((points - square) @ np.c_[u, w] * 1e3).T
    ragged = 5. + BEVEL_W if anchor == "square_top" else 0.
    shift = np.maximum(0., 1. - np.abs(lat - ragged) / 4.) * np.sin(along / 4.)
    points += shift[:, None] * .001 * w
    if anchor == "partial":
        height = (points - square) @ n * 1e3
        points += np.where(along > 110., np.maximum(0., -.9 - height), 0.)[:, None] * .001 * n
    if anchor == "square_top":
        # The sensor sees points down the vertical wall. Both the wall and shoulder
        # stay at their measured locations while the opposing bead edge wanders.
        frames = np.unique(fi)
        depths = np.arange(.15, 3.6, .15)
        stations = (origins[frames, 2] - square[2]) / u[2]
        walls = square + stations[:, None, None] * u - depths[None, :, None] * .001 * n
        points = np.vstack((points, walls.reshape(-1, 3)))
        fi = np.r_[fi, np.repeat(frames, len(depths))]
    kwargs = dict(spec=SPEC, up=n, locked_bevel_world=w, use_design_section=True)
    with pytest.raises(GrooveEstimateError, match="not straight"):
        estimate_groove_model(points, fi, origins, **kwargs)
    if anchor in ("hidden", "partial"):
        with pytest.raises(GrooveEstimateError, match="neither exposed wall"):
            estimate_groove_model(points, fi, origins, recover_exposed_lip=True, **kwargs)
        return
    g = estimate_groove_model(points, fi, origins, recover_exposed_lip=True, **kwargs)
    assert g["registration_anchor"] == anchor and g["landmark_sources"][anchor] == "exposed_face"
    assert "specimen_design" in g["landmark_sources"].values()
    for end in ("S", "E"):
        np.testing.assert_allclose((g["corner1_" + end] - truth[end]) @ np.c_[w, n], 0., atol=.2e-3)
        delta = np.subtract(g["opening_landmarks_world_m"]["bevel_top"][end],
                            g["opening_landmarks_world_m"]["square_top"][end])
        assert delta @ w * 1e3 == pytest.approx(5. + BEVEL_W, abs=.05)


def test_another_groove_width_is_refused():
    P, fi, O, _truth, _T = _scan()
    with pytest.raises(GrooveEstimateError, match="not this groove"):
        estimate_groove_model(P, fi, O, spec=dict(SPEC, root_gap_mm=8.0), up=(0.0, 1.0, 0.0))


def test_a_specimen_turned_out_of_the_laser_line_is_refused_not_misread():
    """Turned 8 deg with the line only 40 mm past the groove on one side: at the far end the plate beside the groove
    leaves the line - its end must not be read there."""
    P, fi, O, _truth, _T = _scan(8.0, (30.0, -12.0), standoff_m=0.27)
    with pytest.raises(GrooveEstimateError, match="centre the scan"):
        estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0))


def test_a_covered_opening_is_located_from_the_bevel_plate_outline():
    """Operator 2026-11-12: beads fill the groove - the bevel plate's outer edge (seen with the groove on an earlier
    scan) and the plate ends still locate it, also after the specimen turned / moved."""
    P, fi, O, _truth, T = _scan(centre_x=67.0, standoff_m=0.5)
    bare = estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0), optical_frames=T)
    edge = bare["bevel_plate_edge"]
    assert edge is not None and abs(edge["offset_mm"] - 150.0) < 0.2 and abs(edge["turn_deg"]) < 0.05
    assert estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0))["bevel_plate_edge"] is None   # no sensor poses
    reference = dict(edge, bevel_world=bare["bevel_world"], root_gap_mm=bare["root_gap_mm"], source="bare")
    P, fi, O, truth, T = _scan(3.0, (-10.0, 8.0), fill_depth=0.2, centre_x=67.0, standoff_m=0.5)
    with pytest.raises(GrooveEstimateError):
        estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0), bevel_side="right", optical_frames=T)
    g = fit_ends_to_length(estimate_groove_outline(P, fi, O, reference=reference, optical_frames=T, spec=SPEC,
                                                   up=(0.0, 1.0, 0.0)), 200.0)
    frame = np.c_[truth["u"], truth["w"], (0.0, 1.0, 0.0)]
    for end in ("S", "E"):
        along, across, normal = (np.asarray(g[f"corner1_{end}"]) - truth[end]) @ frame * 1e3
        assert abs(along) < 0.6 and abs(across) < 0.25 and abs(normal) < 0.1, (end, along, across, normal)


def test_the_laser_line_end_on_the_plate_is_not_taken_for_its_outer_edge():
    P, fi, O, _truth, T = _scan(centre_x=40.0, standoff_m=0.4)       # the line ends at x ~121, the edge is at 155
    assert estimate_groove_model(P, fi, O, spec=SPEC, up=(0.0, 1.0, 0.0), optical_frames=T)["bevel_plate_edge"] is None


def test_a_straight_bevel_edge_over_an_open_groove_anchors_when_the_square_edge_is_ragged(monkeypatch):
    """Operator 2026-11-29: after 1G P2 the square-wall top edge was partly melted (rms 0.50 mm) while the bevel edge
    stayed straight; with no exposed wall face found, the straight bevel edge over the open groove anchors."""
    import construct_robot.core.groove_estimate as ge
    points, fi, origins, truth, _ = _scan(turn_deg=3., shift_mm=(16., -2.), fill_depth=4.)
    n = np.array([0., 1., 0.])
    u, w = truth["u"], truth["w"]
    square = truth["S"] - .005 * w + .010 * n
    along, lat = ((points - square) @ np.c_[u, w] * 1e3).T
    shift = np.maximum(0., 1. - np.abs(lat) / 4.) * np.sin(along / 4.)       # the square edge wanders
    points = points + shift[:, None] * .001 * w
    monkeypatch.setattr(ge, "_exposed_lip", lambda *a, **k: None)            # no wall face confirmed
    kwargs = dict(spec=SPEC, up=n, locked_bevel_world=w, use_design_section=True)
    g = estimate_groove_model(points, fi, origins, recover_exposed_lip=True, **kwargs)
    assert g["registration_anchor"] == "bevel_top"
    assert g["exposed_lip_fit"]["method"] == "straight_opening_edge"
    for end in ("S", "E"):
        np.testing.assert_allclose((g["corner1_" + end] - truth[end]) @ np.c_[w, n], 0., atol=.3e-3)
