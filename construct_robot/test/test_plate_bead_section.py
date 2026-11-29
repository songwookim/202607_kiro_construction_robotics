import numpy as np
import pytest
import json
import yaml

from construct_robot.application import kiro_estimate as ke
from construct_robot.core.plate_bead_section import cap_edges, square_wall_toe


def cloud(points, travel):
    """Replicate the measured cross-section over the endpoint and adjacent strip."""
    return np.array([(a, x, h) for a in travel for x, h in points]) * .001


@pytest.mark.parametrize("end", ["start", "goal"])
@pytest.mark.parametrize("number", [2, 4])
def test_end_features_follow_observations_in_both_scans_and_refuse_disagreement(end, number):
    length = .380
    est = {"u": [1, 0, 0], "n_plate": [0, 0, 1], "weld_direction": "S->E", "bevel_sign_w": 1,
           "ends": {"S": {"point_m": [0, .005, 0]}, "E": {"point_m": [length, .005, 0]}},
           "groove": {"root_gap_mm": 5., "depth_mm": 10., "bevel_deg_from_vertical": 30.,
                      "post_weld_reference_scan": "pair-initial", "material_length_mm": 378.}}
    travel = np.linspace(.02, 4., 60)
    if end == "goal":
        travel = 378. - travel
    if number == 2:
        section = [(.3, z) for z in np.arange(4., 9.9, .05)]
        section.extend((x, 4. + .1 * (x - .3)) for x in np.arange(.3, 5., .05))
    else:
        section = [(x, 8.8 if 2. < x < 13. else 10.) for x in np.arange(-12., 25., .08)]
    points = cloud(section, travel)
    aim = np.array([0 if end == "start" else length, .0006 if number == 2 else .0054, .005 if number == 2 else .011])
    info = ke.plate_rescan_end_feature(est, points, (est, points), end, number, aim)
    target = ke.apply_plate_end_feature(est, end, aim, [1., 0., 0., 0.], info, 6.)
    assert "target_review_required" not in info
    expected_inset = .0006 if number == 2 else .0015
    assert target[0] == pytest.approx(expected_inset if end == "start" else .378 - expected_inset)
    assert target[1:] == pytest.approx([.0009, .004] if number == 2 else [.0075, .011], abs=.00025)
    # Independent scans disagree vertically on the toe or transversely on the cap centre.
    displaced = points + ([0., 0., .002] if number == 2 else [0., .003, 0.])
    unconfirmed = [(est, displaced), (est, points[:0]), None]
    if number == 4:
        # Same centre, but the two shoulder locations disagree between scans.
        narrow = [(x, 8.8 if 4. < x < 11. else 10.) for x in np.arange(-12., 25., .08)]
        unconfirmed.append((est, cloud(narrow, travel)))
        # Both scans can repeat the same bad measurement when the footprint
        # and its adjacent strip are on different features.
        mismatch = points.copy()
        from_end = mismatch[:, 0] if end == "start" else .378 - mismatch[:, 0]
        mismatch[from_end > .0021, 1] += .003
        info = ke.plate_rescan_end_feature(est, mismatch, (est, mismatch), end, number, aim)
        assert "target_review_required" in info and "feature_world_m" not in info
    for initial in unconfirmed:
        info = ke.plate_rescan_end_feature(est, points, initial, end, number, aim)
        assert "target_review_required" in info and "feature_world_m" not in info
        np.testing.assert_array_equal(ke.apply_plate_end_feature(est, end, aim, [1., 0., 0., 0.], info, 6.), aim)


def test_wall_or_bead_alone_does_not_establish_a_toe():
    for points in ([(.2, z) for z in np.arange(3, 10, .05)],
                   [(x, 4.) for x in np.arange(0., 4, .05)]):
        assert square_wall_toe(cloud(points, [0., .3, .6, .9]) * 1000., 10., 5., .6) is None


def test_initial_inference_replay_checks_both_estimates_without_the_raw_archive(tmp_path):
    first, correction = (tmp_path / name for name in ("initial", "correction"))
    for path in (first, correction):
        (path / ke.ESTIMATE_DIR).mkdir(parents=True)
        (path / ke.ESTIMATE_DIR / "estimate.json").write_text("{}")
    (first / "scan.json").write_text(json.dumps({"task": "1G", "purpose": "plate_after_p3_initial"}))
    estimate = {"groove": {"post_weld_reference_scan": str(first)}}
    ends = {"start": [{"inset_m": .0015, "measurement": None}], "goal": []}
    evidence = correction / ke.ESTIMATE_DIR / ke.INITIAL_END_FEATURES
    evidence.write_text(yaml.safe_dump({"pass": 4, "initial": ke.plate_evidence_source(first),
                                        "correction": ke.plate_evidence_source(correction), "ends": ends}))
    assert ke.plate_rescan_initial(estimate, 4, first, correction_scan=correction) == ({}, ends)
    (first / ke.ESTIMATE_DIR / "estimate.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="정합 기록"):
        ke.plate_rescan_initial(estimate, 4, first, correction_scan=correction)


@pytest.mark.parametrize("mirror", [False, True])
def test_cap_brackets_only_short_measured_transitions(mirror):
    opening = 10.
    bins = np.arange(-opening, 2 * opening, .5)
    profile = np.where((bins >= 2.) & (bins <= 11.), 8.8, 10.)

    def edges(missing, reflections=(), *, adjacent=False):
        heights = profile.copy()
        heights[np.isin(bins, missing)] = np.nan
        heights[np.isin(bins, reflections)] = 11.
        coords = opening - bins if mirror else bins
        observed = np.isfinite(heights)
        samples = list(zip(coords[observed], heights[observed]))
        return cap_edges(cloud(samples, np.linspace(0., 1., 10)) * 1000., opening, 10., adjacent=adjacent)

    expected = np.array([1.25, 11.])
    if mirror:
        expected = opening - expected[::-1]
    np.testing.assert_allclose(edges([1., 1.5]), expected)
    assert edges([.5, 1., 1.5]) is None
    assert edges([1.], [1.5]) is None
    assert edges([1., 1.5, 3., 4., 5., 6., 7., 8., 9., 10., 11.]) is None
    confirmed = np.array([2., 11.])
    if mirror:
        confirmed = opening - confirmed[::-1]
    np.testing.assert_allclose(edges([1.], [1.5], adjacent=True), confirmed)
