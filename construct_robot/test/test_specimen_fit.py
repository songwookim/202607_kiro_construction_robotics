"""Whole-specimen registration from plate tops, groove-opening edges and plate ends; the groove interior is ignored."""

import math

import numpy as np
import pytest

from construct_robot.core.groove_estimate import estimate_groove, plate_up
from construct_robot.core.specimen_fit import register_rescan, specimen_frame


def groove_scan(R=np.eye(3), t=np.zeros(3), bead_mm=None, frames=300, step=0.0001):
    """Synthetic 1G single-bevel groove (10 mm deep, 30 deg bevel, 5 mm gap, 200 mm) scanned by laser lines across
    the seam (seam along World -Y like the cell); optional bead fill of the groove up to bead_mm."""
    rows, index, origins = [], [], []
    bw, gap, depth = 10e-3 * math.tan(math.radians(30)), 5e-3, 10e-3
    for k, along in enumerate(np.linspace(-0.03, 0.23, frames)):
        lat = np.arange(-0.06, 0.06, step)
        z = np.full_like(lat, np.nan)
        on = (along >= 0) & (along <= 0.2)
        if on:
            z = np.where(lat < -bw, depth, z)                                    # bevel-side top
            bev = (lat >= -bw) & (lat < 0)
            z = np.where(bev, depth * (-lat) / bw, z)                           # bevel face
            z = np.where((lat >= 0) & (lat < gap), 0.0, z)                      # backing (root gap)
            z = np.where(lat >= gap, depth, z)                                  # square-side top
            if bead_mm is not None:
                fill = (lat > -bw) & (lat < gap)
                z = np.where(fill, np.maximum(z, bead_mm * 1e-3), z)
        else:
            z = np.full_like(lat, -0.03)                                         # table beyond the plate ends
        pts = np.c_[lat, -np.full_like(lat, along), z]                          # x lateral, -y along, z up
        keep = np.isfinite(z)
        rows.append(pts[keep]); index.append(np.full(keep.sum(), k)); origins.append([0.0, -along, 0.37])
    P = np.vstack(rows) @ R.T + t
    O = np.asarray(origins) @ R.T + t
    return P, np.concatenate(index), O


def test_registration_recovers_a_rigid_move_through_a_bead_filled_groove():
    P0, f0, O0 = groove_scan()
    g = estimate_groove(P0, f0, O0)
    c, s = math.cos(math.radians(0.8)), math.sin(math.radians(0.8))
    Rk = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])                          # turn about the plate normal
    tk = np.array([0.003, -0.002, 0.001])
    P1, f1, _ = groove_scan(Rk, tk, bead_mm=6.0)
    R, t, report = register_rescan(P0, f0, g, P1, f1)
    for p in (g["S"], g["E"]):
        assert np.linalg.norm((R @ p + t) - (Rk @ p + tk)) < 2e-4
    assert report["rotation_deg"] == pytest.approx(0.8, abs=0.05)


def test_registration_of_an_unchanged_specimen_is_identity():
    P0, f0, O0 = groove_scan()
    g = estimate_groove(P0, f0, O0)
    R, t, report = register_rescan(P0, f0, g, *groove_scan(bead_mm=4.0)[:2])
    assert max(abs(v) for v in report["root_S_move_mm"] + report["root_E_move_mm"]) < 0.2


def test_plate_up_is_world_z_for_1g_and_the_plate_normal_for_3g():
    assert plate_up([[0, 0, -1.0]]) == pytest.approx([0, 0, 1.0])
    P, f, O = groove_scan()
    R = np.array([[1, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])                         # stand it up: plate normal -> +Y
    up = plate_up([[0.0, -0.996, 0.087]], P @ R.T)                               # sensor looking at it, tilted 5 deg
    assert up == pytest.approx([0, 1.0, 0], abs=0.01)


@pytest.mark.parametrize("sag_mm", [0.0, 1.5])
def test_the_root_line_bend_of_a_warped_plate_is_measured(sag_mm):
    P, f, O = groove_scan()
    along = -P[:, 1]
    P = P.copy()
    P[:, 2] += sag_mm * 1e-3 * (1 - ((np.clip(along, 0, 0.2) - 0.1) / 0.1) ** 2)    # bowed up in the middle
    bend = estimate_groove(P, f, O)["root_line_bend_mm"]
    # a parabola sag s: the best straight line through the section corners (10..190 mm) is ~s/2 off at the outer ones
    assert bend["height_mm"] == pytest.approx(sag_mm / 2, abs=0.2)
    assert bend["lateral_mm"] < 0.1 and bend["max_mm"] >= bend["height_mm"] - 1e-9


def test_empty_frames_past_the_plate_end_count_as_scanned_past_it():
    """3G: above the standing plate the sensor sees only air - those frames have no points but the laser line went
    past the end. A scan that really stops on the plate is still refused."""
    from construct_robot.core.groove_estimate import GrooveEstimateError
    P, f, O = groove_scan()
    along = -P[:, 1]
    air = (along > 0.2005) | (along < -0.0005)             # nothing beyond either plate end
    g = estimate_groove(P[~air], f[~air], O)
    assert g["length_mm"] == pytest.approx(200.0, abs=1.0)
    stop = along > 0.19                                    # the scan stops 10 mm before the far end
    last = int(f[~stop].max())
    with pytest.raises(GrooveEstimateError, match="ends on the plate"):
        estimate_groove(P[~stop], f[~stop], O[:last + 1])


def test_the_fast_coverage_check_also_counts_empty_frames_past_the_plate():
    from construct_robot.core.groove_estimate import GrooveEstimateError, check_scan_covers_ends
    P, f, O = groove_scan()
    along = -P[:, 1]
    air = (along > 0.2005) | (along < -0.0005)
    margins = check_scan_covers_ends(P[~air], f[~air], O)
    assert margins["plate_end_margin_mm"] > 20 and margins["plate_start_mm"] > 20
    stop = along > 0.19
    with pytest.raises(GrooveEstimateError, match="ends on the plate"):
        check_scan_covers_ends(P[~stop], f[~stop], O[:int(f[~stop].max()) + 1])


def test_the_fast_coverage_check_ignores_a_fixture_beside_one_plate_end():
    """2026-11-09 18:29: a fixture beside one plate, at the plate-top height from the scan start to the plate end, is
    not the seam (both plates are); a scan that ends on the plates is still refused."""
    from construct_robot.core.groove_estimate import GrooveEstimateError, check_scan_covers_ends
    P, f, O = groove_scan()
    along = -P[:, 1]
    keep = ~((along > 0.2005) | (along < -0.0005))
    frames = np.unique(f[along < 0.0])                                      # the scan start to the plate start
    lat = np.arange(0.012, 0.016, 0.00002)                                  # beside the square-side plate only
    fixture = np.vstack([np.c_[lat, np.full_like(lat, P[f == k][0, 1]), np.full_like(lat, 0.010)] for k in frames])
    fi_fix = np.repeat(frames, len(lat))
    P2, f2 = np.r_[P[keep], fixture], np.r_[f[keep], fi_fix]
    order = np.argsort(f2, kind="stable")
    import construct_robot.core.groove_estimate as ge
    both = ge._seam_plate_extent
    try:                                                                    # sanity: the old (both sides pooled) reading
        ge._seam_plate_extent = lambda a, w, min_points=200: tuple(np.percentile(a, [0.2, 99.8]))
        with pytest.raises(GrooveEstimateError, match="starts on the plate"):
            check_scan_covers_ends(P2[order], f2[order], O)
    finally:
        ge._seam_plate_extent = both
    margins = check_scan_covers_ends(P2[order], f2[order], O)
    assert margins["plate_start_mm"] > 20
    stop = along > 0.19
    with pytest.raises(GrooveEstimateError, match="ends on the plate"):
        check_scan_covers_ends(P[keep & ~stop], f[keep & ~stop], O[:int(f[keep & ~stop].max()) + 1])
