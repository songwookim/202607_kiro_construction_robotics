"""Locate a filled H-beam opening from repeatable post-weld profile returns."""

import numpy as np


CAP_MODE = "filled_cap"
CAP_SURFACE_BELOW_LIP_M = .002
CAP_SURFACE_ABOVE_LIP_M = .003
CAP_MIN_OPENING_COVERAGE = .6


def cap_landing(points, rows, measured, aim_m, options):
    """Measure cap height at the registered station and taught transverse position."""
    from scan_l0.joint_rescan import joint_frame, landing_height

    origin, basis, _ = joint_frame(measured)
    along, across, normal = basis.T
    point = np.asarray(aim_m, dtype=float)
    aim = (point - origin) @ basis
    points, rows = np.asarray(points, dtype=float), np.asarray(rows)
    planes = measured["section_planes"]
    top = planes["top"]
    top_normal = np.asarray(top["N"])
    top_in_normal = float(top_normal @ normal)
    lip = origin + aim[0] * along
    lip += ((top["c"] - top_normal @ lip) / top_in_normal) * normal
    bounds = []
    for role in ("square", "bevel"):
        wall = planes[role]
        wall_normal = np.asarray(wall["N"])
        bounds.append(float((wall["c"] - wall_normal @ lip) / (wall_normal @ across)))
    low, high = sorted(bounds)
    width = high - low
    bin_m = options.lateral_bin_m
    if not np.isfinite(bounds).all() or width <= 2 * bin_m:
        raise ValueError("cap opening is narrower than the available lateral resolution")

    station = (points - origin) @ along
    height_above_lip = (points @ top_normal - top["c"]) / top_in_normal
    lateral = (points - origin) @ across
    near = (np.isfinite(points).all(axis=1) & (abs(station - aim[0]) <= options.station_half_width_m)
            & (height_above_lip >= -CAP_SURFACE_BELOW_LIP_M) & (height_above_lip <= CAP_SURFACE_ABOVE_LIP_M)
            & (lateral >= low) & (lateral <= high))
    points, rows, lateral = points[near], rows[near], lateral[near]
    if not len(points):
        raise ValueError("filled cap surface was not observed near this end")

    bins = np.floor((lateral - low) / bin_m).astype(np.int64)
    occupied = [b for b in np.unique(bins) if len(np.unique(rows[bins == b])) >= options.min_profiles]
    # One missing bin is permitted. The supported width still has to cover most of the opening.
    groups = np.split(occupied, np.flatnonzero(np.diff(occupied) > 2) + 1)
    bands = [group for group in groups if len(group) * bin_m >= CAP_MIN_OPENING_COVERAGE * width]
    if len(bands) != 1:
        raise ValueError("filled cap surface has no single profile-supported band across this end")
    band = bands[0]
    band_low = low + band[0] * bin_m
    band_high = min(high, low + (band[-1] + 1) * bin_m)
    centre = float((band_low + band_high) / 2.)
    if not band_low <= aim[1] <= band_high:
        raise ValueError("filled cap surface is missing at the taught lateral position")
    use = np.isin(bins, band)
    support = landing_height(points[use], rows[use], measured, point, options)
    support.update(method=CAP_MODE, lateral_shift_m=0.,
                   band_bounds_m=[float(band_low), float(band_high)], band_centre_m=centre,
                   opening_bounds_m=[low, high], supported_bins=len(band))
    return support
