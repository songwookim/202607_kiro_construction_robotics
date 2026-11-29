"""Cap-only localization from a continuous bead band and the surrounding plate.

The hidden groove section is a design prior, not a measurement. No previous
world position is copied. Only the reference bevel direction disambiguates sides.
"""
import numpy as np

from .groove_estimate import (DEFAULT_SPEC, GrooveEstimateError, _unit, _mode,
                             scan_axis, _robust_line_2d, _plate_ends, _check_line_reach)


STRIP_MM = 5.0
BIN_MM = 0.5


def _median_grid(a, x, h, a0, x0, na, nx):
    ia = np.floor((a - a0) / STRIP_MM).astype(int)
    ix = np.floor((x - x0) / BIN_MM).astype(int)
    valid = (ia >= 0) & (ia < na) & (ix >= 0) & (ix < nx) & np.isfinite(h)
    ids, values = ia[valid] * nx + ix[valid], h[valid]
    order = np.lexsort((values, ids))
    ids, values = ids[order], values[order]
    keys, start, count = np.unique(ids, return_index=True, return_counts=True)
    enough = count >= 8
    keys, start, count = keys[enough], start[enough], count[enough]
    grid = np.full(na * nx, np.nan)
    grid[keys] = (values[start + (count - 1) // 2] + values[start + count // 2]) / 2
    return grid.reshape(na, nx)


def _band_rows(evidence, threshold, a0, x0, opening, *, stacked=False):
    """Find the extent of one bead between observed plate flanks in each strip."""
    max_gap = opening / 2 if stacked else 2.5
    min_width = 0.6 * opening if stacked else 3.0
    max_width = (1.5 if stacked else 2.0) * opening
    rows = []
    ambiguous = 0
    for j, row in enumerate(evidence):
        idx = np.flatnonzero(row > threshold)
        groups = np.split(idx, np.flatnonzero(np.diff(idx) * BIN_MM > max_gap) + 1)
        candidates = []
        for group in groups:
            if len(group) < 4:
                continue
            left, right = int(group[0]), int(group[-1])
            width = (right - left + 1) * BIN_MM
            if not min_width <= width <= max_width or left < 12 or right + 12 >= len(row):
                continue
            # A near-flush band can have a flat middle. Require support at both
            # shoulders so an isolated far cell cannot turn one toe into a band.
            if stacked and max(group[1] - left, right - group[-2]) * BIN_MM > 2.5:
                continue
            flanks = (row[left-12:left-2], row[right+3:right+13])
            if any(np.count_nonzero(flank < threshold) < 8 for flank in flanks):
                continue
            candidates.append((x0 + (left + right + 1) * BIN_MM / 2, width))
        if len(candidates) == 1:
            rows.append([a0 + (j + .5) * STRIP_MM, *candidates[0]])
        elif len(candidates) > 1:
            ambiguous += 1
    return np.asarray(rows).reshape(-1, 3), ambiguous


def _band_line(rows, ambiguous, na):
    if len(rows) < max(12, .6 * na) or ambiguous > .2 * na:
        raise GrooveEstimateError(f"surface band: continuous unique band in {len(rows)}/{na} strips; {ambiguous} ambiguous")
    line, rms, good = _robust_line_2d(rows[:, 0], rows[:, 1], floor_mm=.3)
    coverage = float(good.sum() / na)
    if coverage < .6 or rms > .8 or np.ptp(rows[good, 0]) < .7 * na * STRIP_MM:
        raise GrooveEstimateError(f"surface band: inconsistent centre line (RMS {rms:.2f} mm, coverage {coverage:.0%})")
    return line, rms, good, coverage


def _stack_profiles(evidence, a0, rough_rows, *, repeated=False):
    """Combine nearby strips in the approximate seam direction to expose shallow toes."""
    na, nx = evidence.shape
    stations = a0 + (np.arange(na) + .5) * STRIP_MM
    # A strong but asymmetric signal can give a useful direction even when its
    # centre line fails the fit check. With sparse evidence use the scan axis.
    slope = 0.0
    if len(rough_rows) >= 12 and np.ptp(rough_rows[:, 0]) >= .7 * na * STRIP_MM:
        slope = _robust_line_2d(rough_rows[:, 0], rough_rows[:, 1], floor_mm=.3)[0][1]
    shifts = (stations - stations.mean()) * slope
    # The weak-edge search uses near-surface samples. Deep returns and spikes
    # cannot supply evidence for the edge of a nearly filled groove.
    near = np.where(evidence <= 3.0, evidence, np.nan)
    # Shift by whole cells to keep missing readings local to their original
    # bins. Interpolation would spread a reflection gap into nearby cells.
    columns = np.arange(nx) + np.rint(shifts[:, None] / BIN_MM).astype(int)
    shifted = np.take_along_axis(near, columns.clip(0, nx - 1), axis=1)
    shifted[(columns < 0) | (columns >= nx)] = np.nan
    stacked = np.full_like(shifted, np.nan)
    reach = 5 if repeated else 4
    for j in range(na):
        neighbours = shifted[max(0, j-reach):j+reach+1]
        seen = np.count_nonzero(np.isfinite(neighbours), axis=0) >= 3
        values = neighbours[:, seen]
        if repeated:
            # An oblique view can show a shoulder intermittently. Keep a level
            # corroborated by at least three strips even when the median is flat.
            finite = np.where(np.isfinite(values), values, -np.inf)
            stacked[j, seen] = np.partition(finite, -3, axis=0)[-3]
        else:
            stacked[j, seen] = np.nanmedian(values, axis=0)
    return stacked, slope, float(stations.mean())


def estimate_surface_band(points, frame_index, origins, *, reference, spec=None, up=None, cap_pass=3):
    spec = {**DEFAULT_SPEC, **(spec or {})}
    P, fi = np.asarray(points, float), np.asarray(frame_index, int)
    if len(P) < 1000 or not np.isfinite(P).all():
        raise GrooveEstimateError("surface band: insufficient / invalid cloud")
    n = _unit([0., 0., 1.] if up is None else up)
    u = _unit(scan_axis(origins) - (scan_axis(origins) @ n) * n)
    ref = np.median(P[::4], axis=0)
    # Fit the broad plate, iteratively removing bead/spatter. Sample only for
    # the plane fit; the band grid and both-end checks use the complete cloud.
    for _ in range(3):
        w = _unit(np.cross(n, u))
        basis = np.c_[u, w, n]
        Q = (P[::4] - ref) @ basis * 1000
        top = float(np.median(Q[:, 2])) if np.ptp(Q[:, 2]) < .25 else _mode(Q[:, 2], .25)
        keep = abs(Q[:, 2] - top) < 1.5
        A = np.c_[np.ones(len(Q)), Q[:, :2]]
        for _ in range(5):
            if keep.sum() < 500:
                raise GrooveEstimateError("surface band: broad plate plane not visible")
            c = np.linalg.lstsq(A[keep], Q[keep, 2], rcond=None)[0]
            r = Q[:, 2] - A @ c
            sigma = 1.4826 * np.median(abs(r[keep] - np.median(r[keep])))
            keep = abs(r) < max(.3, min(.8, 3 * sigma))
        n = _unit(basis @ [-c[1], -c[2], 1.])
        u = _unit(u - (u @ n) * n)
    # Keep the last fitted coordinates; convert the fitted centre line back
    # through this exact basis, so plane tilt is included once only.
    X = (P - ref) @ basis * 1000
    residual = X[:, 2] - (c[0] + c[1] * X[:, 0] + c[2] * X[:, 1])
    rms = float(np.sqrt(np.mean(r[keep] ** 2)))
    on = abs(residual) < max(.3, 3 * rms)
    alo, ahi = np.percentile(X[on, 0], [1, 99])
    xlo, xhi = np.percentile(X[on, 1], [.5, 99.5])
    a0, x0 = float(alo + 15), float(np.floor(xlo * 2) / 2)
    na, nx = int((ahi - alo - 30) // STRIP_MM), int((xhi - x0) // BIN_MM)
    if na < 12 or nx < 60:
        raise GrooveEstimateError("surface band: too little plate area")
    grid = _median_grid(X[:, 0], X[:, 1], residual, a0, x0, na, nx)
    opening = float(spec['root_gap_mm']) + float(spec['thickness_mm']) * np.tan(np.radians(spec['bevel_angle_deg']))
    # Remove smooth plate bow over a window wider than twice the design opening.
    # This is for detection only; cap height is fitted to the flanking material.
    radius = int(np.ceil(opening / BIN_MM)) + 4
    windows = np.lib.stride_tricks.sliding_window_view(grid, 2*radius+1, axis=1)
    background = np.full_like(grid, np.nan)
    background[:, radius:-radius] = np.nanmedian(windows, axis=2)
    detail = grid - background
    finite = detail[np.isfinite(detail)]
    if not len(finite):
        raise GrooveEstimateError("surface band: no visible surface inside the scan")
    noise_limit = 3 * 1.4826 * float(np.median(abs(finite - np.median(finite))))
    threshold = max(.35, noise_limit)
    evidence = abs(detail)
    rows, ambiguous = _band_rows(evidence, threshold, a0, x0, opening)
    detection = "individual_strips"
    try:
        line, line_rms, good, coverage = _band_line(rows, ambiguous, na)
        if np.median(rows[good, 2]) < .6 * opening:
            raise GrooveEstimateError("surface band: the strong trace is too narrow to locate both shoulders")
    except GrooveEstimateError as strip_error:
        threshold = max(.15, noise_limit)
        rough_rows = rows
        failures = [str(strip_error)]
        for repeated in (False, True):
            stacked, slope, station = _stack_profiles(evidence, a0, rough_rows, repeated=repeated)
            rows, ambiguous = _band_rows(stacked, threshold, a0, x0, opening, stacked=True)
            rows[:, 1] += (rows[:, 0] - station) * slope
            detection = "repeated_profiles" if repeated else "stacked_profiles"
            try:
                line, line_rms, good, coverage = _band_line(rows, ambiguous, na)
            except GrooveEstimateError as stack_error:
                failures.append(f"{detection}: {stack_error}")
            else:
                break
        else:
            raise GrooveEstimateError("; ".join(failures)) from None
    # Refit the plate around, but outside, the detected band. The far plate bow
    # and the bead itself must not tilt the local cap placement plane.
    lateral = Q[:, 1] - (line[0] + line[1] * Q[:, 0])
    flank = ((abs(lateral) > opening/2 + 3) & (abs(lateral) < opening/2 + 25)
             & (Q[:, 0] > a0) & (Q[:, 0] < a0 + na * STRIP_MM))
    keep = flank & (abs(Q[:, 2] - A @ c) < 2.)
    for _ in range(5):
        if keep.sum() < 500:
            raise GrooveEstimateError("surface band: flanking plate plane not visible")
        c = np.linalg.lstsq(A[keep], Q[keep, 2], rcond=None)[0]
        r = Q[:, 2] - A @ c
        sigma = 1.4826 * np.median(abs(r[keep] - np.median(r[keep])))
        keep = flank & (abs(r) < max(.3, min(.8, 3*sigma)))
    rms = float(np.sqrt(np.mean(r[keep]**2)))
    if rms > .3 or any(np.count_nonzero(keep & (lateral*sgn > 0)) < 200 for sgn in (-1, 1)):
        raise GrooveEstimateError("surface band: inconsistent flanking plate planes")
    n = _unit(basis @ [-c[1], -c[2], 1.])
    side_dot = float(w @ _unit(reference['bevel_world']))
    if abs(side_dot) < .8:
        raise GrooveEstimateError("surface band: reference bevel direction incompatible")
    side = 1 if side_dot > 0 else -1
    gap, depth = float(spec['root_gap_mm']), float(spec['thickness_mm'])
    bevel = opening - gap
    # Virtual original section under the band. Its opening centre equals the
    # observed band centre; this is a cap placement convention, NOT root truth.
    offset = side * (gap - bevel) / 2
    def point(a, lat, height=-depth):
        return ref + basis @ np.array([a, lat, c[0] + c[1]*a + c[2]*lat]) * .001 + n * height * .001
    c1 = point(0, line[0] + offset)
    ul = _unit(point(100, line[0] + 100*line[1] + offset) - c1)
    wl = _unit(np.cross(n, ul))
    s, e, spacing, ends = _plate_ends(P, fi, origins, c1, ul, wl, n, side, gap, depth, bevel)
    _check_line_reach(P, c1, ul, n, side, s, e, gap, bevel)
    cS, cE = c1 + ul * s * .001, c1 + ul * e * .001
    deviations = rows[good, 1] - (line[0] + line[1]*rows[good, 0])
    return dict(method="surface band (cap only; hidden section from design)", allowed_passes=[cap_pass],
                u=ul, w=wl, n=n, bevel_side="right" if side > 0 else "left", bevel_side_source="reference",
                reference=reference, S=cS, E=cE, corner1_S=cS, corner1_E=cE,
                corner2_S=cS-side*gap*.001*wl, corner2_E=cE-side*gap*.001*wl,
                length_mm=e-s, end_resolution_mm=spacing/2, sections=int(good.sum()), sections_skipped={},
                plate_rms_mm=rms, corner1_line_rms_mm=line_rms,
                root_line_bend_mm=dict(max_mm=float(max(abs(deviations))), lateral_mm=float(max(abs(deviations))), height_mm=0.),
                scan_skew_deg=float(np.degrees(np.arccos(np.clip(abs(ul @ u), 0, 1)))),
                end_side_difference_mm=[float(ends[0][i]-ends[1][i]) for i in (0, 1)],
                root_gap_mm=gap, depth_mm=depth, bevel_deg_from_vertical=float(spec['bevel_angle_deg']),
                root_gap_sections=0, root_gap_from_face=0, bevel_world=side*wl,
                section_source="design prior; original groove hidden by bead",
                unmeasured_dimensions=["root_gap_mm", "groove_depth_mm", "bevel_angle_deg"],
                surface_band=dict(detection=detection, coverage=coverage, centre_rms_mm=line_rms, threshold_mm=threshold,
                                  median_width_mm=float(np.median(rows[good, 2])), strip_count=na,
                                  ambiguous_strips=ambiguous, observed_centres_mm=rows.tolist(),
                                  inlier_mask=good.tolist(),
                                  observed_centres_world_m=[point(a, x, 0.).tolist() for a, x, _ in rows]))
