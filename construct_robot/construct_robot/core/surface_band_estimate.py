"""Cap-only localization from a continuous bead band and the surrounding plate.

The hidden groove section is a design prior, not a measurement. No previous
world position is copied. Only the reference bevel direction disambiguates sides.
"""
import numpy as np

from .groove_estimate import (DEFAULT_SPEC, GrooveEstimateError, _unit, _mode,
                             scan_axis, _robust_line_2d, _plate_ends, _check_line_reach)


def _median_grid(a, x, h, a0, x0, na, nx):
    ia = np.floor((a - a0) / 5.0).astype(int)
    ix = np.floor((x - x0) / 0.5).astype(int)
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


def estimate_surface_band(points, frame_index, origins, *, reference, spec=None, up=None):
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
    na, nx = int((ahi - alo - 30) // 5), int((xhi - x0) // .5)
    if na < 12 or nx < 60:
        raise GrooveEstimateError("surface band: too little plate area")
    grid = _median_grid(X[:, 0], X[:, 1], residual, a0, x0, na, nx)
    opening = float(spec['root_gap_mm']) + float(spec['thickness_mm']) * np.tan(np.radians(spec['bevel_angle_deg']))
    # Remove smooth plate bow over a window wider than twice the design opening.
    # This is for detection only; cap height is fitted to the flanking material.
    radius = int(np.ceil(opening / .5)) + 4
    windows = np.lib.stride_tricks.sliding_window_view(grid, 2*radius+1, axis=1)
    background = np.full_like(grid, np.nan)
    background[:, radius:-radius] = np.nanmedian(windows, axis=2)
    detail = grid - background
    finite = detail[np.isfinite(detail)]
    threshold = max(.35, 3 * 1.4826 * float(np.median(abs(finite - np.median(finite)))))
    rows = []
    ambiguous = 0
    for j, row in enumerate(detail):
        idx = np.flatnonzero(np.isfinite(row) & (abs(row) > threshold))
        groups = np.split(idx, np.flatnonzero(np.diff(idx) > 5) + 1)
        candidates = []
        for group in groups:
            if len(group) < 4:
                continue
            l, rgt = int(group[0]), int(group[-1])
            width = (rgt - l + 1) * .5
            if not 3 <= width <= 2 * opening or l < 12 or rgt + 12 >= nx:
                continue
            # A band must have flat observed plate on BOTH sides, not air/FOV.
            left, right = row[l-12:l-2], row[rgt+3:rgt+13]
            if any(np.count_nonzero(np.isfinite(v) & (abs(v) < threshold)) < 8 for v in (left, right)):
                continue
            candidates.append((x0 + (l + rgt + 1) * .25, width))
        if len(candidates) == 1:
            rows.append([a0 + (j + .5) * 5, *candidates[0]])
        elif len(candidates) > 1:
            ambiguous += 1
    if len(rows) < max(12, .6 * na) or ambiguous > .2 * na:
        raise GrooveEstimateError(f"surface band: continuous unique band in {len(rows)}/{na} strips; {ambiguous} ambiguous")
    rows = np.asarray(rows)
    line, line_rms, good = _robust_line_2d(rows[:, 0], rows[:, 1], floor_mm=.3)
    coverage = float(good.sum() / na)
    if coverage < .6 or line_rms > .8 or np.ptp(rows[good, 0]) < .7 * na * 5:
        raise GrooveEstimateError(f"surface band: inconsistent centre line (RMS {line_rms:.2f} mm, coverage {coverage:.0%})")
    # Refit the plate around, but outside, the detected band. The far plate bow
    # and the bead itself must not tilt the local cap placement plane.
    lateral = Q[:, 1] - (line[0] + line[1] * Q[:, 0])
    flank = ((abs(lateral) > opening/2 + 3) & (abs(lateral) < opening/2 + 25)
             & (Q[:, 0] > a0) & (Q[:, 0] < a0 + na*5))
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
    return dict(method="surface band (cap only; hidden section from design)", allowed_passes=[3],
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
                surface_band=dict(coverage=coverage, centre_rms_mm=line_rms, threshold_mm=threshold,
                                  median_width_mm=float(np.median(rows[good, 2])), strip_count=na,
                                  ambiguous_strips=ambiguous, observed_centres_mm=rows.tolist(),
                                  inlier_mask=good.tolist(),
                                  observed_centres_world_m=[point(a, x, 0.).tolist() for a, x, _ in rows]))
