"""KIRO groove estimator for a single-bevel 1G groove from one scan (pure numpy, no ROS).

The groove faces are flat: fit them as planes over the whole scanned length (robust, reflections at the inner
corners are rejected), then
  corner 1 (root) = bevel plane x bottom plane         corner 2 = bottom plane x vertical (90 deg) plane
  seam frame      u = corner-1 line (scan direction), n = plate-top normal, w = n x u
  ends S / E      first / last laser profile that still sees both plate tops next to the groove (the scan must
                  start and end off the plate, otherwise the end is not observed)
Positions in metres (World); the report uses mm.
"""

import numpy as np


class GrooveEstimateError(ValueError):
    pass


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def fit_plane(points, iterations=6, k=2.5, floor=0.02):
    """Robust plane: (centroid, unit normal, inlier mask, rms) - iteratively re-fitted on |residual| < k * MAD."""
    points = np.asarray(points, float)
    if len(points) < 30:
        raise GrooveEstimateError(f"too few points for a plane ({len(points)})")
    keep = np.ones(len(points), bool)
    for _ in range(iterations):
        c = points[keep].mean(axis=0)
        _u, _s, vt = np.linalg.svd(points[keep] - c, full_matrices=False)
        normal = vt[2]
        r = (points - c) @ normal
        s = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < max(k * s, floor)
    rms = float(np.sqrt(np.mean(((points[keep] - c) @ normal) ** 2)))
    return c, normal, keep, rms


def plane_line(p1, p2):
    """Intersection line of two planes (c, n): (point, unit direction)."""
    (c1, n1), (c2, n2) = p1, p2
    d = _unit(np.cross(n1, n2))
    A = np.array([n1, n2, d])
    b = np.array([n1 @ c1, n2 @ c2, d @ c1])
    return np.linalg.solve(A, b), d


def scan_axis(origins):
    """Travel axis of the recording, oriented along its first motion."""
    o = np.asarray(origins, float)
    c = o.mean(axis=0)
    _u, _s, vt = np.linalg.svd(o - c, full_matrices=False)
    u = vt[0]
    far = o[np.argmax(np.linalg.norm(o - o[0], axis=1))]          # robust to a standstill at the start
    if (far - o[0]) @ u < 0:
        u = -u
    return u


# the specimen (Hongik job groove_10T_1G "specimen" / "qc_targets"; the application reads the job file)
DEFAULT_SPEC = {"thickness_mm": 10.0, "bevel_angle_deg": 30.0, "root_gap_mm": 5.0, "weld_length_mm": 200.0}
DEFAULT_TOL = {"weld_length_mm": 1.0, "root_gap_mm": 0.5, "groove_depth_mm": 0.5, "bevel_angle_deg": 2.0}
LENGTH_AMBIGUOUS_MM = 5.0          # |length - design| above this: an end was not read correctly (the estimate is refused)


def _mode(values, step):
    values = np.asarray(values, float)
    edges = np.arange(values.min(), values.max() + step, step)
    hist, _ = np.histogram(values, bins=len(edges) - 1, range=(edges[0], edges[-1]))
    return float(edges[np.argmax(hist)] + step / 2.0)


def _ransac_line(pts, angle_range, rng, tol=0.15, iters=300):
    """Best line through 2D points (lateral, height) with its angle from horizontal in angle_range [deg]:
    (centre, unit direction, inlier fraction, rms) or None."""
    if len(pts) < 20:
        return None
    best = None
    best_count = 0
    x, y = pts.T
    for _ in range(iters):
        i, j = rng.choice(len(pts), 2, replace=False)
        d = pts[j] - pts[i]
        if np.hypot(*d) < 0.5:
            continue
        ang = np.degrees(np.arctan2(abs(d[1]), abs(d[0])))
        if not angle_range[0] <= ang <= angle_range[1]:
            continue
        nrm = np.array([-d[1], d[0]]) / np.hypot(*d)
        # Two coordinates only: avoid allocating an N x 2 residual matrix and
        # dispatching a BLAS product for every trial.
        inl = np.abs((x - x[i]) * nrm[0] + (y - y[i]) * nrm[1]) < tol
        count = np.count_nonzero(inl)
        if best is None or count > best_count:
            best = inl
            best_count = count
    if best is None or best_count < 15:
        return None
    q = pts[best]
    c = q.mean(axis=0)
    _u, _s, vt = np.linalg.svd(q - c, full_matrices=False)
    return c, vt[0], float(best.mean()), float(np.sqrt(np.mean(((q - c) @ vt[1]) ** 2)))


def _line_angle(line):
    d = line[1]
    return float(np.degrees(np.arctan2(abs(d[1]), abs(d[0]))))


def _cross(l1, l2):
    (c1, d1), (c2, d2) = l1[:2], l2[:2]
    t = np.linalg.solve(np.array([d1, -d2]).T, c2 - c1)
    return c1 + d1 * t[0]


def _sections(X, top, centre, spec, rng, length_mm=20.0):
    """Corners of each length_mm cross-section (X: along, lateral, height [mm] in a frame roughly along the seam).
    Every section finds its own plate top and groove position (the seam may run skewed to the frame / tilted)."""
    depth = spec["thickness_mm"]
    bevel_from_h = 90.0 - spec["bevel_angle_deg"]                # bevel face angle from the plate (60 deg)
    bevel_w = depth * np.tan(np.radians(spec["bevel_angle_deg"]))   # lateral width of the bevel face (5.8 mm)
    gap_d = spec["root_gap_mm"]
    band = (X[:, 2] > top - depth - 4.0) & (X[:, 2] < top + 4.0) & (np.abs(X[:, 1] - centre) < 35.0)
    X = X[band]
    a_lo, a_hi = np.percentile(X[np.abs(X[:, 1] - centre) < 12.0, 0], [1, 99])
    rows, skipped = [], {}

    def skip(reason):
        skipped[reason] = skipped.get(reason, 0) + 1
    for a0 in np.arange(a_lo, a_hi - 10.0, length_mm):
        sec = (X[:, 0] >= a0) & (X[:, 0] < a0 + length_mm)
        S3 = X[sec]
        S2 = S3[:, 1:3]
        if len(S2) < 200:
            skip("few points")
            continue
        near_top = np.abs(S2[:, 1] - top) < 3.0
        if near_top.sum() < 50:
            skip("no plate top")
            continue
        top_s = _mode(S2[near_top, 1], 0.25)
        deep = S2[(S2[:, 1] < top_s - 0.6 * depth) & (S2[:, 1] > top_s - depth - 3.0)]
        if len(deep) < 50:
            skip("no groove")
            continue
        c_loc = _mode(deep[:, 0], 1.0)
        bottom_s = _mode(deep[:, 1], 0.25)
        if not 0.7 * depth < top_s - bottom_s < 1.3 * depth:
            skip("depth")
            continue
        win = np.abs(S2[:, 0] - c_loc) < gap_d + bevel_w + 6.0
        bot_pts = S2[win & (np.abs(S2[:, 1] - bottom_s) < 1.0) & (np.abs(S2[:, 0] - c_loc) < gap_d + 2.0)]
        bot = _ransac_line(bot_pts, (0.0, 8.0), rng)
        walls = S2[win & (S2[:, 1] > bottom_s + 1.0) & (S2[:, 1] < top_s - 1.5)]
        bevel = _ransac_line(walls, (bevel_from_h - 12.0, bevel_from_h + 12.0), rng)
        if bot is None or bevel is None:
            skip("bottom" if bot is None else "bevel")
            continue
        c1 = _cross(bevel, bot)
        side = -1 if bevel[1][0] * bevel[1][1] < 0 else 1            # the bevel plate's side (where the bevel rises)
        # corner 2: the 90 deg face x bottom; where that face is hidden from the laser, the far end of the bottom
        nb = np.array([-bot[1][1], bot[1][0]])
        far = (bot_pts[:, 0] - c1[0]) * -side
        on_bot = (np.abs((bot_pts - bot[0]) @ nb) < 0.3) & (far > 0)
        gap_bottom = float(np.percentile(far[on_bot], 99.5)) if on_bot.sum() >= 10 else np.nan
        vert = _ransac_line(walls[(walls[:, 0] - c1[0]) * -side > 1.0], (80.0, 90.0), rng)
        c2 = _cross(vert, bot) if vert is not None else None
        gap = abs(c2[0] - c1[0]) if c2 is not None else np.nan
        if c2 is not None and (abs(gap - gap_d) > 3.0 or (np.isfinite(gap_bottom) and abs(gap - gap_bottom) > 1.0)):
            c2, gap = None, np.nan                                     # not this groove's 90 deg face
        gap_source = "face" if c2 is not None else None
        if c2 is None and np.isfinite(gap_bottom) and abs(gap_bottom - gap_d) <= 3.0:
            gap, gap_source = gap_bottom, "bottom end"
            c2 = np.array([c1[0] - side * gap, bot[0][1] + (c1[0] - side * gap - bot[0][0]) * bot[1][1] / bot[1][0]])
        rel = S2[:, 0] - c1[0]
        on_top = (np.abs(S2[:, 1] - top_s) < 1.0) & (np.abs(rel) < 25.0)
        tb = on_top & (rel * side > bevel_w + 1.5)
        tv = on_top & (rel * -side > (gap if np.isfinite(gap) else gap_d) + 1.5)
        if tb.sum() < 20 or tv.sum() < 20:
            skip("plate tops")
            continue
        rows.append({"along": a0 + length_mm / 2.0, "c1": c1, "c2": c2, "side": side, "gap": gap, "gap_source": gap_source,
                     "depth": 0.5 * (np.median(S2[tb, 1]) + np.median(S2[tv, 1])) - c1[1],
                     "bevel_deg": 90.0 - _line_angle(bevel), "bottom_rms": bot[3], "bevel_rms": bevel[3],
                     "bevel_inliers": bevel[2], "top_points": S3[tb | tv]})
    return rows, skipped


def _line3d(rows_mm, ref, basis, u_hint):
    """Robust 3D line through section corners (along, lateral, height [mm] in the frame basis) -> World."""
    pts_w = ref + rows_mm @ basis.T * 1e-3
    keep = np.ones(len(pts_w), bool)
    for _ in range(3):
        c = pts_w[keep].mean(axis=0)
        _u, _s, vt = np.linalg.svd(pts_w[keep] - c, full_matrices=False)
        d = vt[0] if vt[0] @ u_hint > 0 else -vt[0]
        r = np.linalg.norm(np.cross(pts_w - c, d), axis=1)
        keep = r < max(3 * np.median(r), 0.0003)
    return c, d, float(np.sqrt(np.mean(r[keep] ** 2)))


def _profile_medians(values, frame_index):
    """Exact per-profile medians, visiting each point once rather than masking the whole cloud per profile."""
    values, index = np.asarray(values), np.asarray(frame_index)
    if not len(index):
        return np.empty(0, dtype=float)
    if np.any(index[1:] < index[:-1]):
        order = np.argsort(index, kind="stable")
        values, index = values[order], index[order]
    starts = np.r_[0, np.flatnonzero(index[1:] != index[:-1]) + 1]
    stops = np.r_[starts[1:], len(index)]
    return np.asarray([np.median(values[a:b]) for a, b in zip(starts, stops)])


def plate_up(optical_axes, points=None, *, fit_horizontal=False):
    """Estimate the outward plate normal, using World +Z as the default seed for a downward scan."""
    axis = _unit(np.asarray(optical_axes, float).reshape(-1, 3).mean(axis=0))
    horizontal = abs(axis[2]) > 0.7
    guess = np.array([0.0, 0.0, 1.0]) if horizontal else -axis
    if points is None or (horizontal and not fit_horizontal):
        return guess
    # RANSAC: the plane with the most points within 0.5 mm among normals within 25 deg of the guess (a band around
    # the tilted guess plane would only reproduce the guess)
    P = np.asarray(points, float)
    P = P[:: max(1, len(P) // 60000)]
    if len(P) < 3:
        return guess
    rng = np.random.default_rng(0)
    best, best_count, anchor = guess, 0, None
    min_dot = np.cos(np.radians(25.0))
    for _ in range(400):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = _unit(n)
        n = n if n @ guess > 0 else -n
        if n @ guess < min_dot:
            continue
        count = np.count_nonzero(np.abs(np.einsum("ij,j->i", P, n) - a @ n) < 5e-4)
        if count > best_count:
            best, best_count, anchor = n, count, a
    if best_count < 3:
        return guess
    inliers = P[np.abs(np.einsum("ij,j->i", P, best) - anchor @ best) < 5e-4]
    n = np.linalg.svd(inliers - inliers.mean(axis=0), full_matrices=False)[2][2]
    return n if n @ guess > 0 else -n


def _plate_ends(P, fi, origins, c1_point, u, w, n, side, gap, plate_h, bevel_w, *, top_band_mm=1.0):
    """Seam ends along u [mm from c1_point]: where the plate tops beside the groove start / stop on each side (a skewed
    laser line does not shift it). The scan must start and end off the plate, otherwise that end is not observed.
    Returns (a_s, a_e, profile spacing, [(start, end) bevel side, (start, end) 90 deg side])."""
    Y = (P - c1_point) @ np.c_[u, w, n] * 1e3
    frame_along = _profile_medians(Y[:, 0], fi)
    scan_first, scan_last = float(frame_along.min()), float(frame_along.max())
    # Frames that saw nothing still moved the laser line on (3G: above the standing plate there is only air, out of
    # the sensor's range). Their line position = the optical origin along the seam + the median origin-to-line offset
    # of the frames with points; they count as scanned past the plate end.
    O = np.asarray(origins, float)
    seen = np.unique(fi)
    empty_last = empty_first = None
    if O.ndim == 2 and len(O) > int(seen.max()):
        o_along = (O - c1_point) @ u * 1e3
        offset = float(np.median(frame_along - o_along[seen]))
        empty = np.setdiff1d(np.arange(len(O)), seen)
        if len(empty):
            line = o_along[empty] + offset
            empty_first, empty_last = float(line.min()), float(line.max())
    ends = []
    for lo, hi, sign in ((bevel_w + 2.0, bevel_w + 12.0, side), (gap + 2.0, gap + 12.0, -side)):   # bevel / 90 deg plate
        rel = Y[:, 1] * sign
        sel = (rel > lo) & (rel < hi) & (np.abs(Y[:, 2] - plate_h) < top_band_mm)
        if sel.sum() < 200:
            raise GrooveEstimateError("too few plate-top points next to the groove")
        ends.append((np.percentile(Y[sel, 0], 0.2), np.percentile(Y[sel, 0], 99.8)))
    a_s = float(np.mean([e[0] for e in ends]))
    a_e = float(np.mean([e[1] for e in ends]))
    spacing = float(np.median(np.diff(np.sort(frame_along))))
    # empty frames count only beyond the last / before the first frame with points (never inside the plate)
    if empty_last is not None and empty_last > scan_last:
        scan_last = empty_last
    if empty_first is not None and empty_first < scan_first:
        scan_first = empty_first
    if a_s - scan_first < 2.0:
        raise GrooveEstimateError("the scan starts on the plate: teach the scan start (C) further past the plate end")
    if scan_last - a_e < 2.0:
        raise GrooveEstimateError("the scan ends on the plate: teach the scan end (D) further past the plate end")
    return a_s, a_e, spacing, ends


def _locked_bevel_side(w, bevel_world):
    projection = float(w @ _unit(bevel_world))
    if abs(projection) < 1e-6:
        raise GrooveEstimateError("the reference bevel direction is not across the measured seam")
    return 1 if projection > 0.0 else -1


def estimate_groove(points, frame_index, origins, *, spec=None, depth_mm=None, min_plate_points=40, up=None,
                    locked_bevel_world=None, plate_surface=None):
    """Groove geometry of one scan. points (N, 3) World m, frame_index (N,), origins (F, 3) optical origins;
    spec: the specimen (DEFAULT_SPEC keys) - its bevel angle / depth / root gap set the search windows.
    up: the plate normal toward the sensor (default World +Z = 1G; plate_up() for any orientation, e.g. 3G)."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    if depth_mm is not None:
        spec["thickness_mm"] = float(depth_mm)
    P = np.asarray(points, float)
    fi = np.asarray(frame_index, int)
    up = np.array([0.0, 0.0, 1.0]) if up is None else _unit(up)
    ref = P.mean(axis=0)
    rng = np.random.default_rng(0)
    u_axis = scan_axis(origins)
    u0 = u_axis
    if plate_surface is not None:
        ref, up = plate_surface
        u0 = _unit(u_axis - (u_axis @ up) * up)
    # two rounds: the scan axis may run a few degrees off the seam - the second round works in a frame along the
    # root line found in the first, so the groove stays put in the cross-sections
    for _round in range(2):
        w0 = _unit(np.cross(up, u0))
        n0 = np.cross(u0, w0)
        basis = np.c_[u0, w0, n0]
        X = (P - ref) @ basis * 1e3                                  # along, lateral, height [mm]
        top = _mode(X[:, 2], 0.5) if plate_surface is None else 0.0
        deep = X[(X[:, 2] < top - 0.6 * spec["thickness_mm"]) & (X[:, 2] > top - spec["thickness_mm"] - 3.0)]
        if len(deep) < 100:
            raise GrooveEstimateError("no groove found (no points about one groove depth below the plates)")
        centre = _mode(deep[:, 1], 1.0) if plate_surface is None else 0.0
        rows, skipped = _sections(X, top, centre, spec, rng)
        if len(rows) < 3:
            raise GrooveEstimateError(f"the root corner was found in only {len(rows)} sections (skipped: {skipped})")
        sides = [r["side"] for r in rows]
        side = (max(set(sides), key=sides.count) if locked_bevel_world is None else
                _locked_bevel_side(w0, locked_bevel_world))
        used = [r for r in rows if r["side"] == side]
        if locked_bevel_world is not None and len(used) < 3:
            raise GrooveEstimateError(f"only {len(used)} groove sections match the locked reference bevel side")
        C1 = np.array([[r["along"], r["c1"][0], r["c1"][1]] for r in used])
        c1_point, u, c1_rms = _line3d(C1, ref, basis, u_axis)
        u0 = _unit(u - (u @ up) * up)
    bevel_side = "left" if side < 0 else "right"
    # straightness of the root line (a bent / warped specimen): section corners off the fitted line, lateral and
    # height separately; the robust fit's outlier sections (misread corners) are left out like in the fit
    C1w = ref + C1 @ basis.T * 1e-3 - c1_point
    off = C1w - np.outer(C1w @ u, u)
    dist = np.linalg.norm(off, axis=1)
    inl = dist < max(3 * np.median(dist), 0.0003)
    n_up = _unit(up - (up @ u) * u)
    bend = {"max_mm": float(dist[inl].max() * 1e3),
            "lateral_mm": float(np.abs(off[inl] @ np.cross(n_up, u)).max() * 1e3),
            "height_mm": float(np.abs(off[inl] @ n_up).max() * 1e3)}
    # plate normal from the plate tops next to the groove; w = n x u
    tops_w = ref + np.vstack([r["top_points"] for r in used]) @ basis.T * 1e-3
    _c, n_plate, _keep, plate_rms = fit_plane(tops_w)
    n_plate = n_plate if n_plate @ up > 0 else -n_plate
    n = _unit(n_plate - (n_plate @ u) * u)
    w = np.cross(n, u)
    C2 = [[r["along"], r["c2"][0], r["c2"][1]] for r in used if r["c2"] is not None]
    c2 = _line3d(np.array(C2), ref, basis, u_axis) if len(C2) >= 3 else None
    gaps = [r["gap"] for r in used if r["gap_source"] == "face"]          # the 90 deg face seen; else the bottom end
    gaps = gaps if len(gaps) >= 3 else [r["gap"] for r in used if np.isfinite(r["gap"])]
    depths = [r["depth"] for r in used]

    # ends: where the plate tops next to the groove start / stop, from the points of each side (a skewed laser line
    # does not shift it); the scan must start and end off the plate, otherwise that end is not observed
    plate_h = float(np.median(depths))
    gap = float(np.median(gaps)) if gaps else spec["root_gap_mm"]
    bevel_w = plate_h * np.tan(np.radians(spec["bevel_angle_deg"]))
    a_s, a_e, spacing, ends = _plate_ends(P, fi, origins, c1_point, u, w, n, side, gap, plate_h, bevel_w)

    def on_line(line, a_mm):
        p, d = line
        t = ((c1_point + u * a_mm * 1e-3) - p) @ d
        return p + d * t

    out = {"u": u, "w": w, "n": n, "bevel_side": bevel_side,
           "bevel_side_source": "locked_reference" if locked_bevel_world is not None else "groove sections",
           "S": on_line((c1_point, u), a_s), "E": on_line((c1_point, u), a_e),
           "corner1_S": on_line((c1_point, u), a_s), "corner1_E": on_line((c1_point, u), a_e),
           "length_mm": a_e - a_s, "end_resolution_mm": spacing / 2.0,
           "sections": len(used), "sections_skipped": skipped, "sections_other_side": len(rows) - len(used),
           "corner1_line_rms_mm": c1_rms * 1e3, "root_line_bend_mm": bend, "plate_rms_mm": plate_rms * 1e3,
           "scan_skew_deg": float(np.degrees(np.arccos(min(1.0, abs(u_axis @ _unit(u - (u @ up) * up)))))),
           "end_side_difference_mm": (float(ends[0][0] - ends[1][0]), float(ends[0][1] - ends[1][1])),
           "bottom_rms_mm": float(np.median([r["bottom_rms"] for r in used])),
           "bevel_rms_mm": float(np.median([r["bevel_rms"] for r in used])),
           "bevel_deg_from_vertical": float(np.median([r["bevel_deg"] for r in used])), "depth_mm": plate_h,
           "root_gap_sections": len(gaps),
           "root_gap_from_face": sum(r["gap_source"] == "face" for r in used)}
    if gaps:
        out["root_gap_mm"] = gap
    if c2 is not None:
        out["corner2_S"], out["corner2_E"] = on_line(c2[:2], a_s), on_line(c2[:2], a_e)
    return out


# ---- whole-specimen model fit (operator 2026-11-12, 3G): the groove interior may be hidden from the laser or already
# partly filled by beads, but the specimen is known exactly. Its pose comes from what welding leaves visible - the plate
# tops (plane), the two groove-opening top edges (straight, parallel: seam direction, i.e. any turn about the plate
# normal, and the lateral position) and the plate ends (position along the seam) - and the root corners follow from
# the design section (thickness, bevel angle) under the opening edges. The interior is not needed.
MODEL_ON_PLATE_MM = 0.6            # plate-top points: within this of the fitted top plane
MODEL_MIN_RUN_MM = 2.0             # plate top on each side of an opening: at least this wide (contiguous)
MODEL_MIN_EDGE_PROFILES = 50
MODEL_OPENING_TOLERANCE_MM = 1.2   # measured opening vs design (root gap + bevel width): larger = not this groove
MODEL_MIN_EDGE_COVERAGE = 0.6      # both opening edges seen over at least this fraction of the seam length
MODEL_MAX_EDGE_RMS_MM = 0.25       # straight-line fit of each edge (a bead / spatter edge is ragged)
STRAIGHT_EDGE_OPEN_DEPTH_MM = 1.5  # a straight opening edge anchors a P2 rescan only over an open groove (not a bead)
MODEL_SIDE_RATIO = 1.5             # bevel-side vote: the stronger side must have this many times the other's points


def _robust_line_2d(a, l, iterations=5, floor_mm=0.15):
    """lateral = c0 + c1 * along, iteratively re-fitted on |residual| < 3 MAD: (coefficients, rms, inlier mask)."""
    keep = np.ones(len(a), bool)
    for _ in range(iterations):
        coef = np.linalg.lstsq(np.c_[np.ones(keep.sum()), a[keep]], l[keep], rcond=None)[0]
        r = l - (coef[0] + coef[1] * a)
        s = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < max(3.0 * s, floor_mm)
    return coef, float(np.sqrt(np.mean(r[keep] ** 2))), keep


def _exposed_lip(X, fi, residual, profiles, guide, outward, face_tangent, limits):
    """Intersect an exposed wall of the design inclination with its own flat shoulder, profile by profile (mm)."""
    if np.any(fi[1:] < fi[:-1]):
        order = np.argsort(fi, kind="stable")
        X, residual, fi = X[order], residual[order], fi[order]
    starts = np.searchsorted(fi, profiles)
    stops = np.searchsorted(fi, profiles, side="right")
    lips = []
    for start, stop in zip(starts, stops):
        along, lat = X[start:stop, :2].T
        height = residual[start:stop]
        guide_lat = guide[0] + guide[1] * along
        outside = outward * (lat - guide_lat)
        flank = (outside > 2.) & (outside < 10.) & (np.abs(height) < 1.5)
        if flank.sum() < 8 or np.ptp(outside[flank]) < MODEL_MIN_RUN_MM:
            continue
        top = np.median(height[flank])
        depth = top - height
        # Extrapolate each face sample back to the local top. A bead toe can terminate
        # the shoulder but will generally not support the wall inclination through depth.
        intercept = lat + outward * face_tangent * depth
        face = (depth > .5) & (depth < 3.5) & (np.abs(intercept - guide_lat) < 2.5)
        if face.sum() < 5:
            continue
        keep = face & (np.abs(intercept - np.median(intercept[face])) < .35)
        if keep.sum() < max(5, .75 * face.sum()) or np.ptp(depth[keep]) < 1.5:
            continue
        if len(np.unique(np.floor(depth[keep] / .5))) < 4:
            continue
        dz = depth[keep] - depth[keep].mean()
        if abs(dz @ (intercept[keep] - intercept[keep].mean())) > .15 * (dz @ dz):
            continue
        lip = np.median(intercept[keep])
        shoulder = outward * (lat - lip)
        close = (shoulder >= 0.) & (shoulder < MODEL_MIN_RUN_MM) & (np.abs(depth) < .35)
        station = along[keep].mean()
        if (limits[0] <= station <= limits[1] and close.sum() >= 5 and
                shoulder[close].min() < .45 and np.ptp(shoulder[close]) > 1.):
            # The original square-wall contacts and the design section use the fitted
            # common plate plane. Intersect the observed face with that same datum.
            lips.append((station, lip - outward * face_tangent * top, top))
    if len(lips) < MODEL_MIN_EDGE_PROFILES:
        return None
    a, lat, height = np.asarray(lips).T
    line, rms, keep = _robust_line_2d(a, lat)
    if keep.sum() < max(MODEL_MIN_EDGE_PROFILES, .75 * len(lips)):
        return None
    level = np.median(height[keep])
    delta = lat[keep] - (line[0] + line[1] * a[keep])
    dz = height[keep] - level
    scatter = np.hypot(delta, dz)
    total_rms = float(np.sqrt(np.mean(scatter ** 2)))
    if not np.isfinite(total_rms) or total_rms > MODEL_MAX_EDGE_RMS_MM:
        return None
    # Demand support at both ends and through the interior. Repeated profiles in
    # the outbound/return recording occupy the same spatial bin.
    bins = max(4, int(np.ceil((limits[1] - limits[0]) / 5.)))
    occupied = np.histogram(a[keep], bins=bins, range=limits)[0] > 0
    if min(part.mean() for part in np.array_split(occupied, 4)) < MODEL_MIN_EDGE_COVERAGE:
        return None
    bend = {"max_mm": float(scatter.max()), "lateral_mm": float(np.abs(delta).max()),
            "height_mm": float(np.abs(dz).max())}
    return line, bend, {"profiles": int(keep.sum()), "coverage": float(occupied.mean()),
                        "lateral_rms_mm": rms, "rms_mm": total_rms, "local_top_offset_mm": float(level)}


def _opening_edge_points(X, fi, on, opening_mm):
    """Per profile, the plate-top points bounding the groove opening: (left index, right index) arrays. A profile
    counts only with exactly one gap of 0.6..1.5 x the design opening between plate-top runs at least
    MODEL_MIN_RUN_MM wide (beads / spatter on the plate or in the opening do not form such a gap)."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return idx, idx
    prof = fi[idx]
    lat = X[idx, 1]
    grouped = not np.any(prof[1:] < prof[:-1])
    if not grouped:
        order = np.lexsort((lat, prof))
        idx, prof, lat = idx[order], prof[order], lat[order]
    profile_breaks = prof[1:] != prof[:-1]
    bounds = np.r_[0, np.flatnonzero(profile_breaks) + 1, len(idx)]
    if grouped:
        # A recording already groups points by profile. Sort inside each laser line only.
        for start, stop in zip(bounds[:-1], bounds[1:]):
            order = np.argsort(lat[start:stop], kind="stable")
            idx[start:stop] = idx[start:stop][order]
            lat[start:stop] = lat[start:stop][order]
    steps = np.diff(lat)
    lo, hi = 0.6 * opening_mm, 1.5 * opening_mm
    gaps = np.flatnonzero((steps > lo) & (steps < hi) & ~profile_breaks)
    profile = np.searchsorted(bounds[1:], gaps, side="right")
    gaps = gaps[np.diff(bounds)[profile] >= 50]
    # Each candidate needs a continuous run of plate points on both sides in the same profile.
    breaks = np.flatnonzero((steps > 1.0) | profile_breaks)
    left = np.r_[-1, breaks][np.searchsorted(breaks, gaps)] + 1
    right = np.r_[breaks, len(idx) - 1][np.searchsorted(breaks, gaps, side="right")]
    gaps = gaps[(lat[gaps] - lat[left] > MODEL_MIN_RUN_MM) & (lat[right] - lat[gaps + 1] > MODEL_MIN_RUN_MM)]
    _, group, counts = np.unique(prof[gaps], return_inverse=True, return_counts=True)
    gaps = gaps[counts[group] == 1]
    return idx[gaps], idx[gaps + 1]


def bare_plate_surface(points, frame_index, optical, spec):
    """Locate the top plane at the bare groove from profiles showing two shoulders and a root floor."""
    P, fi = np.asarray(points), np.asarray(frame_index)
    if np.any(fi[1:] < fi[:-1]):
        order = np.argsort(fi, kind="stable")
        P, fi = P[order], fi[order]
    # The initial normal only levels each individual laser line. Its absolute height can be on the table.
    normal = plate_up(optical[:, :3, 2], P, fit_horizontal=True)
    along = scan_axis(optical[:, :3, 3])
    across = _unit(np.cross(normal, along))
    basis = np.c_[along, across, normal]
    depth = spec["thickness_mm"]
    opening = spec["root_gap_mm"] + depth * np.tan(np.radians(spec["bevel_angle_deg"]))
    starts = np.r_[0, np.flatnonzero(fi[1:] != fi[:-1]) + 1, len(fi)]
    flanks = []
    profiles = len(starts) - 1
    for j in np.linspace(0, profiles - 1, min(160, profiles), dtype=int):
        line = P[starts[j]:starts[j + 1]]
        if len(line) < 50:
            continue
        X = (line - line[0]) @ basis * 1e3
        z = X[:, 2]
        if np.ptp(z) < depth * 0.7:
            continue
        top = _mode(z, 0.5)
        on = np.abs(z - top) < MODEL_ON_PLATE_MM
        left, right = _opening_edge_points(X, fi[starts[j]:starts[j + 1]], on, opening)
        if not len(left):
            continue
        x = X[:, 1]
        lo, hi = x[left[0]], x[right[0]]
        floor = (x > lo) & (x < hi) & (np.abs(z - (top - depth)) < 1.5)
        if not floor.any() or np.ptp(x[floor]) < 0.4 * spec["root_gap_mm"]:
            continue
        # Equal weight per shoulder and per profile, regardless of return density.
        for shoulder in ((x <= lo) & (x >= lo - 4.0), (x >= hi) & (x <= hi + 4.0)):
            flanks.append(np.median(line[on & shoulder], axis=0))
    if len(flanks) < 30:
        raise GrooveEstimateError("too few profiles show both plate shoulders and the bare groove floor")
    flanks = np.asarray(flanks)
    centre, up, keep, rms = fit_plane(flanks, floor=MODEL_ON_PLATE_MM * 1e-3)
    if (np.count_nonzero(keep) < max(30, 0.7 * len(flanks)) or rms > MODEL_ON_PLATE_MM * 1e-3
            or abs(up @ normal) < np.cos(np.radians(25.0))
            or np.ptp(flanks[keep] @ along) * 1e3 < 2.0 * opening):
        raise GrooveEstimateError("the groove shoulders do not define a consistent plate plane")
    return centre, up if up @ normal > 0 else -up


def _check_line_reach(P, c1_point, u_line, n, side, a_s, a_e, gap, bevel_w):
    """The plate ends are where the plate tops beside the groove stop - only if the laser line still reaches past that
    band there (a turned specimen drifts across the line: its end would be read where it leaves the line)."""
    Yl = (P - c1_point) @ np.c_[u_line, _unit(np.cross(n, u_line)), n] * 1e3
    for name, a_end, sign_in in (("S", a_s, 1.0), ("E", a_e, -1.0)):
        near_end = ((Yl[:, 0] - a_end) * sign_in > 0.5) & ((Yl[:, 0] - a_end) * sign_in < 5.0)
        if near_end.sum() < 50:
            raise GrooveEstimateError(f"no scan points just inside the {name} end")
        rel = Yl[near_end, 1] * side
        reach = {"bevel": float(np.percentile(rel, 99.5)) - (bevel_w + 12.0),
                 "90 deg": float(-np.percentile(rel, 0.5)) - (gap + 12.0)}
        short = {k: v for k, v in reach.items() if v < 2.0}
        if short:
            raise GrooveEstimateError(f"at the {name} end the laser line does not reach past the {'/'.join(short)} plate "
                                      "beside the groove (turned / shifted specimen out of the line): centre the scan "
                                      "on the groove")


# The laser line's end (sensor field of view) as the angle atan(x / z) in the optical frame, measured 2026-11-12 on 20
# 3G scans at 310..460 mm (the line ran onto the plate past both ends): (angle at 362 mm [deg], change per mm).
LASER_FAN_DEG = {-1: (11.97, -0.0050), +1: (12.49, -0.0042)}


def laser_fan_margin_mm(points_optical):
    """How far inside the laser line's end [mm] each point (optical frame, m) lies (negative: at / past the end)."""
    p = np.asarray(points_optical, float) * 1e3
    side = np.where(p[:, 0] < 0.0, -1, 1)
    base = np.array([LASER_FAN_DEG[int(s)][0] for s in side])
    slope = np.array([LASER_FAN_DEG[int(s)][1] for s in side])
    limit = np.radians(base + slope * (p[:, 2] - 362.0))
    return p[:, 2] * np.tan(limit) - np.abs(p[:, 0])


OUTER_EDGE_MIN_FROM_GROOVE_MM = 40.0   # a plate outer side edge lies far beyond the opening (not a bead / spatter break)
OUTER_EDGE_FOV_MARGIN_MM = 3.0         # ... and inside the laser line (the line's end is not an edge)
OUTER_EDGE_MAX_RMS_MM = 0.3


def _outer_plate_edge(X, fi, on, side, min_lat, a_range, fan_margin):
    """The bevel plate's outer side edge (operator 2026-11-12: the scan sees it with the groove; welding never
    reaches it): per profile the outermost plate-top point (on the bevel side, lat * side > min_lat) that has a dense
    plate behind it, inside the laser line (fan_margin(point indices) -> mm inside the line's end); a straight line
    over the profiles. (coef lat = c0 + c1 * along, rms, coverage, profiles) or None when it is not seen."""
    rel_all = X[:, 1] * side
    idx = np.flatnonzero(on & (rel_all > min_lat))
    if len(idx) < 1000:
        return None
    idx = idx[np.lexsort((-rel_all[idx], fi[idx]))]                 # per profile, outermost first
    prof = fi[idx]
    starts = np.r_[0, np.flatnonzero(np.diff(prof)) + 1]
    stops = np.r_[starts[1:], len(idx)]
    chosen = []
    for a, b in zip(starts, stops):
        if b - a < 20:
            continue
        r = rel_all[idx[a:a + 20]]
        # a contiguous plate behind it (no step > 2 mm over the next 20 points)
        if np.max(-np.diff(r)) < 2.0:
            chosen.append(idx[a])
    if len(chosen) < MODEL_MIN_EDGE_PROFILES:
        return None
    chosen = np.asarray(chosen, int)
    # not the line's end: the plate would simply continue past it
    chosen = chosen[fan_margin(chosen) > OUTER_EDGE_FOV_MARGIN_MM]
    if len(chosen) < MODEL_MIN_EDGE_PROFILES:
        return None
    coef, rms, keep = _robust_line_2d(X[chosen, 0], X[chosen, 1])
    along = X[chosen[keep], 0]
    bins = np.unique(np.floor(along[(along > a_range[0]) & (along < a_range[1])] / 5.0))
    coverage = min(1.0, float(len(bins) * 5.0 / max(a_range[1] - a_range[0], 1.0)))
    if rms > OUTER_EDGE_MAX_RMS_MM or coverage < MODEL_MIN_EDGE_COVERAGE:
        return None
    return coef, rms, coverage, int(keep.sum())


def _fan_margin_function(P, fi, optical_frames):
    if optical_frames is None:
        return None
    T = np.asarray(optical_frames, float)

    def margin(indices):
        Ti = np.linalg.inv(T[fi[indices]])
        local = np.einsum("nij,nj->ni", Ti[:, :3, :3], P[indices]) + Ti[:, :3, 3]
        return laser_fan_margin_mm(local)
    return margin


def estimate_groove_model(points, frame_index, origins, *, spec=None, up=None, bevel_side=None, optical_frames=None,
                          reference_bevel_world=None, reference_opening_mm=None, locked_bevel_world=None,
                          opening_tolerance_mm=MODEL_OPENING_TOLERANCE_MM, use_design_section=False,
                          plate_top_point=None, recover_exposed_lip=False, fixed_top_plane=False):
    """Groove of one scan from the specimen model (see above); the same keys as estimate_groove (S / E, corner1_* /
    corner2_*, u / w / n, bevel_side, length_mm, root_gap_mm, ...) plus "method": "specimen model", the opening
    and edge fit. corner 1 = the bevel-side opening edge moved by the design bevel width toward the 90 deg face and
    the design thickness below the plate top; corner 2 = under the 90 deg side edge; root_gap_mm = the measured
    opening - the design bevel width. bevel_side ("left" / "right" in this scan's w): used only when the groove
    walls do not show which edge is the bevel (e.g. filled to the top). optical_frames (F, 4, 4) World <- optical per
    profile: needed to tell the bevel plate's outer edge from the laser line's end ("bevel_plate_edge"; None without).
    With use_design_section, the opening edges locate the plates and their ends. The square-wall edge anchors the
    design section; bead or edge visibility cannot change its width. For a P2 rescan, recover_exposed_lip
    can anchor that section to an independently verified square or bevel face when the opening fit fails."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    P = np.asarray(points, float)
    fi = np.asarray(frame_index, int)
    up = np.array([0.0, 0.0, 1.0]) if up is None else _unit(up)
    t = float(spec["thickness_mm"])
    tan_bevel = np.tan(np.radians(spec["bevel_angle_deg"]))
    bevel_w = t * tan_bevel
    design_opening = float(spec["root_gap_mm"]) + bevel_w
    expected_opening = (design_opening if use_design_section or reference_opening_mm is None else
                        float(reference_opening_mm))
    if not np.isfinite(expected_opening) or expected_opening <= bevel_w:
        raise GrooveEstimateError("the reference opening is incompatible with the specimen section")
    # the last plate-top point before a 60 deg bevel lies up to MODEL_ON_PLATE_MM / tan(60) inside the true edge;
    # the 90 deg face drops at once
    bevel_edge_bias = MODEL_ON_PLATE_MM * tan_bevel
    ref = P.mean(axis=0) if plate_top_point is None else np.asarray(plate_top_point, float)
    u = scan_axis(origins)
    u = _unit(u - (u @ up) * up)
    n = up
    if fixed_top_plane and plate_top_point is None:
        raise GrooveEstimateError("the measured shoulder plane needs a point and a normal")
    for _round in range(0 if fixed_top_plane else 3):
        w = _unit(np.cross(n, u))
        basis = np.c_[u, w, n]
        X = (P - ref) @ basis * 1e3
        top = _mode(X[:, 2], 0.25) if plate_top_point is None else 0.0
        near = np.abs(X[:, 2] - top) < 1.5
        coef = np.linalg.lstsq(np.c_[np.ones(near.sum()), X[near, 0], X[near, 1]], X[near, 2], rcond=None)[0]
        resid = X[:, 2] - (coef[0] + coef[1] * X[:, 0] + coef[2] * X[:, 1])
        on = np.abs(resid) < MODEL_ON_PLATE_MM
        left, right = _opening_edge_points(X, fi, on, expected_opening)
        if len(left) < MODEL_MIN_EDGE_PROFILES:
            raise GrooveEstimateError(f"the groove-opening edges were found in only {len(left)} profiles (both plate "
                                      "tops must be visible beside the opening; covered by a bead?)")
        cl, rms_l, keep_l = _robust_line_2d(X[left, 0], X[left, 1])
        cr, rms_r, keep_r = _robust_line_2d(X[right, 0], X[right, 1])
        # the plate plane (normal) and the seam direction (the edges' mean slope) for the next round
        n_new = _unit(basis @ np.array([-coef[1], -coef[2], 1.0]))
        n_new = n_new if n_new @ up > 0 else -n_new
        turn = np.arctan(0.5 * (cl[1] + cr[1]))
        u = _unit(np.cos(turn) * u + np.sin(turn) * w)
        n = n_new
        u = _unit(u - (u @ n) * n)
    w = _unit(np.cross(n, u))
    basis = np.c_[u, w, n]
    X = (P - ref) @ basis * 1e3
    top = _mode(X[:, 2], 0.25) if plate_top_point is None else 0.0
    near = np.abs(X[:, 2] - top) < 1.5
    # For a bare plate the two shoulder strips already locate the specimen's top.
    # A second fit to all points near that height can tilt it toward the table.
    coef = (np.zeros(3) if fixed_top_plane else
            np.linalg.lstsq(np.c_[np.ones(near.sum()), X[near, 0], X[near, 1]], X[near, 2], rcond=None)[0])
    resid = X[:, 2] - (coef[0] + coef[1] * X[:, 0] + coef[2] * X[:, 1])
    on = np.abs(resid) < MODEL_ON_PLATE_MM
    plate_rms = float(np.sqrt(np.mean(resid[on] ** 2)))
    left, right = _opening_edge_points(X, fi, on, expected_opening)
    if len(left) < MODEL_MIN_EDGE_PROFILES:
        raise GrooveEstimateError(f"the groove-opening edges were found in only {len(left)} profiles")
    cl, rms_l, keep_l = _robust_line_2d(X[left, 0], X[left, 1])
    cr, rms_r, keep_r = _robust_line_2d(X[right, 0], X[right, 1])
    a, lat = X[:, 0], X[:, 1]
    e_left, e_right = cl[0] + cl[1] * a, cr[0] + cr[1] * a
    # which edge is the bevel: the groove-wall points below the plate top that lie on a 60 deg face from that edge
    depth = (coef[0] + coef[1] * a + coef[2] * lat) - X[:, 2]
    inside = (lat > e_left + 0.3) & (lat < e_right - 0.3) & (depth > 1.0) & (depth < t - 1.0)
    slope = 1.0 / tan_bevel
    # (each hypothesis with its bevel edge moved out by the detection bias)
    votes = {+1: int(np.count_nonzero(inside & (np.abs(depth - (e_right + bevel_edge_bias - lat) * slope) < 0.5))),
             -1: int(np.count_nonzero(inside & (np.abs(depth - (lat - e_left + bevel_edge_bias) * slope) < 0.5)))}
    strong = max(votes, key=votes.get)
    observed = votes[strong] >= 200 and votes[strong] >= MODEL_SIDE_RATIO * max(1, votes[-strong])
    if locked_bevel_world is not None:
        side, side_source = _locked_bevel_side(w, locked_bevel_world), "locked_reference"
    elif observed:
        side, side_source = strong, "groove wall"
    elif reference_bevel_world is not None:
        side, side_source = _locked_bevel_side(w, reference_bevel_world), "reference"
    elif bevel_side in ("left", "right"):
        side, side_source = (-1 if bevel_side == "left" else 1), "given"
    else:
        raise GrooveEstimateError(f"cannot tell the bevel edge from the groove walls (votes {votes}); give the bevel "
                                  "side")
    c_bevel, c_square = (cr, cl) if side > 0 else (cl, cr)
    if use_design_section:
        gap = float(spec["root_gap_mm"])
        opening = design_opening
        c1_lat0 = c_square[0] + side * gap
        slope_lat = c_square[1]
        n = _unit(basis @ np.array([-coef[1], -coef[2], 1.0]))
    else:
        opening = float(np.median((cr[0] + cr[1] * X[right, 0]) - (cl[0] + cl[1] * X[right, 0]))) + bevel_edge_bias
        if abs(opening - expected_opening) > opening_tolerance_mm:
            raise GrooveEstimateError(f"groove opening {opening:.1f} mm, expected {expected_opening:.1f} mm: not this groove")
        c1_lat0 = c_bevel[0] + side * bevel_edge_bias - side * bevel_w
        gap = abs(c1_lat0 - c_square[0])
        slope_lat = 0.5 * (cl[1] + cr[1])

    def frame_point(a_mm, lat_mm):
        height = coef[0] + coef[1] * a_mm + coef[2] * lat_mm
        return ref + basis @ np.array([a_mm, lat_mm, height]) * 1e-3

    c1_top = frame_point(0.0, c1_lat0)
    # the root line direction: along u with the edges' (tiny) residual slope and the plate tilt along it
    u_line = _unit(frame_point(100.0, c1_lat0 + 100.0 * slope_lat) - c1_top)
    w_line = _unit(np.cross(n, u_line))
    if use_design_section:
        c1_point = frame_point(0.0, c_square[0]) + (side * gap * w_line - t * n) * 1e-3
    else:
        c1_point = c1_top - basis[:, 2] * t * 1e-3
    # Match the bare-plate coverage check when finding the ends of the shoulder strips.
    # Keep the narrower band used above for fitting the opening edges themselves.
    end_top_band = 1.5 if fixed_top_plane else 1.0
    a_s, a_e, spacing, ends = _plate_ends(P, fi, origins, c1_point, u_line, w_line, n, side, gap, t, bevel_w,
                                         top_band_mm=end_top_band)

    _check_line_reach(P, c1_point, u_line, n, side, a_s, a_e, gap, bevel_w)
    # the edges must run along the whole seam (an opening seen only near the ends - a groove filled to the top - or a
    # ragged bead edge is not the specimen's opening)
    coverage = []
    for idx_e, keep in ((left, keep_l), (right, keep_r)):
        along = (P[idx_e[keep]] - c1_point) @ u_line * 1e3
        bins = np.unique(np.floor(along[(along > a_s) & (along < a_e)] / 5.0))
        coverage.append(min(1.0, float(len(bins) * 5.0 / max(a_e - a_s, 1.0))))
    edge_error = None
    if min(coverage) < MODEL_MIN_EDGE_COVERAGE:
        edge_error = (f"the groove-opening edges are seen over only {min(coverage) * 100:.0f} % of the seam "
                      f"(need {MODEL_MIN_EDGE_COVERAGE * 100:.0f} %): opening covered by a bead?")
    elif max(rms_l, rms_r) > MODEL_MAX_EDGE_RMS_MM:
        edge_error = (f"the groove-opening edges are not straight (rms {max(rms_l, rms_r):.2f} mm > "
                      f"{MODEL_MAX_EDGE_RMS_MM:.2f}): bead / spatter on the edge?")
    anchor = None
    if edge_error:
        if (not recover_exposed_lip or not use_design_section or locked_bevel_world is None
                or (observed and strong != side)):
            raise GrooveEstimateError(edge_error)
        limits = (c1_point - ref) @ u * 1e3 + np.array([a_s, a_e]) * (u_line @ u)
        for name, guide, outward, tangent in (("square_top", c_square, -side, 0.),
                                               ("bevel_top", c_bevel, side, tan_bevel)):
            face = _exposed_lip(X, fi, resid, fi[left], guide, outward, tangent, limits)
            if face is not None:
                anchor = name
                break
        if anchor is None:
            # One opening edge can stay straight while the other is ragged (operator 2026-11-29: after 1G P2 the
            # square-wall top edge was partly melted, -0.2..-1.7 mm, rms 0.50 mm; the bevel edge stayed straight):
            # then that straight, fully covered edge anchors the design section, as an exposed face would.
            # the same edge assignment as c_bevel / c_square above: the bevel is the right edge when side > 0
            square_fit, bevel_fit = ((rms_l, coverage[0], cl, left, keep_l), (rms_r, coverage[1], cr, right, keep_r))
            if side < 0:
                square_fit, bevel_fit = bevel_fit, square_fit
            for name, (rms_edge, coverage_edge, edge, idx_e, keep_e), bias, into in (
                    ("square_top", square_fit, 0., side), ("bevel_top", bevel_fit, side * bevel_edge_bias, -side)):
                # physical support: the groove beside that edge is open (>= OPEN_DEPTH below the top) along the seam
                edge_lat = edge[0] + edge[1] * a
                strip = ((into * (lat - edge_lat) > 1.) & (into * (lat - edge_lat) < 3.)
                         & (a > limits[0]) & (a < limits[1]))
                bins = np.floor(a[strip] / 5.).astype(int)
                open_bins = np.unique(bins[depth[strip] > STRAIGHT_EDGE_OPEN_DEPTH_MM])
                opened = len(open_bins) * 5. / max(limits[1] - limits[0], 1.)
                if (rms_edge <= MODEL_MAX_EDGE_RMS_MM and coverage_edge >= MODEL_MIN_EDGE_COVERAGE
                        and opened >= MODEL_MIN_EDGE_COVERAGE):
                    residual_e = (X[idx_e, 1] - (edge[0] + edge[1] * X[idx_e, 0]))[keep_e]
                    face = ((edge[0] + bias, edge[1]),
                            {"max_mm": float(np.abs(residual_e).max()), "lateral_mm": float(np.abs(residual_e).max()),
                             "height_mm": 0.0},
                            {"profiles": int(keep_e.sum()), "coverage": float(coverage_edge),
                             "lateral_rms_mm": float(rms_edge), "rms_mm": float(rms_edge), "local_top_offset_mm": 0.0,
                             "method": "straight_opening_edge", "open_beside_edge": float(min(1., opened))})
                    anchor = name
                    break
        if anchor is None:
            raise GrooveEstimateError(f"{edge_error}; neither exposed wall nor a straight opening edge supports a "
                                      "plate-top edge")
        line, face_bend, face_fit = face
        top_point = frame_point(0., line[0])
        u_line = _unit(frame_point(100., line[0] + 100. * line[1]) - top_point)
        w_line = _unit(np.cross(n, u_line))
        root_offset = side * (gap if anchor == "square_top" else -bevel_w)
        c1_point = top_point + (root_offset * w_line - t * n) * 1e-3
        a_s, a_e, spacing, ends = _plate_ends(P, fi, origins, c1_point, u_line, w_line, n, side, gap, t, bevel_w,
                                             top_band_mm=end_top_band)
        _check_line_reach(P, c1_point, u_line, n, side, a_s, a_e, gap, bevel_w)

    def corner(a_mm, lat0):
        # a_mm is measured along u_line from c1_point; its frame along-coordinate differs by cos(slope) ~ 1 - 1e-6
        a_local = a_mm * float(u_line @ u)
        return frame_point(a_local, lat0 + a_local * slope_lat) - basis[:, 2] * t * 1e-3

    if use_design_section:
        c1_S, c1_E = (c1_point + (station * 1e-3) * u_line for station in (a_s, a_e))
        c2_S, c2_E = (point - side * gap * 1e-3 * w_line for point in (c1_S, c1_E))
    else:
        c1_S, c1_E = corner(a_s, c1_lat0), corner(a_e, c1_lat0)
        c2_S, c2_E = corner(a_s, c_square[0]), corner(a_e, c_square[0])
    a0 = float((c1_point - ref) @ u) * 1e3
    upper_landmarks = {}
    for name, edge, edge_ends, bias in (("bevel_top", c_bevel, ends[0], side * bevel_edge_bias),
                                        ("square_top", c_square, ends[1], 0.0)):
        upper_landmarks[name] = {}
        for end, station in zip(("S", "E"), edge_ends, strict=True):
            if anchor:
                offset = side * (bevel_w if name == "bevel_top" else -gap)
                point = c1_point + (station * u_line + offset * w_line + t * n) * 1e-3
                upper_landmarks[name][end] = point.tolist()
                continue
            along = (a0 if use_design_section else 0.0) + station * float(u_line @ u)
            lateral = edge[0] + edge[1] * along + bias
            top_height = coef[0] + coef[1] * along + coef[2] * lateral
            point = ref + basis @ np.array([along, lateral, top_height]) * 1e-3
            upper_landmarks[name][end] = point.tolist()
    # the bevel plate's outer side edge, when the scan sees it: its offset / turn from the root line is the reference
    # that locates the groove once beads cover the opening (estimate_groove_outline)
    fan_margin = _fan_margin_function(P, fi, optical_frames)
    outer = None if fan_margin is None or anchor else _outer_plate_edge(
        X, fi, on, side, side * (c_bevel[0] - c1_lat0) + OUTER_EDGE_MIN_FROM_GROOVE_MM, (a0 + a_s, a0 + a_e), fan_margin)
    plate_edge = None
    if outer is not None:
        coef_o, rms_o, coverage_o, profiles_o = outer
        a_mid = a0 + 0.5 * (a_s + a_e)
        offset = side * ((coef_o[0] + coef_o[1] * a_mid) - (c1_lat0 + a_mid * slope_lat))
        plate_edge = {"offset_mm": float(offset), "turn_deg": float(np.degrees(np.arctan(side * (coef_o[1] - slope_lat)))),
                      "rms_mm": rms_o, "coverage": coverage_o, "profiles": profiles_o}
    residual = np.r_[(X[left, 1] - (cl[0] + cl[1] * X[left, 0]))[keep_l],
                     (X[right, 1] - (cr[0] + cr[1] * X[right, 0]))[keep_r]]
    result = {"method": "specimen model", "u": u_line, "w": w_line, "n": n,
            "bevel_side": "left" if side < 0 else "right", "bevel_side_source": side_source,
            "bevel_side_votes": {"right": votes[1], "left": votes[-1]},
            "bevel_side_conflict": bool(locked_bevel_world is not None and observed and side != strong),
            "S": c1_S, "E": c1_E, "corner1_S": c1_S, "corner1_E": c1_E, "corner2_S": c2_S, "corner2_E": c2_E,
            "opening_landmarks_world_m": upper_landmarks,
            "length_mm": a_e - a_s, "end_resolution_mm": spacing / 2.0,
            "sections": int(min(keep_l.sum(), keep_r.sum())), "sections_skipped": {},
            "edge_profiles": [int(keep_l.sum()), int(keep_r.sum())], "edge_rms_mm": [rms_l, rms_r],
            "edges_nonparallel_deg": float(np.degrees(np.arctan(cr[1] - cl[1]))),
            "edge_coverage": coverage,
            "corner1_line_rms_mm": float(np.sqrt(np.mean(residual ** 2))),
            "root_line_bend_mm": {"max_mm": float(np.abs(residual).max()), "lateral_mm": float(np.abs(residual).max()),
                                  "height_mm": 0.0},
            "plate_rms_mm": plate_rms,
            "scan_skew_deg": float(np.degrees(np.arccos(min(1.0, abs(
                _unit(scan_axis(origins) - (scan_axis(origins) @ n) * n) @ u_line))))),
            "end_side_difference_mm": (float(ends[0][0] - ends[1][0]), float(ends[0][1] - ends[1][1])),
            "opening_mm": opening, "root_gap_mm": float(gap),
            "bevel_deg_from_vertical": float(spec["bevel_angle_deg"]), "depth_mm": t,
            "root_gap_sections": int(min(keep_l.sum(), keep_r.sum())), "root_gap_from_face": 0,
            "bevel_plate_edge": plate_edge, "bevel_world": side * w_line}
    if use_design_section:
        result.update(section_source="specimen_design", root_gap_sections=0,
                      unmeasured_dimensions=["root_gap_mm", "groove_depth_mm", "bevel_angle_deg"])
    if anchor:
        result.update(registration_anchor=anchor, exposed_lip_fit=face_fit, sections=face_fit["profiles"],
                      landmark_sources={key: "exposed_face" if key == anchor else "specimen_design"
                                        for key in upper_landmarks},
                      corner1_line_rms_mm=face_fit["rms_mm"], root_line_bend_mm=face_bend)
    return result


def estimate_groove_outline(points, frame_index, origins, *, reference, optical_frames, spec=None, up=None):
    """The groove when beads cover the opening (operator 2026-11-12: "비드가 차버리면"): the bevel plate's outline -
    its outer side edge (direction + lateral position) and the plate ends - plus the outer-edge-to-root-line offset /
    turn measured on an earlier scan of this specimen with the opening visible (estimate_groove_model
    "bevel_plate_edge"). reference: {"offset_mm", "turn_deg", "bevel_world" (World vector toward the bevel plate),
    "root_gap_mm", "source"}. Same keys as estimate_groove_model, "method": "specimen outline"."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    P = np.asarray(points, float)
    fi = np.asarray(frame_index, int)
    up = np.array([0.0, 0.0, 1.0]) if up is None else _unit(up)
    t = float(spec["thickness_mm"])
    bevel_w = t * np.tan(np.radians(spec["bevel_angle_deg"]))
    gap = float(reference.get("root_gap_mm") or spec["root_gap_mm"])
    offset, turn = float(reference["offset_mm"]), np.radians(float(reference["turn_deg"]))
    bevel_world = _unit(reference["bevel_world"])
    fan_margin = _fan_margin_function(P, fi, optical_frames)
    ref = P.mean(axis=0)
    u = scan_axis(origins)
    u = _unit(u - (u @ up) * up)
    n = up
    a_mid = None
    for _round in range(4):
        w = _unit(np.cross(n, u))
        side = 1.0 if w @ bevel_world > 0 else -1.0
        if abs(w @ bevel_world) < 0.5:
            raise GrooveEstimateError("the reference bevel direction is not across this seam")
        basis = np.c_[u, w, n]
        X = (P - ref) @ basis * 1e3
        top = _mode(X[:, 2], 0.25)
        near = np.abs(X[:, 2] - top) < 1.5
        coef = np.linalg.lstsq(np.c_[np.ones(near.sum()), X[near, 0], X[near, 1]], X[near, 2], rcond=None)[0]
        resid = X[:, 2] - (coef[0] + coef[1] * X[:, 0] + coef[2] * X[:, 1])
        on = np.abs(resid) < MODEL_ON_PLATE_MM
        a_on = X[on, 0]
        a_range = (float(np.percentile(a_on, 1)), float(np.percentile(a_on, 99)))
        min_lat = float(np.percentile(X[on, 1] * side, 1)) + OUTER_EDGE_MIN_FROM_GROOVE_MM
        outer = _outer_plate_edge(X, fi, on, side, min_lat, a_range, fan_margin)
        if outer is None:
            raise GrooveEstimateError("the bevel plate's outer edge is not seen along the seam (scan pose?)")
        coef_o, rms_o, coverage_o, profiles_o = outer
        seam_slope = np.tan(np.arctan(coef_o[1]) - side * turn)          # the root line's slope in this frame
        n_new = _unit(basis @ np.array([-coef[1], -coef[2], 1.0]))
        n = n_new if n_new @ up > 0 else -n_new
        if _round < 3:
            ang = np.arctan(seam_slope)
            u = _unit(np.cos(ang) * u + np.sin(ang) * w)
            u = _unit(u - (u @ n) * n)
            continue
    if a_mid is None:
        a_mid = 0.5 * (a_range[0] + a_range[1])
    plate_rms = float(np.sqrt(np.mean(resid[on] ** 2)))

    def frame_point(a_mm, lat_mm):
        h = coef[0] + coef[1] * a_mm + coef[2] * lat_mm - t
        return ref + basis @ np.array([a_mm, lat_mm, h]) * 1e-3
    for _pass in range(2):
        # the root line: the outer edge moved back by the reference offset (taken at the seam middle) and turn
        c1_mid = (coef_o[0] + coef_o[1] * a_mid) - side * offset
        c1_lat = lambda a_mm: c1_mid + (a_mm - a_mid) * seam_slope
        c1_point = frame_point(0.0, c1_lat(0.0))
        u_line = _unit(frame_point(100.0, c1_lat(100.0)) - c1_point)
        w_line = _unit(np.cross(n, u_line))
        a_s, a_e, spacing, ends = _plate_ends(P, fi, origins, c1_point, u_line, w_line, n, side, gap, t, bevel_w)
        a_mid = 0.5 * (a_s + a_e) * float(u_line @ u)
    _check_line_reach(P, c1_point, u_line, n, side, a_s, a_e, gap, bevel_w)

    def corner(a_mm, lat_shift=0.0):
        a_f = a_mm * float(u_line @ u)
        return frame_point(a_f, c1_lat(a_f) - side * lat_shift)
    c1_S, c1_E = corner(a_s), corner(a_e)
    c2_S, c2_E = corner(a_s, gap), corner(a_e, gap)
    return {"method": "specimen outline (bevel plate edge + plate ends; the opening is covered)",
            "u": u_line, "w": w_line, "n": n, "bevel_side": "left" if side < 0 else "right",
            "bevel_side_source": "reference", "reference": {k: v for k, v in reference.items() if k != "bevel_world"},
            "S": c1_S, "E": c1_E, "corner1_S": c1_S, "corner1_E": c1_E, "corner2_S": c2_S, "corner2_E": c2_E,
            "length_mm": a_e - a_s, "end_resolution_mm": spacing / 2.0, "sections": profiles_o, "sections_skipped": {},
            "outer_edge_rms_mm": rms_o, "outer_edge_coverage": coverage_o, "plate_rms_mm": plate_rms,
            "corner1_line_rms_mm": rms_o, "root_line_bend_mm": {"max_mm": 0.0, "lateral_mm": 0.0, "height_mm": 0.0},
            "scan_skew_deg": float(np.degrees(np.arccos(min(1.0, abs(
                _unit(scan_axis(origins) - (scan_axis(origins) @ n) * n) @ u_line))))),
            "end_side_difference_mm": (float(ends[0][0] - ends[1][0]), float(ends[0][1] - ends[1][1])),
            "root_gap_mm": gap, "bevel_deg_from_vertical": float(spec["bevel_angle_deg"]), "depth_mm": t,
            "root_gap_sections": 0, "root_gap_from_face": 0, "bevel_world": side * w_line}


def groove_qc(groove, spec=None, tol=None):
    """Measured groove vs the specimen design: rows {name, measured, design, tol, diff, ok} (ok None: not measured)."""
    spec = {**DEFAULT_SPEC, **(spec or {})}
    tol = {**DEFAULT_TOL, **(tol or {})}
    rows = []
    for name, measured, design in (("weld_length_mm", groove.get("length_mm"), spec["weld_length_mm"]),
                                   ("root_gap_mm", groove.get("root_gap_mm"), spec["root_gap_mm"]),
                                   ("groove_depth_mm", groove.get("depth_mm"), spec["thickness_mm"]),
                                   ("bevel_angle_deg", groove.get("bevel_deg_from_vertical"), spec["bevel_angle_deg"])):
        if name in groove.get("unmeasured_dimensions", ()):
            measured = None
        diff = None if measured is None else float(measured) - float(design)
        rows.append({"name": name, "measured": None if measured is None else float(measured), "design": float(design),
                     "tol": float(tol[name]), "diff": diff, "ok": None if diff is None else abs(diff) <= tol[name]})
    return rows


def _seam_plate_extent(along_mm, side_mm, min_points=200):
    """(first, last) along the scan where the plate tops lie on BOTH sides of the groove - the seam exists only there.
    Operator 2026-11-09 18:29: with the specimen 4 cm further back a fixture beside one plate, ~30 mm past its lower
    end, came to the plate-top height and the fast check read it as the plate. Without enough points on a side: both
    sides together (as before)."""
    along_mm, side_mm = np.asarray(along_mm, float), np.asarray(side_mm, float)
    sides = [along_mm[side_mm < 0], along_mm[side_mm > 0]]
    if min(len(a) for a in sides) < min_points:
        return tuple(float(v) for v in np.percentile(along_mm, [0.2, 99.8]))
    ext = [np.percentile(a, [0.2, 99.8]) for a in sides]
    return float(max(e[0] for e in ext)), float(min(e[1] for e in ext))


def check_scan_covers_ends(points, frame_index, origins, *, depth_mm=10.0, edge_fraction=0.03, min_plate_points=40,
                           up=None, plate_surface=None):
    """Fast check right after a scan: the first and the last profiles must not see the plate tops next to the groove
    (the scan has to pass both plate ends). Raises GrooveEstimateError with the side to extend."""
    P = np.asarray(points, float)
    fi = np.asarray(frame_index, int)
    u0 = scan_axis(origins)
    ref = P.mean(axis=0)
    if plate_surface is not None:
        ref, up = plate_surface
        u0 = _unit(u0 - (u0 @ up) * up)
    w0 = _unit(np.cross([0.0, 0.0, 1.0] if up is None else _unit(up), u0))
    n0 = np.cross(u0, w0)
    X = (P - ref) @ np.c_[u0, w0, n0] * 1e3
    top = centre = 0.0
    if plate_surface is None:
        hist, edges = np.histogram(X[:, 2], bins=np.arange(X[:, 2].min(), X[:, 2].max() + 1.0, 0.5))
        top = float(edges[np.argmax(hist)] + 0.25)
    band = (X[:, 2] > top - depth_mm - 3.0) & (X[:, 2] < top - 0.6 * depth_mm)
    if band.sum() < 100:
        raise GrooveEstimateError("no groove found in the scan")
    if plate_surface is None:
        centre = float(np.median(X[band, 1]))
    plate = (np.abs(X[:, 2] - top) < 1.5) & (np.abs(X[:, 1] - centre) > 6) & (np.abs(X[:, 1] - centre) < 25)
    if plate.sum() < 200:
        raise GrooveEstimateError("too few plate-top points next to the groove")
    counts = np.bincount(fi)
    along = np.bincount(fi, weights=X[:, 0])[counts > 0] / counts[counts > 0]   # each profile's position
    first, last = float(along.min()), float(along.max())
    # frames without points (3G: air above the standing plate) still moved the laser line on (estimate_groove)
    O = np.asarray(origins, float)
    if O.ndim == 2 and len(O) >= len(counts):
        o_along = (O - ref) @ u0 * 1e3
        offset = float(np.median(along - o_along[:len(counts)][counts > 0]))
        empty = np.ones(len(O), bool)
        empty[:len(counts)] = counts == 0
        if empty.any():
            line = o_along[empty] + offset
            first, last = min(first, float(line.min())), max(last, float(line.max()))
    plate_lo, plate_hi = _seam_plate_extent(X[plate, 0], X[plate, 1] - centre)
    if plate_lo - first < 2.0:
        raise GrooveEstimateError("the scan starts on the plate: teach the scan start (C) further past the plate end")
    if last - plate_hi < 2.0:
        raise GrooveEstimateError("the scan ends on the plate: teach the scan end (D) further past the plate end")
    return {"plate_start_mm": float(plate_lo - first), "plate_end_margin_mm": float(last - plate_hi)}


def register_length_at_weld_start(groove, length_mm, weld_direction):
    """Place a rigid design length at the first station shared by both plates in welding order."""
    if weld_direction not in ("S->E", "E->S"):
        raise GrooveEstimateError("unknown weld direction for plate registration")
    start, goal = weld_direction.split("->")
    raw_length = float(groove.get("length_scanned_mm", groove["length_mm"]))
    stagger = .5 * np.abs(groove["end_side_difference_mm"])
    overlap = float(raw_length - stagger.sum())
    if stagger.shape != (2,) or not np.isfinite([overlap, length_mm]).all() or min(overlap, length_mm) <= 0.:
        raise GrooveEstimateError("cannot register the measured plate overlap")
    # Older estimates symmetrically displaced the ends and even the measured landmarks.
    extension = float(groove.get("end_correction_mm", 0.))
    undo = {"S": extension * .001 * np.asarray(groove["u"]), "E": -extension * .001 * np.asarray(groove["u"])}
    out = dict(groove, length_registration="weld_start", length_mm=length_mm, length_scanned_mm=raw_length,
               material_length_mm=overlap)
    out.pop("end_correction_mm", None)
    for prefix in ("", "corner1_", "corner2_"):
        if prefix + start in groove and prefix + goal in groove:
            first = np.asarray(groove[prefix + start]) + undo[start]
            last = np.asarray(groove[prefix + goal]) + undo[goal]
            travel = _unit(last - first)
            out[prefix + start] = first + travel * (.001 * stagger[0 if start == "S" else 1])
            out[prefix + goal] = out[prefix + start] + travel * (.001 * length_mm)
    if extension and groove.get("opening_landmarks_world_m"):
        out["opening_landmarks_world_m"] = {
            name: {key: (np.asarray(point) + undo[key]).tolist() for key, point in ends.items()}
            for name, ends in groove["opening_landmarks_world_m"].items()}
    return out


def fit_ends_to_length(groove, length_mm, max_correction_mm=3.0):
    """The specimen's seam length is known exactly: move both root-line ends of an estimate_groove result
    symmetrically along u to it. The scan reads both plate ends inward by about the same amount (laser edge
    response, profile spacing; the C -> D -> C pass covers both ends alike): 2026-11-06 the root line read 198.7 mm
    against 200.1 mm between the touched ends. Unchanged (and flagged) when the difference is larger than
    max_correction_mm: then a plate end was not read and the length check of the caller decides."""
    out = dict(groove)
    scanned = float(groove["length_mm"])
    shift_mm = 0.5 * (float(length_mm) - scanned)
    out["length_scanned_mm"] = scanned
    if abs(shift_mm) * 2.0 > float(max_correction_mm):
        out["end_correction_mm"] = 0.0
        return out
    u = np.asarray(groove["u"], float)
    for key, sign in (("S", -1.0), ("E", 1.0), ("corner1_S", -1.0), ("corner1_E", 1.0),
                      ("corner2_S", -1.0), ("corner2_E", 1.0)):
        if key in groove:
            out[key] = np.asarray(groove[key], float) + sign * shift_mm * 1e-3 * u
    if landmarks := groove.get("opening_landmarks_world_m"):
        out["opening_landmarks_world_m"] = {
            feature: {key: (np.asarray(points[key], float) + sign * shift_mm * 1e-3 * u).tolist()
                      for key, sign in (("S", -1.0), ("E", 1.0))}
            for feature, points in landmarks.items()
        }
    out["length_mm"] = float(length_mm)
    out["end_correction_mm"] = shift_mm
    return out
