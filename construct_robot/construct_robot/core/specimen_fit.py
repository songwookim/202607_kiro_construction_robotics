"""Whole-specimen registration of a 1G / 3G single-bevel groove from features welding never changes (pure numpy).

The groove interior (root, bottom, bevel, beads) changes pass by pass, so a rescan is registered to the reference
scan (the one the pass targets were made from) using only:
  * the two plate tops (planes)            -> height and the two tilts
  * the two groove-opening top edges (lines) -> lateral position and the turn about the plate normal
  * the plate ends (along the seam)         -> the position along the seam
Rotation: weighted Kabsch on the plate normals and edge directions; translation: least squares on the plane offsets,
the edge lines (perpendicular to them) and the ends. The groove interior is never used, so any bead fill is ignored.
Positions in metres (World); reports in mm / deg.
"""

import numpy as np


class SpecimenFitError(ValueError):
    pass


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _plane(points, iterations=5):
    keep = np.ones(len(points), bool)
    for _ in range(iterations):
        c = points[keep].mean(axis=0)
        n = np.linalg.svd(points[keep] - c, full_matrices=False)[2][2]
        r = (points - c) @ n
        s = 1.4826 * np.median(np.abs(r[keep]))
        keep = np.abs(r) < max(3.0 * s, 2e-4)
    return c, n, float(np.sqrt(np.mean(r[keep] ** 2)))


def _line(points, d_hint, iterations=4):
    keep = np.ones(len(points), bool)
    for _ in range(iterations):
        c = points[keep].mean(axis=0)
        d = np.linalg.svd(points[keep] - c, full_matrices=False)[2][0]
        d = d if d @ d_hint > 0 else -d
        r = np.linalg.norm(np.cross(points - c, d), axis=1)
        keep = r < max(3.0 * np.median(r), 3e-4)
    return c, d, float(np.sqrt(np.mean(r[keep] ** 2))), int(keep.sum())


def specimen_frame(groove):
    """Reference frame of an estimate_groove result: S (root corner at the first-scanned end), u, w, n, the bevel
    plate's lateral sign, depth / gap / length [m]."""
    side = -1.0 if groove["bevel_side"] == "left" else 1.0
    return {"S": np.asarray(groove["S"], float), "u": _unit(groove["u"]), "w": _unit(groove["w"]),
            "n": _unit(groove["n"]), "side": side, "depth": groove["depth_mm"] * 1e-3,
            "gap": float(groove.get("root_gap_mm", 5.0)) * 1e-3, "length": groove["length_mm"] * 1e-3,
            "bevel_deg": float(groove.get("bevel_deg_from_vertical", 30.0))}


def specimen_features(points, frame_index, frame, search_mm=6.0):
    """Plate tops, groove-opening edges and plate ends of one scan near the expected specimen `frame`
    (specimen_frame of the reference, or it moved by a first guess). The groove interior is not used."""
    P = np.asarray(points, float)
    fi = np.asarray(frame_index, int)
    B = np.c_[frame["u"], frame["w"], frame["n"]]
    Y = (P - frame["S"]) @ B                                      # along, lateral, height [m]
    lat = Y[:, 1] * frame["side"]                                 # + toward the bevel plate, 0 at the root corner
    depth, gap, L = frame["depth"], frame["gap"], frame["length"]
    bw = depth * np.tan(np.radians(frame["bevel_deg"]))
    s = search_mm * 1e-3
    near_top = np.abs(Y[:, 2] - depth) < s
    inner = (Y[:, 0] > 0.010) & (Y[:, 0] < L - 0.010)
    out = {}
    # The plane is fitted well away from the groove (safe even when the specimen moved by up to `search_mm`);
    # its points, the edge included, are then every point ON that plane from the groove-opening centre outward, so a
    # moved or turned opening edge is never clipped by a fixed lateral limit. Groove interior and beads lie below
    # the plane and drop out by height.
    mid = 0.5 * (bw - gap)
    for name, safe, half in (("top_bevel", near_top & (lat > bw + s) & (lat < bw + s + 0.050), lat > mid),
                             ("top_square", near_top & (lat < -gap - s) & (lat > -gap - s - 0.050), lat < mid)):
        if np.count_nonzero(safe & inner) < 300:
            raise SpecimenFitError(f"{name}: too few plate-top points (is the specimen within {search_mm:.0f} mm "
                                   "of the reference?)")
        c, n, rms = _plane(P[safe & inner])
        n = n if n @ frame["n"] > 0 else -n
        on = half & (np.abs(lat - mid) < s + 0.060) & (np.abs((P - c) @ n) < max(4 * rms, 3e-4))
        out[name] = {"c": c, "n": n, "rms": rms, "mask": on}
    # opening edges: per profile, walk the plate-top points from outside toward the groove while they stay
    # contiguous (< 1 mm apart); the last one is the edge. Isolated on-plane points inside the opening
    # (reflections) are not contiguous with the plate and do not move the edge.
    for name, top, toward in (("edge_bevel", "top_bevel", -1.0), ("edge_square", "top_square", +1.0)):
        m = out[top]["mask"] & inner
        idx = np.flatnonzero(m)
        key = lat[idx] * toward                                   # increasing = toward the groove
        order = np.lexsort((key, fi[idx]))
        idx, key, prof = idx[order], key[order], fi[idx[order]]
        starts = np.r_[0, np.flatnonzero(np.diff(prof)) + 1]
        stops = np.r_[starts[1:], len(idx)]
        chosen = []
        for a, b in zip(starts, stops):
            if b - a < 20:
                continue
            jumps = np.flatnonzero(np.diff(key[a:b]) > 0.001)
            chosen.append(idx[a + (jumps[0] if len(jumps) else b - a - 1)])
        edge = P[np.asarray(chosen, int)]
        if len(edge) < 30:
            raise SpecimenFitError(f"{name}: too few profiles")
        c, d, rms, used = _line(edge, frame["u"])
        out[name] = {"c": c, "d": d, "rms": rms, "profiles": used}
    # plate ends along the seam: the extent of both plate tops next to the groove
    tops = (out["top_bevel"]["mask"] & (lat < bw + 0.020)) | (out["top_square"]["mask"] & (lat > -gap - 0.020))
    a = (P[tops] - out["edge_bevel"]["c"]) @ out["edge_bevel"]["d"]
    lo, hi = np.percentile(a, [0.2, 99.8])
    for name, value in (("end_start", lo), ("end_end", hi)):
        out[name] = out["edge_bevel"]["c"] + value * out["edge_bevel"]["d"]
    return out


def register(reference, rescan):
    """Rigid (R, t) with rescan ≈ R @ reference + t from two specimen_features results, and its report."""
    pairs = [(reference["top_bevel"]["n"], rescan["top_bevel"]["n"], 1.0),
             (reference["top_square"]["n"], rescan["top_square"]["n"], 1.0),
             (reference["edge_bevel"]["d"], rescan["edge_bevel"]["d"], 1.0),
             (reference["edge_square"]["d"], rescan["edge_square"]["d"], 1.0)]
    H = sum(w * np.outer(a, b) for a, b, w in pairs)
    U, _s, Vt = np.linalg.svd(H)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    rows, rhs = [], []
    for top in ("top_bevel", "top_square"):
        n1 = rescan[top]["n"]
        rows.append(n1); rhs.append(n1 @ rescan[top]["c"] - n1 @ (R @ reference[top]["c"]))
    for edge in ("edge_bevel", "edge_square"):
        d1 = rescan[edge]["d"]
        P_perp = np.eye(3) - np.outer(d1, d1)
        diff = rescan[edge]["c"] - R @ reference[edge]["c"]
        rows += list(P_perp); rhs += list(P_perp @ diff)
    u1 = rescan["edge_bevel"]["d"]
    for end in ("end_start", "end_end"):
        rows.append(u1); rhs.append(u1 @ (rescan[end] - R @ reference[end]))
    t = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
    angle = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    # residuals of every feature after the transform
    res = {top: float(rescan[top]["n"] @ (R @ reference[top]["c"] + t - rescan[top]["c"])) * 1e3
           for top in ("top_bevel", "top_square")}
    for edge in ("edge_bevel", "edge_square"):
        d1 = rescan[edge]["d"]
        v = R @ reference[edge]["c"] + t - rescan[edge]["c"]
        res[edge] = float(np.linalg.norm(v - (v @ d1) * d1)) * 1e3
    for end in ("end_start", "end_end"):
        res[end] = float(u1 @ (R @ reference[end] + t - rescan[end])) * 1e3
    return R, t, {"rotation_deg": angle, "translation_mm": (t * 1e3).tolist(), "residual_mm": res}


def move_frame(frame, R, t):
    """The specimen frame moved by (R, t)."""
    moved = dict(frame)
    moved["S"] = R @ frame["S"] + t
    for axis in ("u", "w", "n"):
        moved[axis] = R @ frame[axis]
    return moved


def register_rescan(ref_points, ref_index, groove, points, frame_index, rounds=3):
    """Register a rescan to the reference scan of `groove` (estimate_groove of the reference). Returns
    (R, t, report): rescan = R @ reference + t. The frame is refined over `rounds` (wide search first)."""
    frame = specimen_frame(groove)
    reference = specimen_features(ref_points, ref_index, frame, search_mm=2.0)
    R, t = np.eye(3), np.zeros(3)
    for search in (8.0, 4.0, 2.0)[:rounds]:
        rescan = specimen_features(points, frame_index, move_frame(frame, R, t), search_mm=search)
        R, t, report = register(reference, rescan)
    # what the operator needs: how far the root moved at both plate ends (seam frame: along, lateral, up)
    B = np.c_[frame["u"], frame["w"], frame["n"]]
    for name, p in (("root_S", np.asarray(groove["S"], float)), ("root_E", np.asarray(groove["E"], float))):
        report[f"{name}_move_mm"] = ((R @ p + t - p) @ B * 1e3).tolist()
    report["features"] = {"edge_rms_mm": [reference[e]["rms"] * 1e3 for e in ("edge_bevel", "edge_square")],
                          "top_rms_mm": [reference[e]["rms"] * 1e3 for e in ("top_bevel", "top_square")]}
    return R, t, report
