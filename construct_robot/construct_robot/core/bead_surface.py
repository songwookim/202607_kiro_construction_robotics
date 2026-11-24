"""The groove's current upper surface (bare groove or earlier beads) from a post-weld rescan, and the next pass's
wire-tip height on it (pure numpy).

A rescan is first registered to the reference scan the pass targets were made from (core.specimen_fit: plate tops,
groove-opening edges and plate ends - features welding never changes), then mapped back into the reference specimen
frame: along the seam, lateral (+ toward the bevel plate), height along the plate normal. Per lateral bin the surface
is a high percentile of the points near one station along the seam (beads are convex, reflections inside the groove
scatter on both sides of the surface; a single glint does not lift a 75th percentile). The groove interior is where
the REFERENCE surface lies more than 1 mm below the plate top, so a bead that reaches the plate top is still measured
in the groove and the target never moves onto the plate.

The wire tip lands on the highest surface within WIRE_WINDOW_M of its aim (the wire is ~1.2 mm thick and touches the
first point it meets); an aim at a wall (pass 2, the fillet against the 90 deg face) is evaluated at the nearest
groove-interior bins. Positions in metres; reports in mm.
"""

import numpy as np

BIN_M = 0.0005              # lateral bin of the surface profile
STATION_HALF_M = 0.004      # +- along the seam around a station
END_MARGIN_M = 0.005        # stations are kept this far inside the plate ends (start / crater shapes at the ends)
WIRE_WINDOW_M = 0.001       # the wire lands on the highest surface within this lateral distance of its aim
INTERIOR_BELOW_TOP_M = 0.001
SURFACE_PERCENTILE = 75.0
MIN_BIN_POINTS = 8


class BeadSurfaceError(ValueError):
    pass


def frame_coordinates(points, frame):
    """(along, lateral (+ toward the bevel plate), height) [m] of World points in a specimen_frame."""
    B = np.c_[frame["u"], frame["w"], frame["n"]]
    Y = (np.asarray(points, float) - frame["S"]) @ B
    Y[:, 1] *= frame["side"]
    return Y


def surface_profile(Y, along, frame, half=STATION_HALF_M):
    """(lateral bin centres, surface height or nan) at one station along the seam, from frame_coordinates Y.
    Only the groove opening +- 6 mm is profiled."""
    depth = frame["depth"]
    lo = -frame["gap"] - 0.006
    hi = depth * np.tan(np.radians(frame["bevel_deg"])) + 0.006
    a = min(max(along, END_MARGIN_M), frame["length"] - END_MARGIN_M)
    sel = (np.abs(Y[:, 0] - a) < half) & (Y[:, 1] > lo) & (Y[:, 1] < hi) & (Y[:, 2] > -0.004) & (Y[:, 2] < depth + 0.008)
    edges = np.arange(lo, hi + BIN_M, BIN_M)
    centres = 0.5 * (edges[:-1] + edges[1:])
    k = np.digitize(Y[sel, 1], edges) - 1
    h = Y[sel, 2]
    out = np.full(len(centres), np.nan)
    for i in range(len(centres)):
        v = h[k == i]
        if len(v) >= MIN_BIN_POINTS:
            out[i] = np.percentile(v, SURFACE_PERCENTILE)
    return centres, out


def groove_interior(centres, reference_height, depth):
    """Boolean mask of the groove-interior bins of the reference (bare) profile: the contiguous run of bins more than
    INTERIOR_BELOW_TOP_M below the plate top that contains the deepest bin."""
    low = np.isfinite(reference_height) & (reference_height < depth - INTERIOR_BELOW_TOP_M)
    if not low.any():
        raise BeadSurfaceError("no groove interior in the reference profile")
    deepest = int(np.nanargmin(np.where(low, reference_height, np.inf)))
    mask = np.zeros(len(centres), bool)
    i = deepest
    while i >= 0 and low[i]:
        mask[i] = True
        i -= 1
    i = deepest + 1
    while i < len(centres) and low[i]:
        mask[i] = True
        i += 1
    return mask


def landing_height(centres, height, interior, aim_lateral, window=WIRE_WINDOW_M):
    """(height, lateral used) where a wire aimed at aim_lateral lands: the highest measured interior bin within
    `window`; an aim outside the interior (at a wall) uses the interior bins nearest to it."""
    valid = interior & np.isfinite(height)
    if valid.sum() < 3:
        raise BeadSurfaceError("too few measured surface bins in the groove")
    lat = centres[valid]
    lo_i, hi_i = lat.min() + 0.5 * BIN_M, lat.max() - 0.5 * BIN_M       # one bin off the walls
    aim = min(max(aim_lateral, lo_i), hi_i)
    near = valid & (np.abs(centres - aim) <= window + 1e-9)
    if near.sum() < 2:
        raise BeadSurfaceError(f"no surface measured within {window * 1e3:.1f} mm of the aim")
    i = np.flatnonzero(near)[np.argmax(height[near])]
    return float(height[i]), float(centres[i])
