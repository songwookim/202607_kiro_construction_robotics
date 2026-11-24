"""3G fill pass aim (operator 2026-11-12 20:3x): the intersection of the bevel face and the previous bead - the bead's
bevel-side toe - read from the rescan's groove section (pure numpy).

Coordinates: a groove frame at one plate end - origin the wall-root corner (the 90 deg face meets the root floor),
along the seam (u), across toward the bevel (w), height along the plate normal (n, toward the robot / sensor). The
bevel face is the line across = gap + height * tan(bevel). The scanned section near the end: the median height of the
points per across bin. Inside the groove the surface (bead) lies ABOVE the bevel line extended (the face at its
height is further out); on the face it lies on the line. After a root pass the surface runs from the bead down into a
valley in front of the face and meets the face at the toe. The toe is the first bin (moving toward the bevel) whose
surface lies on the bevel line for TOE_RUN bins in a row, after bead bins above it. Positions in metres.
"""

import math

import numpy as np

BIN_M = 0.00025
MIN_BIN_POINTS = 20
ON_FACE_M = 0.00040          # operator-approved 0.40 mm tolerance; still require TOE_RUN consecutive bins
TOE_RUN = 3                  # ... for this many bins in a row (a glint does not make a face)
BEAD_ABOVE_FACE_M = 0.0003   # bead bins before the toe lie at least this far above the bevel line
TOE_HEIGHT_RANGE_M = (0.001, 0.009)
SEARCH_BEFORE_GAP_M = 0.001  # the valley search starts this far wall-ward of the bevel root corner


def section_profile(points, origin, u, w, n, along_window_m, across_range_m, bin_m=BIN_M,
                    min_points=MIN_BIN_POINTS):
    """(across bin centres, median heights or nan) of the points within along_window_m (lo, hi) from origin."""
    X = (np.asarray(points, float) - np.asarray(origin, float)) @ np.c_[u, w, n]
    lo, hi = along_window_m
    a0, a1 = across_range_m
    keep = (X[:, 0] >= lo) & (X[:, 0] <= hi) & (X[:, 1] >= a0) & (X[:, 1] < a1)
    X = X[keep]
    edges = np.arange(a0, a1 + 1e-12, bin_m)
    centres = (edges[:-1] + edges[1:]) / 2.0
    heights = np.full(len(centres), np.nan)
    index = np.floor((X[:, 1] - a0) / bin_m).astype(int)
    for i in range(len(centres)):
        h = X[index == i, 2]
        if len(h) >= min_points:
            heights[i] = float(np.median(h))
    return centres, heights


def bevel_toe(centres, heights, gap_m, bevel_deg=30.0):
    """(across, height) of the bead's bevel-side toe in a section profile, or (None, reason)."""
    tan = math.tan(math.radians(bevel_deg))
    face = (np.asarray(centres) - gap_m) / tan
    heights = np.asarray(heights, float)
    start = int(np.searchsorted(centres, gap_m - SEARCH_BEFORE_GAP_M))
    above = np.where(np.isfinite(heights[start:]) & (heights[start:] > face[start:] + BEAD_ABOVE_FACE_M))[0]
    if not len(above):
        return None, "no bead in front of the bevel face (no toe to see)"
    first = start + int(above[0])
    for i in range(first, len(centres) - TOE_RUN + 1):
        run = heights[i:i + TOE_RUN]
        if np.all(np.isfinite(run)) and np.all(np.abs(run - face[i:i + TOE_RUN]) <= ON_FACE_M):
            toe = (float(centres[i]), float(face[i]))
            if not TOE_HEIGHT_RANGE_M[0] <= toe[1] <= TOE_HEIGHT_RANGE_M[1]:
                return None, f"toe {toe[1] * 1e3:.1f} mm above the root floor is outside the groove"
            return toe, "ok"
    return None, "the surface never reaches the bevel face line"


def surface_height_at(centres, heights, across_m):
    """The profile's height at across_m (linear between the readable bins), or None."""
    ok = np.isfinite(heights)
    if ok.sum() < 2 or not centres[ok][0] <= across_m <= centres[ok][-1]:
        return None
    return float(np.interp(across_m, centres[ok], heights[ok]))
