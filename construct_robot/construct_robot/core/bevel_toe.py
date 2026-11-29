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


def measured_fill_toe(centres, heights, gap, bevel_deg):
    """Measured bottom of the transition from the fill bead to the exposed bevel in one end strip."""
    face, _ = bevel_toe(centres, heights, gap, bevel_deg)
    if face is None:
        return None
    wall = np.searchsorted(centres, face[0])
    first = np.searchsorted(centres, gap - SEARCH_BEFORE_GAP_M)
    profile = heights[first:wall + TOE_RUN]
    if len(profile) < TOE_RUN + 2 or not np.isfinite(profile).all():
        return None
    # Work back from the verified face to the valley. With a rounded or flat toe,
    # choose the bevel-side end of the low region on the *measured* surface.
    valley = int(np.argmin(profile[:wall - first + 1]))
    lip = valley
    while lip + 1 < len(profile) and profile[lip + 1] <= profile[valley] + .00010:
        lip += 1
    if (lip < 2 or lip + 2 >= len(profile)
            or not TOE_HEIGHT_RANGE_M[0] <= profile[lip] <= TOE_HEIGHT_RANGE_M[1]
            or np.count_nonzero(profile[max(0, valley-1):valley+2] <= profile[valley] + ON_FACE_M) < 2
            or np.max(np.maximum.accumulate(profile[lip:]) - profile[lip:]) > ON_FACE_M
            or profile[-1] - profile[lip] < BEAD_ABOVE_FACE_M):
        return None
    return np.array([centres[first + lip], profile[lip]])


def footprint_fill_toe(centres, heights, guide, wire_radius):
    """Follow the supported toe into the actual wire footprint, where the end face can shed laser returns."""
    if guide is None:
        return None
    # The adjacent section identifies the branch. Allow a wire diameter of
    # transverse change plus the resolution of the two observed bin centres.
    candidates = np.flatnonzero(np.abs(centres - guide[0]) <= 2. * wire_radius + BIN_M)
    if not len(candidates) or not np.isfinite(heights[candidates]).all():
        return None
    valley = candidates[np.argmin(heights[candidates])]
    lip = valley
    while lip < candidates[-1] and heights[lip + 1] <= heights[valley] + .00010:
        lip += 1
    bead = heights[lip-3:lip]
    # A rounded junction can rise slowly at first; look across one wire
    # diameter for two adjacent returns on the rising side, below the lip.
    reach = int(np.ceil(2. * wire_radius / BIN_M))
    face = heights[lip+1:lip+1+reach]
    rising = (face >= heights[lip] + BEAD_ABOVE_FACE_M) & (face <= TOE_HEIGHT_RANGE_M[1])
    if (len(bead) != 3 or not np.isfinite(bead).all() or not np.any(rising[1:] & rising[:-1])
            or not TOE_HEIGHT_RANGE_M[0] <= heights[lip] <= TOE_HEIGHT_RANGE_M[1]
            or np.min(bead) < heights[lip] - .00015
            or np.min(bead) > heights[lip] + ON_FACE_M
            or abs(heights[lip] - guide[1]) > 2. * wire_radius + ON_FACE_M):
        return None
    return np.array([centres[lip], heights[lip]])
