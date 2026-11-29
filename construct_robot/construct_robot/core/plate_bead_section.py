"""End-section measurements in the plate's travel, wall-to-bevel and height axes (mm)."""

import numpy as np


def square_wall_toe(section, depth, gap, wire_radius):
    """Intersect the exposed vertical face with the bead approaching it from the groove side."""
    travel, x, z = section.T
    # Sample the upper wall by height. A height profile indexed only by x mixes
    # returns from the wall with returns from the bead at the same x.
    wall = []
    for level in np.arange(depth * .60, depth - wire_radius, .5):
        mask = (np.abs(z - level) < .25) & (np.abs(x) < 2 * wire_radius)
        hits = x[mask]
        if (len(hits) >= 4 and np.ptp(travel[mask]) >= wire_radius / 2
                and np.ptp(np.percentile(hits, [25, 75])) <= wire_radius):
            wall.append((level, np.median(hits)))
    if len(wall) < 4 or np.ptp(np.asarray(wall)[:, 0]) < 1.5:
        return None
    levels, offsets = np.asarray(wall).T
    tilt, intercept = np.polyfit(levels, offsets, 1)
    if abs(tilt) > .35 or np.max(abs(tilt * levels + intercept - offsets)) > wire_radius / 2:
        return None
    # Fit the adjoining bead surface on the groove side, outside the mixed wall bin.
    inner = float(np.median(offsets)) + wire_radius / 2
    bead = []
    for left in np.arange(inner, min(inner + 2., gap - .25), .25):
        mask = (x >= left) & (x < left + .25) & (z > .5) & (z < depth - .5)
        heights = z[mask]
        if (len(heights) < 4 or np.ptp(travel[mask]) < wire_radius / 2
                or np.ptp(np.percentile(heights, [25, 75])) > wire_radius):
            bead.clear()
            continue
        bead.append((left + .125, np.median(heights)))
        # Use the nearest continuous millimetre. Further into the groove the
        # bead can flatten, so extending the fit there biases the intersection.
        if len(bead) == 4:
            break
    if len(bead) < 4:
        return None
    across, heights = np.asarray(bead).T
    slope, base = np.polyfit(across, heights, 1)
    if np.max(abs(slope * across + base - heights)) > wire_radius / 2 or abs(slope * tilt - 1) < .4:
        return None
    toe_x = (tilt * base + intercept) / (1 - tilt * slope)
    toe_z = slope * toe_x + base
    at_toe = travel[np.hypot(x - toe_x, z - toe_z) <= wire_radius]
    if (not .5 < toe_z < depth - .5 or not 0 < across[0] - toe_x <= 2 * wire_radius
            or len(at_toe) < 4 or np.ptp(at_toe) < wire_radius / 2):
        return None
    return np.array([toe_x, toe_z]), float(tilt * depth + intercept)


def _cap_shoulder(signal, centres, limit, min_run, adjacent):
    flat = abs(signal) < limit
    for i in range(10, len(signal) - min_run + 1):
        run = signal[i:i+min_run]
        if np.count_nonzero(flat[i-4:i]) >= 3 and (np.all(run > limit) or np.all(run < -limit)):
            return centres[i]
    if min_run < 3:
        return None
    for i in range(10, len(signal) - min_run + 1):
        run = signal[i:i+min_run]
        if not (np.all(run > limit) or np.all(run < -limit)):
            continue
        # Bracket at most two missing 0.5 mm bins between measured plate
        # and bead. The midpoint expresses the unresolved transition.
        last = i - 1
        while last >= i - 2 and not np.isfinite(signal[last]):
            last -= 1
        if last < i - 1 and flat[last] and np.count_nonzero(flat[last-3:last+1]) >= 3:
            return (centres[last] + centres[i]) / 2.
        # The adjacent strip only corroborates a measured footprint. A lip
        # reflection can spoil two of its five outside bins before the bead.
        if (adjacent and np.count_nonzero(flat[i-5:i]) >= 3
                and not (signal[i-1] * np.sign(run[0]) > limit)):
            return centres[i]
    return None


def cap_edges(section, opening, depth, *, min_run=3, adjacent=False):
    """Locate both departures from the flanking plate surfaces in one local end strip."""
    bins = np.arange(-opening, 2 * opening, .5)
    heights = np.full(len(bins), np.nan)
    travel, x, z = section.T
    for i, centre in enumerate(bins):
        mask = (abs(x - centre) < .25) & (abs(z - depth) < depth / 2)
        hits = z[mask]
        if len(hits) >= 6 and np.ptp(travel[mask]) >= .3:
            heights[i] = np.median(hits)
    edges = []
    for profile, centres in ((heights, bins), (heights[::-1], bins[::-1])):
        flank = profile[:10]
        flank = flank[np.isfinite(flank)]
        if len(flank) < 7:
            return None
        top = np.median(flank)
        noise = 1.4826 * np.median(abs(flank - top))
        limit = max(.32, 3 * noise)
        found = _cap_shoulder(profile - top, centres, limit, min_run, adjacent)
        if found is None:
            return None
        edges.append(found)
    width = edges[1] - edges[0]
    return np.array(edges) if .6 * opening <= width <= 1.5 * opening else None
