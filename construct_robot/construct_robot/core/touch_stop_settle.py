"""Touch stop: tell a settling arm from one still searching (operator 2026-11-23 "멈출때 jerk").

After the trajectory cancel at a wire touch the RB arm stops within ~0.1 s, then its servo pulls back toward the
hold point for about a second (22:53 start touch: J2 / J6 creeping 0.1-0.2 mrad/s, AGAINST the approach). The
strict standstill test (every joint within 5e-5 rad over 0.3 s) did not pass in its 1 s, the ladder fell back to
deactivating the controller, and that switch kicked J2 by 1 mrad in 50 ms - the jerk at contact (and again on the
reactivation). A cancel that did not take keeps going ALONG the approach (a 4 mm/s search ~5 mrad per 0.25 s, the
0.5 mm/s seam probe ~0.6 mrad), so the arm counts as stopped once a window shows no advance along the approach and
only a small motion. Pure math; the node supplies (monotonic s, joint tuple) samples.
"""

import math

APPROACH_SPAN_S = 0.20        # the approach direction: joints over this span before the touch
SETTLE_WINDOW_S = 0.25        # judged over this window, after the cancel
MAX_ADVANCE_RAD = 2e-5        # along the approach (unit joint direction) in the window
MAX_SETTLE_MOTION_RAD = 1e-3  # any joint in the window (the 22:53 settle: 0.45 mrad at its first passing window)
MIN_APPROACH_RAD = 2e-4       # less joint motion before the touch: no direction (strict standstill only)


MAX_SAMPLE_GAP_S = 0.10      # a window end without a sample this close is stale (no judgement)


def _at(samples, t, max_gap_s=None):
    """Joints of the last sample at or before t (samples sorted by time); None if none (or older than max_gap_s)."""
    best = None
    for stamp, q in samples:
        if stamp > t:
            break
        best = (stamp, q)
    if best is None or (max_gap_s is not None and t - best[0] > max_gap_s):
        return None
    return best[1]


def approach_direction(samples, t_touch, span_s=APPROACH_SPAN_S):
    """Unit joint-space direction of the motion over span_s before t_touch, or None (too little motion / no data)."""
    end, begin = _at(samples, t_touch), _at(samples, t_touch - span_s)
    if end is None or begin is None:
        return None
    delta = [a - b for a, b in zip(end, begin)]
    norm = math.sqrt(sum(d * d for d in delta))
    return None if norm < MIN_APPROACH_RAD else tuple(d / norm for d in delta)


def settled(samples, direction, t_cancel, now, window_s=SETTLE_WINDOW_S,
            max_advance_rad=MAX_ADVANCE_RAD, max_motion_rad=MAX_SETTLE_MOTION_RAD):
    """(ok, advance_rad, motion_rad): the window [now - window_s, now] (wholly after t_cancel) shows no advance along
    direction and every joint within max_motion_rad. ok False without a direction or enough samples."""
    if direction is None or now - window_s < t_cancel:
        return False, None, None
    begin = _at(samples, now - window_s, MAX_SAMPLE_GAP_S)
    end = _at(samples, now, MAX_SAMPLE_GAP_S)
    if begin is None or end is None:
        return False, None, None
    delta = [a - b for a, b in zip(end, begin)]
    advance = sum(d * u for d, u in zip(delta, direction))
    motion = max(abs(d) for d in delta)
    return advance <= max_advance_rad and motion <= max_motion_rad, advance, motion
