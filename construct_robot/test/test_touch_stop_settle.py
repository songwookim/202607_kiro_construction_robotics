"""Touch stop settle test (operator 2026-11-23 "멈출때 jerk모션 너무 심해")."""

import math

from construct_robot.core import touch_stop_settle as ts

U = (0.0, 0.316, -0.139, -0.618, -0.112, 0.698)        # the 22:53 start-touch approach (joint direction)
U = tuple(v / math.sqrt(sum(w * w for w in U)) for v in U)


def track(rate_before, settle, t_touch=10.0, hz=125.0, until=2.0):
    """Samples: approach at rate_before (rad/s along U) until the touch, then settle(dt) (rad along U)."""
    out, t = [], t_touch - 1.0
    while t <= t_touch + until:
        s = rate_before * (t - t_touch) if t <= t_touch else settle(t - t_touch)
        out.append((t, tuple(s * u for u in U)))
        t += 1.0 / hz
    return out


def first_ok(samples, t_touch=10.0):
    u = ts.approach_direction(samples, t_touch)
    for k in range(1, 150):
        now = t_touch + k * 0.01
        if ts.settled(samples, u, t_touch, now)[0]:
            return now - t_touch
    return None


def test_a_servo_settling_back_after_the_cancel_counts_as_stopped():
    """22:53: 0.4 mrad overshoot along the approach in 0.05 s, then a slow pull back (the strict test failed 1 s)."""
    settle = lambda dt: 0.0004 * min(dt / 0.05, 1.0) - (0.0002 * (dt - 0.05) if dt > 0.05 else 0.0)
    assert first_ok(track(0.02, settle)) is not None and first_ok(track(0.02, settle)) < 0.4


def test_a_search_that_kept_going_never_counts_as_stopped():
    for rate in (0.02, 0.0005):                           # 4 mm/s start touch, 0.5 mm/s seam probe
        assert first_ok(track(rate, lambda dt, r=rate: r * dt)) is None


def test_no_approach_or_stale_samples_give_no_judgement():
    still = track(0.0, lambda dt: 0.0)
    assert ts.approach_direction(still, 10.0) is None
    assert ts.settled(still, None, 10.0, 10.5)[0] is False
    samples = track(0.02, lambda dt: 0.0004, until=0.3)
    u = ts.approach_direction(samples, 10.0)
    assert ts.settled(samples, u, 10.0, 10.3)[0] is True
    assert ts.settled(samples, u, 10.0, 11.0)[0] is False          # no sample near `now`: stale
    assert ts.settled(samples, u, 10.0, 10.2)[0] is False          # window reaches back before the touch
