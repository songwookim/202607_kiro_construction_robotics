"""Wire-tip (TCP) pivot calibration: the wire tip held on one fixed point while the torch orientation changes.

Every capture i (TCP position p_i, rotation R_i of right_manipulator_ee_point) satisfies p_i + R_i t = P with the
unknown wire tip t in the TCP frame and the unknown point P (World). Stacked: [R_i  -I] [t; P] = -p_i, least squares.
One orientation cannot separate t from P; two observe t except along their relative rotation axis; three or more
about different axes observe all of it (the robot pendant's "4-point TCP").
"""

import numpy as np

from construct_robot.core.scan_reference import quat_matrix

MIN_SAMPLES = 3
MIN_SPREAD_DEG = 15.0


def pivot_calibration(samples):
    """samples: [(position xyz, quat xyzw)] -> {"tip_tcp_m", "point_world_m", "residuals_m", "rms_m",
    "singular_values", "spread_deg"}. Raises ValueError when the orientations do not determine the tip."""
    if len(samples) < MIN_SAMPLES:
        raise ValueError(f"capture at least {MIN_SAMPLES} orientations (have {len(samples)})")
    Rs = [quat_matrix(q) for _p, q in samples]
    ps = [np.asarray(p, float) for p, _q in samples]
    A = np.vstack([np.hstack([R, -np.eye(3)]) for R in Rs])
    b = -np.hstack(ps)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    # observability of t: the rotations relative to the first one (P removed)
    D = np.vstack([R - Rs[0] for R in Rs[1:]])
    sv = np.linalg.svd(D, compute_uv=False)
    spread = max(np.degrees(np.arccos(np.clip((np.trace(Rs[0].T @ R) - 1) / 2, -1, 1))) for R in Rs[1:])
    if spread < MIN_SPREAD_DEG:
        raise ValueError(f"the torch orientations differ by only {spread:.1f} deg: tilt at least {MIN_SPREAD_DEG:.0f} deg")
    if sv[-1] < 0.1 * sv[0]:
        raise ValueError("the orientations turn about one axis only: add a tilt in another direction (sideways / twist)")
    t, P = x[:3], x[3:]
    residuals = np.array([np.linalg.norm(p + R @ t - P) for p, R in zip(ps, Rs)])
    return {"tip_tcp_m": t, "point_world_m": P, "residuals_m": residuals,
            "rms_m": float(np.sqrt(np.mean(residuals ** 2))), "singular_values": sv, "spread_deg": float(spread)}


# Quaternion helpers for the touch calibration targets.


def quat_multiply(a, b):
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def axis_quat(axis, degrees):
    half = np.radians(float(degrees)) / 2.0
    v = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}[axis]
    return np.array([v[0] * np.sin(half), v[1] * np.sin(half), v[2] * np.sin(half), np.cos(half)])


def tip_vector(quat_xyzw, tip):
    """World TCP -> wire tip for a TCP-frame vector tip, or a length along the torch axis."""
    tip = np.asarray(tip, float)
    R = quat_matrix(quat_xyzw)
    return R @ tip if tip.shape == (3,) else float(tip) * R[:, 2]


# ---- automatic plane-touch calibration: the wire tip touches one flat surface (Fastech DI0) at several spots
# with the start orientation (-> the plane normal) and at several tilts (-> the tip vector):
#     n . (p_i + R_i t) = d        (p_i, R_i: TCP at the DI0 edge; t: wire tip in the TCP frame; plane n, d)
# One plane observes the tip across the torch well (sin tilt) but its length along the torch weakly (1 - cos tilt):
# large tilts about two axes, plus a second set for averaging. The result reports the per-axis sigma.
DEFAULT_TOUCH_TILT_DEG = 35.0


def touch_tilts(max_tilt_deg=DEFAULT_TOUCH_TILT_DEG):
    """Tool x / y tilts at +-max and +-max/2 (8 touches)."""
    big = float(max_tilt_deg)
    if not 5.0 <= big <= 35.0:
        raise ValueError("touch calibration tilt must be 5..35 deg")
    return tuple((axis, sign * value) for value in (big, big / 2.0) for axis in ("x", "y") for sign in (1.0, -1.0))
TOUCH_SPOTS_MM = ((0.0, 0.0), (12.0, 0.0), (0.0, 12.0))


def touch_calibration_plan(start_position, start_quat, tip_model, max_tilt_deg=DEFAULT_TOUCH_TILT_DEG,
                           spots_mm=TOUCH_SPOTS_MM):
    """Touch targets above the start: [{"kind": "plane"|"tilt", "quat", "tip": modelled tip start point,
    "tcp": approach TCP}] - the modelled tip of every approach is at the start tip height (World XY offsets for the
    plane spots, tool-axis tilts at the first spot)."""
    q0 = np.asarray(start_quat, float) / np.linalg.norm(start_quat)
    tip0 = np.asarray(start_position, float) + tip_vector(q0, tip_model)
    plan = []
    for dx, dy in spots_mm:
        tip = tip0 + np.array([dx, dy, 0.0]) * 1e-3
        plan.append({"kind": "plane", "quat": q0, "tip": tip, "tcp": tip - tip_vector(q0, tip_model),
                     "label": f"plane spot ({dx:+.0f}, {dy:+.0f}) mm"})
    for axis, degrees in touch_tilts(max_tilt_deg):
        q = quat_multiply(q0, axis_quat(axis, degrees))
        q = q / np.linalg.norm(q)
        plan.append({"kind": "tilt", "quat": q, "tip": tip0, "tcp": tip0 - tip_vector(q, tip_model),
                     "label": f"tilt tool {axis} {degrees:+.0f} deg"})
    return plan


def plane_touch_calibration(positions, quats, kinds):
    """Wire tip from plane touches. kinds[i] == "plane": same-orientation touches at different spots (their TCPs
    span a plane parallel to the touched one -> normal n). Then linear least squares for t and d over all touches."""
    P = np.asarray(positions, float)
    Rs = [quat_matrix(q) for q in quats]
    plane = P[[i for i, k in enumerate(kinds) if k == "plane"]]
    if len(plane) < 3:
        raise ValueError("touch at least 3 spots with the start orientation (plane normal)")
    c = plane.mean(axis=0)
    _u, sv_plane, vt = np.linalg.svd(plane - c)
    if sv_plane[1] < 1e-3:
        raise ValueError("the plane spots are on one line")
    normal = vt[2] if vt[2][2] >= 0 else -vt[2]
    A = np.array([np.r_[normal @ R, -1.0] for R in Rs])
    b = np.array([-(normal @ p) for p in P])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    sv = np.linalg.svd(A, compute_uv=False)
    if sv[-1] < 0.01 * sv[0]:
        raise ValueError("the tilts do not determine the wire tip: tilt about two different axes")
    residuals = A @ x - b
    dof = max(1, len(b) - 4)
    sigma = np.sqrt(max(float(residuals @ residuals) / dof, 1e-12) * np.diag(np.linalg.inv(A.T @ A)))[:3]
    spread = max(np.degrees(np.arccos(np.clip((np.trace(Rs[0].T @ R) - 1) / 2, -1, 1))) for R in Rs[1:])
    return {"tip_tcp_m": x[:3], "tip_sigma_m": sigma, "plane_normal": normal, "plane_d_m": float(x[3]), "residuals_m": residuals,
            "rms_m": float(np.sqrt(np.mean(residuals ** 2))), "singular_values": sv, "spread_deg": float(spread)}


# ---- guided pivot calibration on one sharp point (operator 2026-11-06): the robot puts the torch 50 mm above the
# point (the bevel top corner from the scan) in each orientation, the operator jogs the wire onto it by keyboard, the
# touch (Fastech DI0) ends the jog, the robot lifts and turns to the next orientation. Tool x / y tilts and a twist
# about the torch axis around the start orientation observe the whole tip vector.
PIVOT_LIFT_M = 0.050
PIVOT_TILT_DEG = 15.0
PIVOT_TWIST_DEG = 20.0


def pivot_rotation_plan(point, start_quat, tip_model, tilt_deg=PIVOT_TILT_DEG, twist_deg=PIVOT_TWIST_DEG,
                        lift_m=PIVOT_LIFT_M, up=(0.0, 0.0, 1.0)):
    """Orientations around `point` (World): the start orientation first, then tool x / y tilts and a twist.
    [{"label", "quat", "high": TCP with the modelled tip lift_m away from the point along `up`}] - up = World +Z
    (1G, straight above) or World +Y (3G, the standing plate: toward the robot)."""
    if not 5.0 <= float(tilt_deg) <= 25.0 or not 0.0 <= float(twist_deg) <= 30.0:
        raise ValueError("pivot calibration: tilt 5..25 deg, twist 0..30 deg")
    if not 0.020 <= float(lift_m) <= 0.100:
        raise ValueError("pivot calibration: lift 20..100 mm")
    q0 = np.asarray(start_quat, float) / np.linalg.norm(start_quat)
    up = np.asarray(up, float) / np.linalg.norm(up)
    above = np.asarray(point, float) + up * float(lift_m)
    plan = []
    for axis, degrees in ((None, 0.0), ("x", tilt_deg), ("x", -tilt_deg), ("y", tilt_deg), ("y", -tilt_deg),
                          ("z", twist_deg), ("z", -twist_deg)):
        q = q0 if axis is None else quat_multiply(q0, axis_quat(axis, degrees))
        q = q / np.linalg.norm(q)
        plan.append({"label": "start orientation" if axis is None else f"tool {axis} {degrees:+.0f} deg",
                     "quat": q, "high": above - tip_vector(q, tip_model)})
    return plan


# ---- 3G randomized pivot orientations (operator 2026-11-12): instead of the fixed +-x / +-y tilts and +-twist, random
# tilts (random direction across the torch) and twists around the torch attitudes the 3G welds actually used (taught
# I / J, the root / fill / cap pass postures), so the tip and the corner are measured where they are used. Many random
# sets are drawn; the one kept has the smallest predicted error that still holds when any one orientation is skipped
# (IK / torch cable), and every orientation keeps the torch axis within RANDOM_PIVOT_MAX_FROM_UP_DEG of the plate normal.
RANDOM_PIVOT_COUNT = 7                      # the start attitude + 6 random ones (as many touches as the fixed plan)
RANDOM_PIVOT_TILT_DEG = (10.0, 20.0)        # torch axis tilt from the weld attitude (fixed plan: 15)
RANDOM_PIVOT_TWIST_DEG = 20.0               # twist about the torch axis, uniform +- (fixed plan: +-20)
RANDOM_PIVOT_MAX_FROM_UP_DEG = 40.0         # torch axis vs -up (into the plate): nozzle clear of the plate
RANDOM_PIVOT_MIN_SEPARATION_DEG = 6.0       # no two orientations (nearly) the same
RANDOM_PIVOT_CANDIDATE_SETS = 300
MIN_PIVOT_SV_RATIO = 0.1                    # pivot_calibration's own gate (one rotation axis only)


def _rotation_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1.0) / 2.0, -1.0, 1.0))))


def pivot_design_sigma(quats):
    """Predicted 1-sigma of the pivot solve per 1 m touch noise (least-squares covariance of [R_i -I][t; P]):
    (worst axis of the tip t, worst axis of the point P); inf when the orientations do not pass pivot_calibration."""
    Rs = [quat_matrix(q) for q in quats]
    if len(Rs) < MIN_SAMPLES:
        return float("inf"), float("inf")
    D = np.vstack([R - Rs[0] for R in Rs[1:]])
    sv = np.linalg.svd(D, compute_uv=False)
    spread = max(_rotation_deg(Rs[0], R) for R in Rs[1:])
    if spread < MIN_SPREAD_DEG or sv[-1] < MIN_PIVOT_SV_RATIO * sv[0]:
        return float("inf"), float("inf")
    A = np.vstack([np.hstack([R, -np.eye(3)]) for R in Rs])
    cov = np.linalg.inv(A.T @ A)
    return (float(np.sqrt(np.linalg.eigvalsh(cov[:3, :3]).max())), float(np.sqrt(np.linalg.eigvalsh(cov[3:, 3:]).max())))


def pivot_design_score(quats):
    """Worst predicted sigma (tip or point) over the full set and every set with one orientation skipped (the first,
    the start attitude, is always touched: it is the approach)."""
    worst = max(pivot_design_sigma(quats))
    for skip in range(1, len(quats)):
        worst = max(worst, *pivot_design_sigma([q for i, q in enumerate(quats) if i != skip]))
    return worst


def axis_from_up_deg(quat_xyzw, up):
    """Angle [deg] between the torch axis (tool +z) and -up (straight into the plate)."""
    up = np.asarray(up, float) / np.linalg.norm(up)
    return float(np.degrees(np.arccos(np.clip(-(quat_matrix(quat_xyzw)[:, 2] @ up), -1.0, 1.0))))


def _random_pivot_quat(base, rng, tilt_deg, twist_deg):
    tilt = rng.uniform(*tilt_deg)
    azimuth = rng.uniform(0.0, 360.0)
    twist = rng.uniform(-twist_deg, twist_deg)
    a = np.radians(azimuth)
    half = np.radians(tilt) / 2.0
    q_tilt = np.array([np.cos(a) * np.sin(half), np.sin(a) * np.sin(half), 0.0, np.cos(half)])
    q = quat_multiply(quat_multiply(base, q_tilt), axis_quat("z", twist))
    return q / np.linalg.norm(q), tilt, azimuth, twist


def random_pivot_plan(point, start_quat, tip_model, weld_quats=(), seed=None, count=RANDOM_PIVOT_COUNT,
                      tilt_deg=RANDOM_PIVOT_TILT_DEG, twist_deg=RANDOM_PIVOT_TWIST_DEG, lift_m=PIVOT_LIFT_M,
                      up=(0.0, 1.0, 0.0), max_from_up_deg=RANDOM_PIVOT_MAX_FROM_UP_DEG,
                      min_separation_deg=RANDOM_PIVOT_MIN_SEPARATION_DEG, candidate_sets=RANDOM_PIVOT_CANDIDATE_SETS,
                      lift_dir=None):
    """pivot_rotation_plan with random orientations: the start attitude first, then count - 1 random tilts (direction
    across the torch uniform, size in tilt_deg) and twists (+-twist_deg) about the start attitude or one of the
    weld_quats (the torch attitudes the welds used), each with the torch axis within max_from_up_deg of -up and
    min_separation_deg from the others. Of candidate_sets random sets the best pivot_design_score is kept.
    Returns {"plan": [{"label", "quat", "high", "tilt_deg", "azimuth_deg", "twist_deg", "from_up_deg"}], "seed",
    "score_mm_per_mm", "sigma_tip", "sigma_point"} (sigma: predicted error per unit touch noise).
    lift_dir: where "high" (the modelled tip lift_m from the point) lies, when not along `up` (the plate normal the
    torch-axis limit is measured from) - the H-beam 1G end tab: plate normal World +Z, lifted toward the robot (+Y)."""
    lo, hi = (float(v) for v in tilt_deg)
    if not 5.0 <= lo <= hi <= 25.0 or not 0.0 <= float(twist_deg) <= 30.0:
        raise ValueError("random pivot calibration: tilt 5..25 deg, twist 0..30 deg")
    if not 0.020 <= float(lift_m) <= 0.100:
        raise ValueError("pivot calibration: lift 20..100 mm")
    if not 5 <= int(count) <= 12:
        raise ValueError("random pivot calibration: 5..12 orientations")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    rng = np.random.default_rng(int(seed))
    q0 = np.asarray(start_quat, float) / np.linalg.norm(start_quat)
    bases = [q0] + [np.asarray(q, float) / np.linalg.norm(q) for q in weld_quats]
    up = np.asarray(up, float) / np.linalg.norm(up)
    lift = up if lift_dir is None else np.asarray(lift_dir, float) / np.linalg.norm(lift_dir)
    above = np.asarray(point, float) + lift * float(lift_m)
    R0 = quat_matrix(q0)
    best = None
    for _set in range(int(candidate_sets)):
        chosen = []
        for _draw in range(200):
            if len(chosen) == count - 1:
                break
            base = bases[int(rng.integers(len(bases)))]
            q, tilt, azimuth, twist = _random_pivot_quat(base, rng, (lo, hi), float(twist_deg))
            R = quat_matrix(q)
            if axis_from_up_deg(q, up) > max_from_up_deg:
                continue
            if min([_rotation_deg(R0, R)] + [_rotation_deg(quat_matrix(c[0]), R) for c in chosen]) < min_separation_deg:
                continue
            chosen.append((q, tilt, azimuth, twist))
        if len(chosen) < count - 1:
            continue
        score = pivot_design_score([q0] + [c[0] for c in chosen])
        if np.isfinite(score) and (best is None or score < best[0]):
            best = (score, chosen)
    if best is None:
        raise ValueError(f"no random orientation set passes (torch axis within {max_from_up_deg:.0f} deg of the plate "
                         f"normal, tilt {lo:.0f}..{hi:.0f} deg): check the start attitude")
    score, chosen = best
    plan = [{"label": "start orientation", "quat": q0, "high": above - tip_vector(q0, tip_model), "tilt_deg": 0.0,
             "azimuth_deg": 0.0, "twist_deg": 0.0, "from_up_deg": axis_from_up_deg(q0, up)}]
    for index, (q, tilt, azimuth, twist) in enumerate(chosen, 1):
        plan.append({"label": f"random {index}: tilt {tilt:.0f} deg @ {azimuth:.0f} deg, twist {twist:+.0f} deg",
                     "quat": q, "high": above - tip_vector(q, tip_model), "tilt_deg": float(tilt),
                     "azimuth_deg": float(azimuth), "twist_deg": float(twist), "from_up_deg": axis_from_up_deg(q, up)})
    sigma_tip, sigma_point = pivot_design_sigma([t["quat"] for t in plan])
    return {"plan": plan, "seed": int(seed), "score": float(score), "sigma_tip": sigma_tip, "sigma_point": sigma_point}


def handeye_shift_for_tip(tip_old, tip_new, attitude_xyzw, R_world_laser):
    """laser_link translation change of a hand-eye fitted to wire-tip truths taken in one torch attitude with the tip
    model tip_old, when the real tip is tip_new (TCP-frame vectors [m]): the truths move by R_att (new - old)."""
    delta_world = quat_matrix(attitude_xyzw) @ (np.asarray(tip_new, float) - np.asarray(tip_old, float))
    return np.asarray(R_world_laser, float).T @ delta_world, delta_world
