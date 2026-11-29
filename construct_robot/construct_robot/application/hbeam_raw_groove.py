"""The 1G groove measured directly from a capture's raw laser profiles (operator 2026-11-28: the Hongik end estimate
is not repeatable - the same unmoved specimen came out 9 mm off at 04:47 and 1.8 mm off at 05:26 - and a target
built on it drove the torch into the column wall).

Points: per profile the flange pose at the sensor time (robot_T_base_flange interpolated) @ the recorded
T_flange_opt; point = F[:3,3] + (x F[:3,0] + z F[:3,2]) / 1000 (the estimator's own reconstruction). Sections
across the joint in a fixed seam frame give the bevel lip corner and the bevel root; their change between two
captures is how far the groove moved. Pure numpy, no estimator.
"""

import json
from pathlib import Path

import numpy as np

END_STATIONS_MM = {"S": (10., 15., 20., 25.), "E": (175., 180., 185., 190.)}
SECTION_HALF_MM = .5


def capture_points(result_path, frame):
    """Raw points of a capture (LAB_HBEAM_RESULT.json) in the seam frame `frame` = (origin base m, u, w, n), mm."""
    result = json.loads(Path(result_path).read_text(encoding="utf-8"))
    capture = json.loads((Path(result["run_dir"]) / "capture.json").read_text(encoding="utf-8"))
    origin, u, w, n = (np.asarray(v, float) for v in frame)
    out = []
    for leg in sorted((Path(capture["out_dir"]) / "legs").glob("*/raw.npz")):
        data = np.load(leg)
        mount = np.asarray(json.loads(str(data["calib_json"]))["T_flange_opt"], float)
        x, z = data["sensor_x_mm"].astype(float), data["sensor_z_mm"].astype(float)
        valid = z > 0
        sensor_t, robot_t = data["sensor_t_rx_ns"].astype(float), data["robot_t_rx_ns"].astype(float)
        flange = data["robot_T_base_flange"]
        i = np.clip(np.searchsorted(robot_t, sensor_t), 1, len(robot_t) - 1)
        a = np.clip((sensor_t - robot_t[i - 1]) / (robot_t[i] - robot_t[i - 1]), 0., 1.)
        pose = flange[i].copy()
        pose[:, :3, 3] = flange[i - 1][:, :3, 3] * (1. - a[:, None]) + flange[i][:, :3, 3] * a[:, None]
        sensor = pose @ mount
        points = sensor[:, None, :3, 3] + (x[..., None] * sensor[:, None, :3, 0]
                                           + z[..., None] * sensor[:, None, :3, 2]) / 1000.
        p = points[valid] - origin
        out.append(np.stack((p @ u, p @ w, p @ n), axis=-1) * 1000.)
    if not out:
        raise ValueError(f"{Path(result_path).parent.name}: no raw legs")
    return np.concatenate(out)


def section(points, station_mm, half_mm=SECTION_HALF_MM):
    """Lip corner and bevel root (w, n mm) of the section at `station_mm` along u (+w toward the column wall)."""
    found = section_landmarks(points, station_mm, half_mm)
    return found["lip"], found["root"]


def section_landmarks(points, station_mm, half_mm=SECTION_HALF_MM):
    """{lip, root, wall_corner} (w, n mm) of the section at `station_mm`: the top-surface line and its end (lip),
    the floor height, the bevel line down to the floor (root = bevel x floor) and the floor's end at the column wall
    (wall_corner = floor x wall)."""
    q = points[np.abs(points[:, 0] - station_mm) < half_mm][:, 1:]
    q = q[(q[:, 0] > -60.) & (q[:, 0] < 40.) & (q[:, 1] > -10.) & (q[:, 1] < 60.)]
    wall_band = q[(q[:, 1] > 15.) & (q[:, 1] < 40.)]
    if len(q) < 50 or len(wall_band) < 5:
        raise ValueError(f"too few points at u {station_mm:g} mm")
    wall = np.percentile(wall_band[:, 0], 5)
    top = q[(q[:, 0] > wall - 45.) & (q[:, 0] < wall - 20.) & (q[:, 1] > 3.)]
    if len(top) < 10:
        raise ValueError(f"no top surface at u {station_mm:g} mm")
    slope, offset = np.polyfit(top[:, 0], top[:, 1], 1)
    h = q[:, 1] - (slope * q[:, 0] + offset)
    on_top = (np.abs(h) < .6) & (q[:, 0] < wall - 2.)
    corner_w = np.percentile(q[on_top, 0], 99.5)
    deep = (h < -8.) & (q[:, 0] > corner_w) & (q[:, 0] < wall + 1.)
    if deep.sum() < 5:
        raise ValueError(f"no groove floor at u {station_mm:g} mm")
    floor = np.median(h[deep])
    on_floor = (np.abs(h - floor) < .5) & (q[:, 0] > corner_w) & (q[:, 0] < wall + 1.)
    root_w = np.percentile(q[on_floor, 0], 1)
    bevel = (h < -1.5) & (h > floor + 1.5) & (q[:, 0] > corner_w - 1.) & (q[:, 0] < root_w + 1.)
    if bevel.sum() > 8:
        m, c = np.polyfit(h[bevel], q[bevel, 0], 1)
        corner_w, root_w = c, m * floor + c
    wall_w = np.percentile(q[on_floor, 0], 99)
    corner = np.array((corner_w, slope * corner_w + offset))
    root = np.array((root_w, slope * root_w + offset + floor))
    return dict(lip=corner, root=root, wall_corner=np.array((wall_w, slope * wall_w + offset + floor)))


def groove_ends(points):
    """{"S" / "E": (corner, root)} - the median over the sections near each end."""
    out = {}
    for end, stations in END_STATIONS_MM.items():
        rows = []
        for station in stations:
            try:
                rows.append(np.concatenate(section(points, station)))
            except ValueError:
                continue
        if len(rows) < 2:
            raise ValueError(f"the groove near {end} could not be measured from the raw points")
        median = np.median(rows, axis=0)
        out[end] = (median[:2], median[2:])
    return out


def groove_shift(before_result, after_result, frame):
    """{"S" / "E": base-frame shift m} of the measured groove (mean of lip corner and bevel root, across and up the
    joint) from `before_result` to `after_result`, both measured in the same seam frame."""
    origin, u, w, n = (np.asarray(v, float) for v in frame)
    before, after = (groove_ends(capture_points(path, frame)) for path in (before_result, after_result))
    shifts = {}
    for end in END_STATIONS_MM:
        delta = np.mean([after[end][k] - before[end][k] for k in (0, 1)], axis=0) * .001
        shifts[end] = delta[0] * w + delta[1] * n
    return shifts


def seam_frame(result_path):
    """A capture's estimate seam frame (origin base m, u, w, n) - only a measuring frame here."""
    estimate = json.loads((Path(result_path).parent / "ends/end_estimate.json").read_text(encoding="utf-8"))
    frame = estimate["seam_frame"]
    return (np.asarray(frame["S_mm"], float) * .001, *(np.asarray(frame[k], float) for k in "uwn"))


REGISTRATION_SCHEMA = "construct_robot.hbeam_raw_registration/1"
MAX_REGISTRATION_RESIDUAL_M = .001


def _estimated_line(points_base, frame, station_mm):
    """The estimator's landmark line (N x 3 base m) at a station along the measuring frame's u."""
    origin, u = frame[0], frame[1]
    along = (np.asarray(points_base, float) - origin) @ u * 1000.
    order = np.argsort(along)
    return np.array([np.interp(station_mm, along[order], np.asarray(points_base, float)[order, i]) for i in range(3)])


def registration(result_path):
    """base_from_scan (4x4) that puts the capture's ESTIMATED groove on its RAW-measured groove: the rigid fit of the
    estimator's lip corner and bevel root at both ends onto the raw sections' (same stations). Applied to the
    estimate's sections and fitted scene it gives the specimen where the laser really saw it. Cached next to the
    estimate; ValueError when the raw groove cannot be measured or the fit leaves more than 1 mm."""
    result_path = Path(result_path)
    ends_dir = result_path.parent / "ends"
    estimate_file = ends_dir / "end_estimate.json"
    stamp = [estimate_file.stat().st_mtime_ns, estimate_file.stat().st_size]
    cache = ends_dir / "raw_registration.json"
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("schema") == REGISTRATION_SCHEMA and saved.get("estimate") == stamp:
            return saved
    frame = seam_frame(result_path)
    origin, u, w, n = frame
    measured = groove_ends(capture_points(result_path, frame))
    sections = np.load(ends_dir / "sections.npz")
    estimated, raw, landmarks = [], [], {}
    for end, stations in END_STATIONS_MM.items():
        station = float(np.mean(stations))
        landmarks[end] = {}
        for name, key, point in (("corner", "groove_top_m", measured[end][0]), ("root", "bevel_root_m", measured[end][1])):
            estimated.append(_estimated_line(sections[key], frame, station))
            raw.append(origin + (station * u + point[0] * w + point[1] * n) * .001)
            landmarks[end][name] = raw[-1].tolist()
    a, b = np.asarray(estimated), np.asarray(raw)
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    left, _, right = np.linalg.svd((a - ca).T @ (b - cb))
    rotation = right.T @ np.diag([1., 1., np.sign(np.linalg.det(right.T @ left.T))]) @ left.T
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, cb - rotation @ ca
    residual = np.linalg.norm(a @ rotation.T + transform[:3, 3] - b, axis=1)
    if not np.isfinite(transform).all() or residual.max() > MAX_REGISTRATION_RESIDUAL_M:
        raise ValueError(f"{result_path.parent.name}: 원시 점 홈과 추정 홈을 맞출 수 없습니다 "
                         f"(잔차 {residual.max() * 1000:.2f} mm)")
    direction = np.asarray(landmarks["E"]["root"]) - np.asarray(landmarks["S"]["root"])
    document = dict(schema=REGISTRATION_SCHEMA, estimate=stamp, base_from_scan=transform.tolist(),
                    rotation_deg=float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.) / 2., -1., 1.)))),
                    shift_mm=((rotation @ ca + transform[:3, 3] - ca) * 1000.).tolist(),
                    residual_mm=(residual * 1000.).tolist(), landmarks_base_m=landmarks,
                    seam_direction_S_to_E_base=(direction / np.linalg.norm(direction)).tolist())
    cache.write_text(json.dumps(document, indent=1), encoding="utf-8")
    return document


DIAGNOSTIC_SCHEMA = "construct_robot.hbeam_raw_diagnostic/1"
DIAGNOSTIC_POINTS = 700


def p1_rule_1g(found):
    """Operator 2026-11-28: the 1G P1 wire tip "between the root-face centre and the bevel x root corner, about the
    middle" - halfway from the bevel root to the floor's centre."""
    centre = (found["root"] + found["wall_corner"]) / 2.
    return (found["root"] + centre) / 2.


def diagnostic(result_path):
    """Per seam end the raw section near it (World-free base m): landmark medians, the 1G P1 rule point and a thinned
    slice of the raw points at its middle station. Cached in ends/raw_diagnostic.json."""
    result_path = Path(result_path)
    ends_dir = result_path.parent / "ends"
    estimate_file = ends_dir / "end_estimate.json"
    stamp = [estimate_file.stat().st_mtime_ns, estimate_file.stat().st_size]
    cache = ends_dir / "raw_diagnostic.json"
    if cache.is_file():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved.get("schema") == DIAGNOSTIC_SCHEMA and saved.get("estimate") == stamp:
            return saved
    frame = seam_frame(result_path)
    origin, u, w, n = frame
    points = capture_points(result_path, frame)
    base = lambda station, wn: (origin + (station * u + wn[0] * w + wn[1] * n) * .001).tolist()   # noqa: E731
    ends = {}
    for end, stations in END_STATIONS_MM.items():
        rows = []
        for station in stations:
            try:
                rows.append(section_landmarks(points, station))
            except ValueError:
                continue
        if len(rows) < 2:
            raise ValueError(f"the groove near {end} could not be measured from the raw points")
        found = {name: np.median([row[name] for row in rows], axis=0) for name in rows[0]}
        found["floor_centre"] = (found["root"] + found["wall_corner"]) / 2.
        found["rule_1g_p1"] = p1_rule_1g(found)
        station = float(np.mean(stations))
        middle = float(stations[len(stations) // 2])
        near = points[np.abs(points[:, 0] - middle) < SECTION_HALF_MM]
        near = near[(near[:, 1] > -35.) & (near[:, 1] < 25.) & (near[:, 2] > -8.) & (near[:, 2] < 30.)]
        near = near[:: max(1, len(near) // DIAGNOSTIC_POINTS)]
        ends[end] = dict(station_mm=station,
                         landmarks_base_m={name: base(station, wn) for name, wn in found.items()},
                         landmarks_section_mm={name: wn.tolist() for name, wn in found.items()},
                         points_base_m=[(origin + p * .001 @ np.vstack((u, w, n))).tolist() for p in near])
    document = dict(schema=DIAGNOSTIC_SCHEMA, estimate=stamp, ends=ends,
                    axes_base=dict(u=u.tolist(), w=w.tolist(), n=n.tolist()))
    cache.write_text(json.dumps(document), encoding="utf-8")
    return document
