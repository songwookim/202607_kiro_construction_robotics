"""Measured and nominal sections in the same registration as the flat-plate pass."""

from dataclasses import dataclass
import math

import numpy as np

from construct_robot.core.bevel_toe import section_profile
from construct_robot.core.groove_estimate import DEFAULT_SPEC
from construct_robot.core.scan_reference import SeamFrame


PLATE_END_INSET_M = 0.0006


@dataclass(frozen=True)
class PlateViewGeometry:
    origin: np.ndarray
    axes: np.ndarray
    sections: np.ndarray
    design: np.ndarray


@dataclass(frozen=True)
class PlateViewRegistration:
    scan_start: np.ndarray
    scan_axes: np.ndarray
    length: float
    corrected: np.ndarray
    section_axes: np.ndarray
    origin: np.ndarray
    axes: np.ndarray
    nominal_gap_m: float
    nominal_depth_m: float
    nominal_bevel_width_m: float
    material_length_m: float | None = None
    datum_landmarks: dict | None = None
    top_section: dict | None = None

    @property
    def nominal_opening_m(self):
        return self.nominal_gap_m + self.nominal_bevel_width_m

    def scan_coordinates(self, points):
        return (np.asarray(points) - self.scan_start) @ self.scan_axes

    def world(self, local):
        along, across, height = np.asarray(local).T
        return (self.corrected[0] + (along / self.length)[:, None] * (self.corrected[1] - self.corrected[0]) +
                across[:, None] * self.section_axes[:, 0] + height[:, None] * self.section_axes[:, 1])

    def workpiece(self, local):
        return (self.world(local) - self.origin) @ self.axes


def plate_section_registration(data, offsets=None):
    """Place the design section in weld order, using the measured shoulders when supplied."""
    frame = data["frame"]
    spec = {**DEFAULT_SPEC, **data["specimen"]}
    nominal_gap = float(spec["root_gap_mm"]) * .001
    if not math.isfinite(nominal_gap) or nominal_gap <= 0.0:
        raise ValueError("평판 기준형상의 루트갭을 확인하세요.")
    nominal_depth = float(spec["thickness_mm"]) * .001
    if not math.isfinite(nominal_depth) or nominal_depth <= 0.0:
        raise ValueError("평판 기준형상의 두께를 확인하세요.")
    nominal_bevel_width = nominal_depth * math.tan(math.radians(float(spec["bevel_angle_deg"])))
    gap = float(data["root_gap_mm"] or spec["root_gap_mm"]) * .001
    bevel = frame.w * data["bevel_sign_w"]
    order = (1, 0) if data["weld_direction"] == "E->S" else (0, 1)
    top_section = data.get("top_section")
    if top_section is not None:
        lip = np.asarray(top_section["square_top_m"], dtype=float)
        normal = np.asarray(top_section["normal_world"], dtype=float)
        if (lip.shape != (2, 3) or normal.shape != (3,) or not np.isfinite(lip).all()
                or not np.isclose(np.linalg.norm(normal), 1.) or normal @ frame.n <= 0.):
            raise ValueError("평판 상면과 수직벽 윗모서리 측정을 확인하세요.")
        delta = lip[1] - lip[0]
        along = delta - (delta @ normal) * normal
        if along @ (data["ends"][order[1]] - data["ends"][order[0]]) <= 0.:
            raise ValueError("상면에서 수직벽 윗모서리의 START·GOAL 순서를 확인하세요.")
        scanned_frame = SeamFrame.from_estimate(along, normal)
        root = lip[0] - nominal_depth * normal
        square = np.stack((root, root + along))
    else:
        square = np.asarray([data["square_ends"][i] if data["square_ends"][i] is not None else
                             data["ends"][i] - gap * bevel for i in order], dtype=float)
        scanned_frame = SeamFrame.from_estimate(square[1] - square[0], frame.n)
    travel = scanned_frame.u
    bevel = scanned_frame.w if scanned_frame.w @ bevel > 0.0 else -scanned_frame.w
    length = float((square[1] - square[0]) @ travel)
    if "taught_length_m" in data:
        length = float(data["taught_length_m"])
        if not math.isfinite(length) or length <= 2 * PLATE_END_INSET_M:
            raise ValueError("시편 설계 길이가 양끝 용접 여유보다 커야 합니다.")
        square[1] = square[0] + length * travel
    scan_axes = np.column_stack((travel, bevel, scanned_frame.n))
    section_axes = scan_axes[:, 1:]
    if (transform := data.get("touch_transform")) is not None:
        corrected = transform.apply(square)
        corrected_frame = transform.rotated_frame(scanned_frame)
        section_axes = transform.rotation @ section_axes
    else:
        offsets = (np.zeros((2, 3)) if offsets is None else
                   np.asarray([frame.to_world(offsets[end]) for end in ("start", "goal")]))
        corrected = square + offsets
        corrected_frame = SeamFrame.from_estimate(corrected[1] - corrected[0], frame.n)
    axes = np.column_stack((corrected_frame.u, corrected_frame.w, corrected_frame.n))
    return PlateViewRegistration(square[0], scan_axes, length, corrected, section_axes, corrected.mean(axis=0), axes,
                                 nominal_gap, nominal_depth, nominal_bevel_width, data.get("material_length_m"),
                                 data.get("datum_landmarks"), top_section)


def plate_view_registration(preview):
    return plate_section_registration(preview.geometry, preview.offsets)


def preview_geometry(preview, points):
    """Prepare section line pairs in World. The raw cloud remains in its recorded registration."""
    data = preview.geometry
    registration = plate_view_registration(preview)
    spec = {**DEFAULT_SPEC, **data["specimen"]}
    nominal_gap = registration.nominal_gap_m
    gap = float(data["root_gap_mm"] or spec["root_gap_mm"]) * .001
    thickness = registration.nominal_depth_m
    length = registration.length

    # Sample both ends closely, then at roughly 20 mm spacing through the span.
    stations = np.unique(np.clip(np.r_[.002, .006, .012, np.linspace(.002, length - .002, math.ceil(length / .020) + 1),
                                       length - .012, length - .006], .001, length - .001))
    width = max(gap, nominal_gap) + registration.nominal_bevel_width_m
    across_range = (-.018, math.ceil((width + .018) / .00025) * .00025)

    def world_section(station, profile):
        return registration.world(np.column_stack((np.full(len(profile), station), profile)))

    # Project once, remove the surrounding fixture, and reuse the estimator's binned median profile.
    travel = registration.scan_axes[:, 0]
    along = np.einsum("ij,j->i", points, travel) - registration.scan_start @ travel
    nearby = (along >= 0.0) & (along <= length)
    local = registration.scan_coordinates(points[nearby])
    across, height = local[:, 1:].T
    keep = ((across >= across_range[0]) & (across < across_range[1]) &
            (height >= -.003) & (height <= thickness + .006))
    local = local[keep]
    section_pairs = []
    basis = np.eye(3)
    for station in stations:
        low, high = station - .0015, station + .0015
        crop = local[(local[:, 0] >= low) & (local[:, 0] <= high)]
        if not len(crop):
            continue
        widths, heights = section_profile(crop, np.zeros(3), *basis, (low, high), across_range, min_points=3)
        supported = np.isfinite(heights)
        adjacent = supported[:-1] & supported[1:]
        profile = np.column_stack((widths, heights))
        pairs = np.stack((profile[:-1][adjacent], profile[1:][adjacent]), axis=1).reshape(-1, 2)
        section_pairs.append(world_section(station, pairs))

    # The nominal single-bevel cross-section from the estimate's specimen specification.
    top = registration.nominal_opening_m
    profile = np.array([[-.018, thickness], [0., thickness], [0., 0.], [nominal_gap, 0.],
                        [top, thickness], [top + .018, thickness]])
    wireframe = np.asarray([world_section(station, profile) for station in np.r_[0.0, stations, length]])
    sections = np.stack((wireframe[:, :-1], wireframe[:, 1:]), axis=2).reshape(-1, 3)
    rails = np.stack((wireframe[0], wireframe[-1]), axis=1).reshape(-1, 3)
    measured = np.concatenate(section_pairs) if section_pairs else np.empty((0, 3))
    return PlateViewGeometry(registration.origin, registration.axes, measured,
                             np.concatenate((sections, rails)))
