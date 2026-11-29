"""Reconstruct a display-only flat specimen from its plate design and registered scan."""

from dataclasses import dataclass
import math

import numpy as np

from construct_robot.application.plate_preview_geometry import PlateViewRegistration, plate_view_registration


@dataclass(frozen=True)
class PlateMesh:
    name: str
    vertices: np.ndarray  # Workpiece coordinates, metres
    faces: np.ndarray


@dataclass(frozen=True)
class PlateReconstruction:
    registration: PlateViewRegistration
    solids: tuple
    measured_plates: PlateMesh
    measured_groove: PlateMesh
    stations: np.ndarray
    across: np.ndarray
    heights: np.ndarray
    prism_profiles: tuple  # End profiles in scan coordinates for drawing sections

    def section(self, station):
        """A registered transverse slice and the corresponding completed plate outlines."""
        index = int(np.argmin(abs(self.stations - station)))
        station = self.stations[index]
        local = np.column_stack((np.full(len(self.across), station), self.across, self.heights[index]))
        outlines = []
        for start, goal in self.prism_profiles:
            span = goal[0, 0] - start[0, 0]
            if start[0, 0] <= station <= goal[0, 0]:
                profile = start + (station - start[0, 0]) / span * (goal - start)
                outlines.append(self.registration.workpiece(np.vstack((profile, profile[0]))))
        return self.registration.workpiece(local), outlines


def _opening_edges(registration, estimate, thickness, run):
    corners = estimate["groove"].get("opening_landmarks_world_m") or {}
    order = ("E", "S") if estimate.get("weld_direction") == "E->S" else ("S", "E")
    gap = float(estimate["groove"].get("root_gap_mm") or estimate["specimen"]["root_gap_mm"]) * .001
    edges = []
    for name, offset in (("square_top", 0.), ("bevel_top", gap + run)):
        record = corners.get(name) or {}
        if all(end in record for end in order):
            edge = registration.scan_coordinates([record[end] for end in order])
        else:
            edge = np.array([[0., offset, thickness], [registration.length, offset, thickness]])
        if not np.isfinite(edge).all() or edge[0, 0] >= edge[1, 0]:
            raise ValueError(f"Invalid scan landmarks for {name}")
        edges.append(edge)
    return edges


def _at_edge(edge, x):
    a = (x - edge[0, 0]) / (edge[1, 0] - edge[0, 0])
    return edge[0, 1:] + a[:, None] * (edge[1, 1:] - edge[0, 1:])


def _top_slope(points, edge, side, width):
    # Fit only the measured plate tops. Anchor the plane to the detected groove lip at both ends.
    x = points[:, 0]
    rel = points[(x > edge[0, 0] + .006) & (x < edge[1, 0] - .006)]
    yc, zc = _at_edge(edge, rel[:, 0]).T
    y, z = rel[:, 1] - yc, rel[:, 2] - zc
    keep = (side * y > .006) & (side * y < width) & (np.abs(z) < .0015)
    if np.count_nonzero(keep) < 30:
        return 0.
    slope = float(y[keep] @ z[keep] / (y[keep] @ y[keep]))
    keep &= abs(z - slope * y) < .0008
    return float(y[keep] @ z[keep] / (y[keep] @ y[keep])) if np.count_nonzero(keep) >= 30 else slope


def _prism(registration, name, profiles):
    count = profiles.shape[1]
    faces = [(0, i + 1, i) for i in range(1, count - 1)]
    faces.extend((count, count + i, count + i + 1) for i in range(1, count - 1))
    for i in range(count):
        j = (i + 1) % count
        faces.extend(((i, j, j + count), (i, j + count, i + count)))
    winding = slice(None, None, -1) if np.linalg.det(registration.scan_axes) < 0 else slice(None)
    return PlateMesh(name, registration.workpiece(profiles.reshape(-1, 3)), np.asarray(faces)[:, winding])


def _lofted_solids(registration, square, bevel, slopes, widths, thickness, run, root_face, backing):
    profiles = []
    for edge, width, slope, side in zip((square, bevel), widths, slopes, (-1, 1), strict=True):
        root_y = edge[:, 1] - (run if side > 0 else 0.)
        outer_y = root_y + side * width
        outer_z = edge[:, 2] + slope * (outer_y - edge[:, 1])
        root = np.column_stack((edge[:, 0], root_y, edge[:, 2] - thickness))
        outer_bottom = np.column_stack((edge[:, 0], outer_y, outer_z - thickness))
        outer_top = np.column_stack((edge[:, 0], outer_y, outer_z))
        profile = ((outer_bottom, root, edge, outer_top) if side < 0 else (root, outer_bottom, outer_top, edge))
        if side > 0 and root_face > 0.:
            profile += (root + [0., 0., root_face],)
        profiles.append(np.stack(profile, axis=1))
    names = ["square_plate", "bevel_plate"]
    if backing is not None:
        width, depth = backing
        x = np.array([0., registration.length])
        a, b = _at_edge(square, x), _at_edge(bevel, x)
        centre = .5 * (a + b - [run, 0.]) - [0., thickness]
        offsets = np.array([[-width / 2, -depth], [width / 2, -depth], [width / 2, 0.], [-width / 2, 0.]])
        profiles.append(np.concatenate((np.broadcast_to(x[:, None, None], (2, 4, 1)), centre[:, None] + offsets), axis=2))
        names.append("backing")
    return tuple(_prism(registration, name, profile) for name, profile in zip(names, profiles, strict=True)), tuple(profiles)


def _binned_surface(points, x_edges, y_edges):
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    x, y, z = points.T
    ix, iy = np.searchsorted(x_edges, x, side="right") - 1, np.searchsorted(y_edges, y, side="right") - 1
    keep = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    groups, z = ix[keep] * ny + iy[keep], z[keep]
    order = np.lexsort((z, groups))
    group, start, count = np.unique(groups[order], return_index=True, return_counts=True)
    valid = count >= 5
    start, count = start[valid], count[valid]
    low = order[start + (count - 1) // 2]
    high = order[start + count // 2]
    heights = np.full((nx, ny), np.nan)
    heights.flat[group[valid]] = .5 * (z[low] + z[high])
    return heights


def _surface_mesh(registration, name, xyz, supported):
    indices = np.arange(supported.size).reshape(supported.shape)
    a, b, c, d = indices[:-1, :-1], indices[1:, :-1], indices[1:, 1:], indices[:-1, 1:]
    faces = np.stack((np.stack((a, b, c), axis=-1), np.stack((a, c, d), axis=-1))).reshape(-1, 3)
    faces = faces[np.all(supported.ravel()[faces], axis=1)]
    z = xyz[:, 2]
    faces = faces[np.ptp(z[faces], axis=1) <= .002]
    used, remapped = np.unique(faces, return_inverse=True)
    if np.linalg.det(registration.scan_axes) < 0:
        remapped = remapped.reshape(-1, 3)[:, ::-1]
    return PlateMesh(name, registration.workpiece(xyz[used]), remapped.reshape(-1, 3))


def reconstruct_plate(preview, points, estimate, design, *, backing_width_mm):
    """Combine the design solids and measured surfaces. Meshes stop wherever scan support stops."""
    registration = plate_view_registration(preview)
    thickness = float(design["thickness_mm"]) * .001
    root_face = float(design.get("root_face_mm", 0.)) * .001
    run = (thickness - root_face) * math.tan(math.radians(design["bevel_angle_deg"]))
    widths = np.asarray(design["plate_widths_mm"], float) * .001
    if design.get("bevel_side") == "left":
        widths = widths[::-1]  # the job's left/right order becomes square/bevel
    backing = (float(backing_width_mm) * .001, float(design["backing_thickness_mm"]) * .001) if design.get("backing") else None
    square, bevel = _opening_edges(registration, estimate, thickness, run)

    local = registration.scan_coordinates(points)
    lo, hi = min(square[0, 0], bevel[0, 0]), max(square[1, 0], bevel[1, 0])
    x, y, z = local.T
    y_min, y_max = square[:, 1].min() - widths[0], bevel[:, 1].max() - run + widths[1]
    local = local[(x >= lo) & (x <= hi) & (y >= y_min) & (y <= y_max) & (z >= -.002) & (z <= thickness + .004)]
    slopes = tuple(_top_slope(local[::19], edge, side, width) for edge, side, width in
                   zip((square, bevel), (-1, 1), widths, strict=True))
    solids, profiles = _lofted_solids(registration, square, bevel, slopes, widths, thickness, run, root_face, backing)

    xs, ys, zs = local.T
    edge_l, edge_r = _at_edge(square, xs), _at_edge(bevel, xs)
    square_y, square_z = edge_l.T
    bevel_y, bevel_z = edge_r.T
    dy_l, dy_r = ys - square_y, ys - bevel_y
    on_square = ((xs >= square[0, 0]) & (xs <= square[1, 0]) & (dy_l <= 0.) & (dy_l >= -widths[0])
                 & (np.abs(zs - square_z - slopes[0] * dy_l) <= .0013))
    on_bevel = ((xs >= bevel[0, 0]) & (xs <= bevel[1, 0]) & (dy_r >= 0.) & (dy_r <= widths[1] - run)
                & (np.abs(zs - bevel_z - slopes[1] * dy_r) <= .0013))
    in_groove = ((xs >= max(square[0, 0], bevel[0, 0])) & (xs <= min(square[1, 0], bevel[1, 0]))
                 & (dy_l > 0.) & (dy_r < 0.) & (zs >= np.minimum(square_z, bevel_z) - thickness - .0008)
                 & (zs <= np.maximum(square_z, bevel_z) + .003))
    x_edges = np.linspace(lo, hi, math.ceil((hi - lo) / .001) + 1)
    near = np.arange(square[:, 1].min() - .006, bevel[:, 1].max() + .006, .00025)
    y_edges = np.r_[np.linspace(y_min, near[0], math.ceil((near[0] - y_min) / .0025) + 1)[:-1], near,
                    np.linspace(near[-1], y_max, math.ceil((y_max - near[-1]) / .0025) + 1)[1:]]
    heights = _binned_surface(local[on_square | on_bevel | in_groove], x_edges, y_edges)
    x, y = ((axis[1:] + axis[:-1]) * .5 for axis in (x_edges, y_edges))
    xyz = np.stack((*np.meshgrid(x, y, indexing="ij"), heights), axis=-1).reshape(-1, 3)
    opening = (y[None, :] > _at_edge(square, x)[:, :1]) & (y[None, :] < _at_edge(bevel, x)[:, :1])
    finite = np.isfinite(heights)
    plates = _surface_mesh(registration, "measured_plate_tops", xyz, finite & ~opening)
    groove = _surface_mesh(registration, "measured_groove", xyz, finite & opening)
    return PlateReconstruction(registration, solids, plates, groove, x, y, heights, profiles)
