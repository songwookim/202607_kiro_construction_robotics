"""Optional native implementation of the endpoint estimator's lateral search."""

import ctypes
from pathlib import Path

import numpy as np


try:
    _native = ctypes.CDLL(str(Path(__file__).with_name("hbeam_lateral_costs.so")))
except OSError:
    _native = None

_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_indices = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
_bytes = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


def _bind(name, arguments):
    kernel = getattr(_native, name, None)
    if kernel is not None:
        kernel.argtypes = arguments
        kernel.restype = None
    return kernel


_kernel = _bind("hbeam_lateral_costs", [ctypes.c_size_t, _array, _array, _array, _array, _array, _array,
                                       ctypes.c_size_t, _array, ctypes.c_size_t, _array, _array])
_visibility = _bind("hbeam_blocked_intervals", [ctypes.c_size_t, _array, _array, ctypes.c_size_t, _array,
                                              _array, _array, ctypes.c_double, _array, _array])
_associate = _bind("hbeam_associate_section", [ctypes.c_size_t, _array, ctypes.c_size_t, _array, _array, _array,
                                              ctypes.c_double, _indices, _array, _array, _bytes])
_box_hits = _bind("hbeam_segment_box_hits", [ctypes.c_size_t, _array, _array, _indices, _array, _bytes])


def _edge_rows(edges, scales):
    return np.ascontiguousarray([
        [*edge["N"], *edge["tangent"], *edge["a"], edge["c"], edge.get("foot_rate", 0.), edge["length"],
         edge.get("length_rate", 0.), *edge["axial"], scale]
        for edge, scale in zip(edges, scales)
    ], dtype=np.float64)


def lateral_costs(A, D, limit, measured, weights, second_half, edges, origin, axis, across, scales, shifts, block_map):
    if _kernel is None:
        return None
    geometry = _edge_rows(edges, scales)
    origin, axis, across, shifts = (np.ascontiguousarray(v, dtype=np.float64) for v in (origin, axis, across, shifts))
    A, D = (np.ascontiguousarray(v, dtype=np.float64) for v in (A, D))
    returns = np.column_stack((limit, measured, weights, second_half))

    def score(sl):
        result = np.zeros((len(shifts), 2))
        _kernel(len(A[sl]), A[sl], D[sl], returns[sl], origin, axis, across,
                len(edges), geometry, len(shifts), shifts, result)
        return result

    blocks = [slice(start, start + 8192) for start in range(0, len(A), 8192)]
    return np.sum(block_map(score, blocks), axis=0)


def blocked_intervals(start, end, normals, offsets, along, reach):
    if _visibility is None:
        return None
    start, end, normals, offsets, along = (np.ascontiguousarray(v, dtype=np.float64)
                                           for v in (start, end, normals, offsets, along))
    lower, upper = np.empty(len(start)), np.empty(len(start))
    _visibility(len(start), start, end, len(normals), normals, offsets, along, reach, lower, upper)
    return lower, upper


def associate_section(points, edges, origin, axis, axial_margin):
    if _associate is None:
        return None
    points, origin, axis = (np.ascontiguousarray(v, dtype=np.float64) for v in (points, origin, axis))
    owners = np.empty(len(points), dtype=np.int64)
    residuals, distances = np.empty(len(points)), np.empty(len(points))
    interiors = np.empty(len(points), dtype=np.uint8)
    _associate(len(points), points, len(edges), _edge_rows(edges, np.zeros(len(edges))), origin, axis, axial_margin,
               owners, residuals, distances, interiors)
    return owners, residuals, distances, interiors.view(np.bool_)


def segment_box_hits(origins, endpoints, indices, box):
    if _box_hits is None or box is None:
        return None
    origins, endpoints, box = (np.ascontiguousarray(v, dtype=np.float64) for v in (origins, endpoints, box))
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    hits = np.empty(len(indices), dtype=np.uint8)
    _box_hits(len(indices), origins, endpoints, indices, box, hits)
    return hits.view(np.bool_)


if __name__ == "__main__":
    # Prefer the patched estimator module while resolving the rest of scan_l0 from its pinned source.
    import scan_l0

    scan_l0.__path__.insert(0, str(Path(__file__).resolve().parent))
    from scan_l0.kiro_ends import main

    raise SystemExit(main())
