import importlib.util
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope="module")
def native_estimator(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("optional C++ compiler unavailable")
    tmp_path = tmp_path_factory.mktemp("hbeam_endpoint_kernels")
    tools = Path(__file__).resolve().parents[2] / "tools"
    module = tmp_path / "hbeam_lateral_native.py"
    shutil.copyfile(tools / module.name, module)
    subprocess.run([compiler, "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    str(tools / "hbeam_lateral_costs.cpp"), "-o", str(tmp_path / "hbeam_lateral_costs.so")], check=True)
    spec = importlib.util.spec_from_file_location("hbeam_lateral_native", module)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native


def test_native_lateral_search_matches_all_python_shift_scores(native_estimator):
    section = pytest.importorskip("scan_l0.joint_section")

    rng = np.random.default_rng(789)
    A = rng.uniform([-.09, -.12, .12], [.09, .12, .20], size=(192, 3))
    D = rng.uniform([-.3, -.1, -1.], [.3, .1, -.9], size=(len(A), 3))
    D /= np.linalg.norm(D, axis=1)[:, None]
    origin, axis, across = np.zeros(3), np.array([0., 1., 0.]), np.array([1., 0., 0.])
    edges = [
        dict(N=np.array([0., 0., 1.]), tangent=across, c=.013, a=np.array([-.075, 0., .013]),
             axial=[-.10, .12], length=.065, foot_rate=.015, length_rate=-.022),
        dict(N=np.array([0., 0., 1.]), tangent=across, c=0., a=np.array([-.025, 0., 0.]),
             axial=[-.12, .09], length=.099),
    ]
    scales = np.array([.0018, .0029])
    shifts = np.linspace(-.022, .019, 37)
    limit = np.linspace(.19, .27, len(A))
    measured = rng.uniform(.12, .24, len(A))
    weights = rng.uniform(.001, .08, len(A))
    second_half = A[:, 1] >= 0.
    normals = np.array([edge["N"] for edge in edges])
    expected_scores = []
    for shift in shifts:
        t, owner = section.first_hit(A - shift * across, D, edges, origin, axis)
        hit = owner >= 0
        expected = np.where(hit, t, limit)
        incidence = np.clip(np.abs(np.einsum("ij,ij->i", D, normals[owner])), 1e-9, 1.)
        sigma = scales[owner] / incidence
        residual = measured - expected
        face = np.where(hit, np.exp(-.5 * (residual / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi)), 0.)
        available = np.where(hit & (residual < 0.), expected, limit - np.where(hit, expected, 0.))
        cost = -weights * np.log(face + 1. / np.maximum(available, sigma))
        expected_scores.append([cost[~second_half].sum(), cost[second_half].sum()])

    result = native_estimator.lateral_costs(A, D, limit, measured, weights, second_half, edges, origin, axis, across,
                                            scales, shifts, lambda function, blocks: list(map(function, blocks)))
    np.testing.assert_allclose(result, expected_scores, atol=1e-12, rtol=1e-12)


def test_native_visibility_matches_shifted_nonaligned_convex_solid(native_estimator):
    visibility = pytest.importorskip("scan_l0.reference_visibility")
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(51)
    starts = rng.uniform(-.20, .20, size=(1024, 3))
    ends = rng.uniform(-.20, .20, size=(1024, 3))
    starts[0] = ends[0] = 0.
    normals = np.vstack((np.eye(3), -np.eye(3))) @ Rotation.from_rotvec([.2, .11, .3]).as_matrix()
    offsets = np.tile([.02, .03, .04], 2)
    axis, reach = np.array([0., 1., 0.]), .036
    lo, hi = visibility.blocked_interval({"N": normals, "c": offsets}, starts, ends, axis, reach)
    actual_lo, actual_hi = native_estimator.blocked_intervals(starts, ends, normals, offsets, normals @ axis, reach)

    feasible = hi >= lo
    assert 0 < feasible.sum() < len(starts)
    np.testing.assert_array_equal(actual_hi >= actual_lo, feasible)
    np.testing.assert_allclose(actual_lo[feasible], lo[feasible], atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual_hi[feasible], hi[feasible], atol=1e-12, rtol=0)


def test_native_section_and_box_checks_match_numpy(native_estimator):
    section = pytest.importorskip("scan_l0.joint_section")
    from scan_l0.measured_joint import _box_mask

    rng = np.random.default_rng(45)
    points = rng.uniform(-.10, .10, (512, 3))
    axis, origin, tangent = np.array([0., 1., 0.]), np.zeros(3), np.array([1., 0., 0.])
    edges = [dict(N=np.array([0., 0., 1.]), tangent=tangent, a=np.array([-.025, 0., h]), c=h,
                  axial=[-.07, .06], length=.055, foot_rate=.02, length_rate=-.035) for h in (0., .02, .04)]
    expected = section._associate(points, edges, origin, axis, .001)
    actual = native_estimator.associate_section(points, edges, origin, axis, .001)
    for result, baseline in zip(actual, expected):
        np.testing.assert_allclose(result, baseline, rtol=0, atol=1e-12)

    origins = rng.uniform(-.08, .08, points.shape)
    origins[3:8, 2] = points[3:8, 2]
    indices = np.arange(0, len(points), 3)
    box = np.array([[-.02, -.03, -.01], [.02, .01, .015]])
    expected = _box_mask(origins[indices], points[indices] - origins[indices], box, 1.)
    np.testing.assert_array_equal(native_estimator.segment_box_hits(origins, points, indices, box), expected)
