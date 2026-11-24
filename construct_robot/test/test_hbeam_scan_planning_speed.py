from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_scan_prefilters_ineligible_arm_branch_before_following(monkeypatch):
    adapter = pytest.importorskip("hongik_scan_ros.moveit_adapter")
    from scan_l0 import arm_configuration

    chain = SimpleNamespace(joint_names=["joint"], movable_joints=[SimpleNamespace(lower=-6., upper=6.)])
    platform = SimpleNamespace(chain=lambda: chain, mj=SimpleNamespace(cartesian_step_m=.005))
    platform._chain_q = lambda q: np.asarray(q, dtype=float)
    platform.ik_seeds = lambda q: [q]
    platform.ik_solution_stream = lambda *args, **kwargs: (np.array([value]) for value in (1., -1.))
    platform._winding_reference = lambda: np.array([0.])
    platform._follow = Mock(side_effect=lambda qs, *args: [dict(q=q, ok=True) for q in qs])
    monkeypatch.setattr(arm_configuration, "reference_branch", lambda _: {"key": "saved"})
    monkeypatch.setattr(arm_configuration, "branch_problem",
                        lambda chain, names, q, ref, what: None if q[0] > 0. else "wrong branch")

    candidates = adapter.MoveItPlatform.reach_candidates(platform, np.eye(4), [np.eye(4)], q_now=[0.],
                                                          require_reference_branch=True)

    assert [(c["q"][0], c["ok"]) for c in candidates] == [(1., True), (-1., False)]
    assert candidates[1]["reason"] == "wrong branch" and candidates[1]["n_track"] == 0


def test_screen_skips_end_geometry_for_empty_sensor_interval(monkeypatch):
    bf = pytest.importorskip("scan_l0.scan_back_forth")
    from scan_l0 import capture_standoff

    scan = SimpleNamespace(job=SimpleNamespace(pitch_deg=-5., start=[0., 0., 0.], end=[0., 0., 1.], safe_clearance_m=.05),
                           policy=SimpleNamespace(pose_tol_m=.001), rough_hit={"plate_top_above_rough_m": .01}, spec=None)
    for name, value in {"_line": {}, "_optical_solids": [], "_sensor_window": (.24, .54), "_has_assembly": False,
                        "_rough_normal_m": .003, "_near_placement": None}.items():
        setattr(scan, name, Mock(return_value=value))
    scan._end_spans = Mock(side_effect=AssertionError("end geometry ran for an impossible view"))
    monkeypatch.setattr("scan_l0.cell_world.hit_face_m", lambda _: .01)
    monkeypatch.setattr(capture_standoff, "view_geometry", lambda *args, **kwargs: None)
    monkeypatch.setattr(capture_standoff, "sensor_interval",
                        lambda *args, **kwargs: {"admissible": [], "forbidden": [], "why": "blocked"})

    result = bf.ScanBackForth._capture_view(scan, ("mount", None, None, None), "S->E", 1, 0., 1., screen=True)

    assert result["chosen_m"] is None and "blocked" in result["why"]
    scan._end_spans.assert_not_called()


def test_taught_3g_plans_the_taught_first_leg_and_refuses_a_different_winding(monkeypatch):
    bf = pytest.importorskip("scan_l0.scan_back_forth")
    scan = bf.ScanBackForth.__new__(bf.ScanBackForth)
    teaching = {"joint_names": ["joint"], "first_direction": "E->S", "tool_yaw_along_SE": -1, "wrist_family": "w2neg",
                "poses": {role: {"joints_rad": [-1.9]} for role in ("reference", "start", "end")}}
    scan.doc = {"meta": {"hbeam_scan_teaching": teaching}}
    scan.requested_acquisition = None
    scan.arm_configuration = "w2neg"
    scan.job = SimpleNamespace(lead_in_m=.02, lead_out_m=.02, safe_clearance_m=.05,
                               incidence_across_deg=0., tool_yaw_along_SE=-1, view_toward=None)
    scan.v_scan, scan.accel = .02, .1
    scan.calib = None
    scan.res = SimpleNamespace(plan={})
    scan.rs = SimpleNamespace(reach_candidates=lambda *, seed_hints, keep_reference_winding: None)
    reference = {"q_ref": np.array([-1.9]), "names": ["joint"]}
    monkeypatch.setattr("scan_l0.arm_configuration.reference_branch", lambda _: reference)
    monkeypatch.setattr(bf, "mountings", lambda _: [("mount", ["configuration"])])
    monkeypatch.setattr(bf, "mounting", lambda *args: (None, {}))
    scan._set_phase, scan._decide = Mock(), Mock()
    scan._q_now, scan._T_now, scan._view_angles = Mock(return_value=[-1.9]), Mock(return_value=np.eye(4)), Mock()
    scan._pitch_choice = Mock(return_value={"chosen_deg": 0., "per_end": None, "n_evaluations": 0, "compute_s": 0.})

    class DirectionsChecked(Exception):
        pass

    scan._options = Mock(side_effect=DirectionsChecked)
    with pytest.raises(DirectionsChecked):
        scan._plan_view()
    assert [(direction, sign) for _, direction, sign, _ in scan._options.call_args.args[0]] == [("E->S", 1)]
    assert scan.res.plan["scan_teaching"]["wrist_family"] == "w2neg"

    reference["q_ref"] = np.array([-1.9 + 2.0 * np.pi])
    scan._options.reset_mock()
    with pytest.raises(bf._Stop, match="active cell reference differs"):
        scan._plan_view()
    scan._options.assert_not_called()


def test_scan_does_not_try_a_whole_turn_away_from_saved_teaching():
    adapter = pytest.importorskip("hongik_scan_ros.moveit_adapter")
    chain = SimpleNamespace(joint_names=["joint"], movable_joints=[SimpleNamespace(lower=-6.3, upper=6.3)])
    platform = SimpleNamespace(chain=lambda: chain, mj=SimpleNamespace(cartesian_step_m=.005))
    platform._chain_q = lambda q: np.asarray(q, dtype=float)
    platform.ik_seeds = lambda q: [q]
    platform.ik_solution_stream = Mock(side_effect=lambda *args, **kwargs: (np.array([4.5]) for _ in range(1)))
    platform._winding_reference = lambda: np.array([-2.])
    platform._follow = Mock(side_effect=lambda qs, *args: [dict(q=q, ok=False, limit_hit=(0, -1)) for q in qs])

    candidates = adapter.MoveItPlatform.reach_candidates(platform, np.eye(4), [np.eye(4)], q_now=[-2.],
                                                          seed_hints=[[-1.8], [-1.6]], keep_reference_winding=True)

    assert platform.ik_solution_stream.call_args.args[1] == [[-1.8], [-1.6], [-2.]]
    assert len(candidates) == 1 and candidates[0]["q"][0] == pytest.approx(4.5 - 2. * np.pi)
    assert not candidates[0]["ok"]
    platform._follow.assert_called_once()
