"""H-beam 1G weave plane from the four taught points I / J / O / K (operator 2026-11-23)."""

import numpy as np
import pytest
import yaml

from construct_robot.application import hbeam_weave_plane as wp

# the 2026-11-23 20:07 teaching (TCP, m): taught going round I -> J -> O -> K
TAUGHT = {"I": (0.1103, -1.9783, 1.1947), "J": (0.1014, -1.9783, 1.1860),
          "O": (0.1038, -1.9382, 1.1835), "K": (0.1115, -1.9382, 1.1929)}


def test_the_taught_points_give_a_tilted_plane_with_the_seam_along_y():
    fit = wp.fit_plane(TAUGHT)
    assert fit["out_of_plane_mm"] < 1.0
    assert abs(fit["along"][1]) > 0.99                         # the seam runs along World Y
    assert abs(float(fit["across"] @ fit["normal"])) < 0.01 and fit["normal"][2] > 0
    pairwise = dict(TAUGHT, O=TAUGHT["K"], K=TAUGHT["O"])      # taught I J then O K pairwise: the same plane
    np.testing.assert_allclose(wp.fit_plane(pairwise)["normal"], fit["normal"], atol=1e-9)


def test_points_off_a_plane_or_too_close_are_refused():
    with pytest.raises(ValueError, match="one plane"):
        wp.fit_plane(dict(TAUGHT, K=(0.1115, -1.9382, 1.2129)))   # K 20 mm off
    with pytest.raises(ValueError, match="span"):
        wp.fit_plane({k: (0.1, -1.97 + 0.001 * i, 1.19) for i, k in enumerate(TAUGHT)})


def test_save_from_the_task_states_and_load_the_normal(tmp_path):
    for key, state in wp.KEYS.items():
        (tmp_path / f"right_manipulator_{state}_state.yaml").write_text(yaml.safe_dump({
            "tcp_pose_world": {"position_m": dict(zip("xyz", TAUGHT[key]))},
            "capture_provenance": {"capture_source": "measured_joint_fk", "joint_state_timestamp": 1.0}}))
    path, fit = wp.save_from_states(tmp_path, "1G", path=tmp_path / "plane.yaml")
    np.testing.assert_allclose(wp.load_normal("1G", path), fit["normal"])
    assert wp.load_normal("1G", tmp_path / "missing.yaml") is None


def test_the_fillet_weave_reaches_10_mm_on_the_floor_and_10_mm_up_the_wall():
    """2026-11-23: I / J are the corner line; the cap weaves between the floor and the vertical face, 10 mm each."""
    fit = wp.fit_plane(TAUGHT)
    start, goal = np.array([0.1069, -1.9799, 1.1855]), np.array([0.1076, -1.9418, 1.1835])
    direction, offset, amplitude = wp.fillet_weave(start, goal, fit["normal"], (10.0, 10.0))
    floor_toe, wall_toe = (offset + direction * amplitude * 1e-3) * 1e3, (offset - direction * amplitude * 1e-3) * 1e3
    seam = (goal - start) / np.linalg.norm(goal - start)
    assert amplitude == pytest.approx(10 * 2 ** 0.5 / 2)
    assert floor_toe[2] - (floor_toe @ seam) * seam[2] == pytest.approx(0.0, abs=1e-6)     # on the floor level
    assert np.linalg.norm(floor_toe - (floor_toe @ seam) * seam) == pytest.approx(10.0)
    assert np.linalg.norm(wall_toe - (wall_toe @ seam) * seam) == pytest.approx(10.0) and wall_toe[2] > 9.9
    assert floor_toe[0] < 0                                       # the floor side of the taught plane (J / O side)


def test_the_builder_shifts_the_weave_but_keeps_the_touched_start():
    import copy
    from geometry_msgs.msg import Pose
    from construct_robot.application import weld_sequence_builder as b
    start, goal = Pose(), Pose()
    start.orientation.w = goal.orientation.w = 1.0
    goal.position.y = 0.04
    from types import SimpleNamespace
    fields = dict(endpoints=SimpleNamespace(start=start, goal=goal), weave_enabled=True, weave_pattern="sine",
                  weave_amplitude_mm=7.1, weave_pitch_mm=3.0, weave_axis="world_x", weave_left_dwell_s=0.0,
                  weave_right_dwell_s=0.0, weave_transverse_vector=(1.0, 0.0, 0.0), weave_circle_plane="cross_section",
                  weave_start_side="left", corner_touch_count=2)
    approach = SimpleNamespace(has_lead_in=False, has_lead_out=False)
    plain = b.plan_weld_path(SimpleNamespace(**fields, weave_center_offset=None), approach)
    shifted = b.plan_weld_path(SimpleNamespace(**fields, weave_center_offset=(-0.005, 0.0, 0.005)), approach)
    p0, s0 = plain.usable_weld_points, shifted.usable_weld_points
    assert s0[0].position == p0[0].position                        # the touched START
    for a, c in zip(p0[1:], s0[1:]):
        assert (c.position.x - a.position.x, c.position.z - a.position.z) == pytest.approx((-0.005, 0.005))


def test_the_1g_cap_weaves_flat_on_the_floor_across_the_taught_seam():
    """2026-11-23 22:15 ("그냥 바닥 위빙할게"): horizontal, across I -> J, the fillet's floor side as +A."""
    assert wp.WEAVE_MODE["1G"] == "floor"
    fit = wp.fit_plane(TAUGHT)
    start, goal = np.array([0.1159, -1.9287, 1.1777]), np.array([0.1173, -1.8941, 1.1768])
    direction = wp.floor_weave(start, goal, fit["normal"])
    seam = (goal - start) / np.linalg.norm(goal - start)
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    assert direction[2] == pytest.approx(0.0, abs=1e-12) and direction @ seam == pytest.approx(0.0, abs=1e-12)
    side, _offset, _amp = wp.fillet_weave(start, goal, fit["normal"], (10.0, 10.0))
    assert direction @ side > 0
    np.testing.assert_allclose(np.abs(wp.floor_weave(start, goal)), np.abs(direction))
    with pytest.raises(ValueError):
        wp.floor_weave(start, start + np.array([0.0, 0.0, 0.05]))
