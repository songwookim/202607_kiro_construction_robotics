"""H-beam RViz updates distinguish captured, optical and design-only ends."""

from types import SimpleNamespace

from builtin_interfaces.msg import Time
import numpy as np
import pytest
from visualization_msgs.msg import Marker

from construct_robot.application.hbeam_scan_weld import P2_FROM_P1_SCHEMA
from construct_robot.nodes.hbeam_scan_result_viz import groove_overlay, load_capture, result_markers, weld_contact_markers


REQUEST = {"base_frame": "robot_base_link", "S0_m": [0., 0., 1.],
           "E0_m": [0., .2, 1.], "plate_normal": [0., 0., 1.]}


def test_capture_without_estimate_replaces_old_markers():
    result, count = result_markers(REQUEST, {}, Time())
    assert count == 0
    assert [marker.action for marker in result.markers] == [Marker.DELETEALL, Marker.ADD]
    assert [p.y for p in result.markers[1].points] == [0., .2]


def test_partial_estimate_marks_only_the_design_endpoint():
    estimate = {"touch_ready": True,
                "task_ends": {"S": {"point_base_mm": [10., 0., 1000.]},
                              "E": {"point_base_mm": [10., 200., 1000.]}},
                "touch_candidate": {"inferred_end": "E"}}
    result, count = result_markers(REQUEST, estimate, Time())
    assert count == 2
    assert {m.header.frame_id for m in result.markers} == {"robot_base_link"}
    assert [m.text for m in result.markers if m.type == Marker.TEXT_VIEW_FACING] == ["S", "E (design)"]
    fitted = next(m for m in result.markers if m.ns == "hbeam_fit" and m.type == Marker.LINE_STRIP)
    assert [p.x for p in fitted.points] == pytest.approx([.01, .01])


def test_plan_only_cannot_replace_a_captured_point_cloud(tmp_path):
    result = tmp_path / "LAB_HBEAM_RESULT.json"
    result.write_text('{"dry_run": true, "capture": {"status": "DRY_RUN"}}')
    with pytest.raises(ValueError, match="completed H-beam capture"):
        load_capture(result)


def test_weld_preview_uses_recorded_wire_centres_and_does_not_clear_scan_markers():
    pose = dict(group="right_manipulator", position_m=[.02, .01, .96], orientation_xyzw=[0., 0., 0., 1.])
    target = dict(wire_tcp_m=[0., 0., .02], states={
        "weld_start": pose, "weld_end": dict(pose, position_m=[.02, .21, .96])})
    touches = {"end_a": [.01, .01, 1.], "end_b": [.01, .21, 1.]}
    array = weld_contact_markers(Time(), "1G", 1, touches, target, same_capture=True)

    assert {m.header.frame_id for m in array.markers} == {"World"}
    assert all(m.action != Marker.DELETEALL for m in array.markers)
    dots = {(m.ns, m.id): m.pose.position for m in array.markers if m.type == Marker.SPHERE}
    assert dots["hbeam_weld_touches", 0].x == pytest.approx(.01)
    assert dots["hbeam_weld_targets", 0].z == pytest.approx(.98)
    assert any(m.text == "1G P1 GOAL ROOT TARGET" for m in array.markers)
    guide = next(m for m in array.markers if m.type == Marker.LINE_LIST)
    assert len(guide.points) == 4
    assert guide.points[0] == dots["hbeam_weld_touches", 0]
    assert guide.points[1] == dots["hbeam_weld_targets", 0]

    another_scan = weld_contact_markers(Time(), "1G", 1, touches, target)
    assert next(m for m in another_scan.markers if m.type == Marker.LINE_LIST).action == Marker.DELETE
    cleared = weld_contact_markers(Time(), "3G", 2, {})
    assert all(m.action == Marker.DELETE for m in cleared.markers)

    derived = weld_contact_markers(Time(), "3G", 2, {}, dict(target, schema=P2_FROM_P1_SCHEMA))
    assert any(m.text == "3G P2 START FROM P1" for m in derived.markers)


def test_p1_preview_shows_the_corrected_sections_and_actual_wire_entry_path():
    pose = dict(group="right_manipulator", orientation_xyzw=[1., 0., 0., 0.])
    sections = [[[.02, y, .99], [.026, y, .98], [.03, y, .98], [.03, y, .99]] for y in (.01, .21)]
    target = dict(wire_tcp_m=[0., 0., .020], root_approach=dict(sections_world_m=sections, speed_m_s=.002), states={
        "weld_start": dict(pose, position_m=[.026, .01, 1.]),
        "weld_end": dict(pose, position_m=[.026, .21, 1.]),
        "weld_start_wait": dict(pose, position_m=[.025, .01, 1.015]),
        "weld_goal_wait": dict(pose, position_m=[.025, .21, 1.015])})
    markers = weld_contact_markers(Time(), "1G", 1, {}, target).markers
    section = next(m for m in markers if m.ns == "hbeam_touch_aligned_section")
    route = next(m for m in markers if m.ns == "hbeam_opening_approach")

    assert (section.header.frame_id, route.header.frame_id) == ("World", "World")
    assert len(section.points) == 20
    expected = tuple(point for y, last_z in ((.01, .9805), (.21, .980)) for point in (
        (.025, y, .995), (.026, y, .995), (.026, y, .995), (.026, y, last_z)))
    for point, xyz in zip(route.points, expected, strict=True):
        assert (point.x, point.y, point.z) == pytest.approx(xyz)


@pytest.mark.parametrize("landmark", ("groove_top_m", "bevel_root_m"))
def test_bevel_touches_align_cloud_and_groove_with_the_same_world_transform(landmark):
    pytest.importorskip("hongik_scan_ros.lab_hbeam_touch")
    stations = np.array([-.2, 0.])
    bevel = np.array([[0., y, 0.] for y in stations])
    square = bevel + [.006, 0., 0.]
    lip = bevel + [-.008, 0., .010]
    sections = [{"bevel_root_m": b, "square_root_m": s, "groove_top_m": l}
                for b, s, l in zip(bevel, square, lip, strict=True)]
    measured = dict(sections=sections, centerline={"u": [0., 1., 0.], "n": [0., 0., 1.]})
    world = np.eye(4)
    world[:3, 3] = [.10, -.40, .30]
    scan = SimpleNamespace(measured=measured, world_from_base=world, estimate={})
    phi = np.deg2rad(3.)
    c, s = np.cos(phi), np.sin(phi)
    rotate = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    shift = [.010, .002, -.004]
    edge = np.array([row[landmark] for row in sections])
    touches = (edge + world[:3, 3]) @ rotate.T + shift
    cloud, overlay, metrics = groove_overlay(scan, edge, Time(), touches[::-1], landmark=landmark)

    assert cloud.header.frame_id == "World"
    np.testing.assert_allclose(np.frombuffer(cloud.data, dtype="<f4").reshape(-1, 3), touches, atol=1e-7)
    assert metrics["landmark"] == landmark
    assert metrics["rotation_deg"] == pytest.approx(3.)
    assert max(metrics["left_at_points_mm"]) < 1e-10
    raw, matched = (next(marker for marker in overlay.markers if marker.ns == ns and marker.type == Marker.LINE_STRIP)
                    for ns in ("H-beam groove before touch", "H-beam groove aligned by touch"))
    center = (bevel + square) / 2 + world[:3, 3]
    for track, expected in ((raw, center), (matched, center @ rotate.T + shift)):
        np.testing.assert_allclose([(p.x, p.y, p.z) for p in track.points], expected, atol=1e-12)
    aligned_edge = next(marker for marker in overlay.markers if marker.ns == "H-beam bevel edge aligned by touch")
    np.testing.assert_allclose([(p.x, p.y, p.z) for p in aligned_edge.points], touches, atol=1e-12)
