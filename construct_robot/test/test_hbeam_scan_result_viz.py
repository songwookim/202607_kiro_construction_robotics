"""H-beam RViz updates distinguish captured, optical and design-only ends."""

from builtin_interfaces.msg import Time
import pytest
from visualization_msgs.msg import Marker

from construct_robot.nodes.hbeam_scan_result_viz import load_capture, result_markers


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
