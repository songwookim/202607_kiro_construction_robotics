"""Cap landing uses the filled band's width and ends in the joint's own frame."""

import numpy as np
import pytest

from construct_robot.core.hbeam_cap_surface import CAP_MODE, cap_landing


@pytest.mark.parametrize("web", [False, True])
def test_cap_detects_supported_band_and_retains_the_taught_side_offset(web):
    surface = pytest.importorskip("scan_l0.joint_rescan")
    rotation = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]) if web else np.eye(3)
    thickness, opening = (.008, .005) if web else (.010, .011)
    measured = {"ends": {"S": {"point_m": [0., 0., 0.]}, "E": {"point_m": (rotation @ [.2, 0., 0.]).tolist()}},
                "centerline": {"n": rotation[:, 2]},
                "section_planes": {"top": {"N": rotation[:, 2], "c": thickness},
                                   "square": {"N": rotation[:, 1], "c": 0.},
                                   "bevel": {"N": -rotation[:, 1], "c": -opening}}}
    # The band starts one bin in, while the deepest return and a bright spike are unrelated.
    across = np.arange(.00075, opening, .0005)
    points = np.array([[along, x, thickness + .0006] for along in (.001, .002, .003) for x in across])
    rows = np.repeat([0, 1, 2], len(across))
    points = np.vstack((points, [0.002, opening / 2, 0.], [.002, opening / 2, thickness + .012]))
    rows = np.r_[rows, 2, 2]
    tip = rotation @ [.0015, opening / 2 + .0002, thickness]
    support = cap_landing(points @ rotation.T, rows, measured, tip, surface.SurfaceOptions())
    assert support["method"] == CAP_MODE
    assert support["lateral_shift_m"] == 0.
    assert support["lateral_used_m"] == pytest.approx(opening / 2 + .0002)
    assert support["height_change_m"] == pytest.approx(.0006)
    assert support["station_m"] == pytest.approx(.0015)
    with pytest.raises(ValueError, match="taught lateral position"):
        outside = rotation @ [.0015, .00025, thickness]
        cap_landing(points @ rotation.T, rows, measured, outside, surface.SurfaceOptions())
    with pytest.raises(ValueError, match="profile-supported band"):
        on_wall_only = (points[:, 1] < .0015)
        cap_landing(points[on_wall_only] @ rotation.T, rows[on_wall_only], measured, tip, surface.SurfaceOptions())
    with pytest.raises(ValueError, match="not observed"):
        bare_backing = points[:, 2] < .001
        cap_landing(points[bare_backing] @ rotation.T, rows[bare_backing], measured, tip, surface.SurfaceOptions())
