from types import SimpleNamespace

import numpy as np
import pytest

from construct_robot.application.plate_reconstruction import reconstruct_plate
from construct_robot.core.scan_reference import SeamFrame


@pytest.mark.parametrize("normal,bevel_sign", [([0., 0., 1.], -1), ([0., 1., 0.], 1)])
def test_specimen_matches_the_touch_frame_and_keeps_occluded_parts_out_of_the_scan_mesh(normal, bevel_sign):
    frame = SeamFrame.from_estimate([1., 0., 0.], normal)
    origin = np.array([.1, .2, .3])
    axes = np.column_stack((frame.u, bevel_sign * frame.w, frame.n))
    design = dict(thickness_mm=10., root_gap_mm=5., bevel_angle_deg=30., root_face_mm=1.,
                  plate_widths_mm=[145., 150.], bevel_side="left", backing=True, backing_thickness_mm=10.)
    lip = .005 + .009 * np.tan(np.deg2rad(30))
    geometry = dict(frame=frame, specimen=design, bevel_sign_w=bevel_sign, root_gap_mm=5., weld_direction="S->E",
                    square_ends=[origin, origin + [.2, 0., 0.]], ends=[origin, origin + [.2, 0., 0.]])
    offsets = {"start": [.003, .005, .012], "goal": [.003, .005, .012]}
    preview = SimpleNamespace(geometry=geometry, offsets=offsets)
    features = {name: {key: origin + np.array([x, y, .010]) @ axes.T for key, x in (("S", 0.), ("E", .2))}
                for name, y in (("square_top", 0.), ("bevel_top", lip))}
    estimate = dict(specimen=design, groove={"opening_landmarks_world_m": features})
    x, y = np.meshgrid(np.arange(.0005, .2, .001), np.arange(-.031, .034, .000125), indexing="ij")
    seam = (y > 0.) & (y < lip)
    z = np.where(seam, .005 - .003 * x / .2, .010)
    supported = ~((x > .070) & (x < .089) & seam)
    points = np.column_stack((x[supported], y[supported], z[supported]))
    fixture = points.copy()
    fixture[:, 2] = -.020
    samples = np.repeat(np.vstack((points, fixture)), 6, axis=0) @ axes.T + origin
    reconstruction = reconstruct_plate(preview, samples, estimate, design, backing_width_mm=35.)

    assert [body.name for body in reconstruction.solids] == ["square_plate", "bevel_plate", "backing"]
    np.testing.assert_allclose(reconstruction.registration.origin, origin + [.1, 0., 0.] + frame.to_world(offsets["start"]))
    assert reconstruction.solids[1].faces.shape == (16, 3)  # bevel with the design's root face
    for body in reconstruction.solids:
        faces = body.vertices[body.faces]
        assert np.einsum("ij,ij->", faces[:, 0], np.cross(faces[:, 1], faces[:, 2])) > 0.  # outward winding
    assert np.ptp(reconstruction.solids[0].vertices[:, 1]) == pytest.approx(.150)
    assert np.ptp(reconstruction.solids[1].vertices[:, 1]) == pytest.approx(.145)
    assert np.ptp(reconstruction.solids[2].vertices[:, 1]) == pytest.approx(.035)
    assert np.ptp(reconstruction.measured_plates.vertices[:, 1]) < .068  # 65 mm field plus one 2.5 mm cell
    groove = reconstruction.measured_groove
    assert len(groove.faces) > 3000
    face_x = groove.vertices[groove.faces, 0]
    assert np.all((face_x.max(axis=1) < -.029) | (face_x.min(axis=1) > -.012))
    assert groove.vertices[:, 2].min() > .0019
    assert groove.vertices[:, 2].max() < .0051
    section, profiles = reconstruction.section(.080)
    within_gap = abs(section[:, 1]) < lip
    assert not np.any(within_gap & (section[:, 2] < .009))
    assert len(profiles) == 3
