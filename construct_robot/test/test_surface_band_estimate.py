import numpy as np
import pytest

from construct_robot.core.surface_band_estimate import estimate_surface_band
from construct_robot.core.groove_estimate import GrooveEstimateError, groove_qc
from test_groove_estimate_model import _scan, SPEC, BEVEL_W


def cloud(turn=0, shift=(0, 0), length=200, shape='bead'):
    P, fi, O, truth, _ = _scan(turn, shift, fill_depth=0, length_mm=length,
                                  centre_x=shift[0] + np.sin(np.radians(turn))*length/2 + 5)
    # Start at corner1 (lat=5), top plane 10 mm above root.
    lat = (P - truth['S']) @ truth['w'] * 1000 + 5
    width = 5 + BEVEL_W
    height = np.maximum(0, 1 - ((lat - width/2)/(width/2))**2) * 1.2
    if shape == 'flat':
        height[:] = 0
    elif shape == 'speckles':
        height[:] = 0
        height[np.random.default_rng(7).random(len(P)) < .03] = 3
    elif shape == 'double':
        height += np.maximum(0, 1 - ((lat - width/2-30)/(width/2))**2) * 1.2
    elif shape == 'one_toe':
        height = np.maximum(0, 1 - ((lat - 2.0) / 2.2)**2) * 0.9
    P = P + height[:, None] * np.array([0, .001, 0])
    return P, fi, O, truth


@pytest.mark.parametrize('turn,shift,length', [(0,(0,0),200), (8,(20,-12),200), (-8,(-20,15),380)])
def test_cap_band_follows_translation_rotation_and_plate_ends(turn, shift, length):
    P, fi, O, truth = cloud(turn, shift, length)
    g = estimate_surface_band(P, fi, O, up=[0,1,0], spec={**SPEC,'weld_length_mm':length},
                             reference={'bevel_world':[1,0,0], 'source':'reference'})
    assert g['allowed_passes'] == [3]
    assert g['surface_band']['coverage'] > .8
    # Raw plate ends use percentile trimming plus 1 mm profile sampling.
    assert abs(g['length_mm']-length) < 2.0
    assert np.degrees(np.arccos(np.clip(g['u'] @ truth['u'], -1, 1))) < .2
    for end in ('S','E'):
        delta = (g[end]-truth[end])*1000
        assert abs(delta @ truth['w']) < .5
        assert abs(delta[1]) < .05
        assert abs(delta @ truth['u']) < 1.1
    qc = groove_qc(g)
    assert all(r['measured'] is None and r['ok'] is None for r in qc if r['name'] != 'weld_length_mm')


@pytest.mark.parametrize('turn,shift,length', [(0, (0, 0), 200), (-8, (-20, 15), 380)])
def test_cap_band_recovers_shallow_shoulders_of_a_nearly_filled_groove(turn, shift, length):
    P, fi, O, truth = cloud(turn, shift, length, shape='flat')
    width = 5 + BEVEL_W
    along = (P - truth['S']) @ truth['u'] * 1000
    lateral = (P - truth['S']) @ truth['w'] * 1000 + 5
    left = np.maximum(0, 1 - ((lateral - 2.05) / 2.4)**2)
    right = np.maximum(0, 1 - ((lateral - (width - 2.05)) / 2.4)**2)
    # The dominant toe changes along the seam. Single-strip detection switches
    # sides while the other shoulder is still visible in the near-flush data.
    blend = np.clip((along / length - .35) / .30, 0, 1)
    height = left * (.65 - .41 * blend) - right * (.24 + .41 * blend)
    height[(abs(lateral + .9) < .16) & (along > 15) & (along < .45 * length)] = 6
    P += height[:, None] * np.array([0., .001, 0.])
    g = estimate_surface_band(P, fi, O, up=[0, 1, 0], spec={**SPEC, 'weld_length_mm': length},
                              reference={'bevel_world': [1, 0, 0]})

    band = g['surface_band']
    assert band['detection'] == 'stacked_profiles'
    assert band['coverage'] > .8 and band['centre_rms_mm'] < .35
    assert band['median_width_mm'] == pytest.approx(width, abs=1.)
    assert g['length_mm'] == pytest.approx(length, abs=2.)
    for end in ('S', 'E'):
        assert abs((g[end] - truth[end]) @ truth['w']) < .0011


def test_cap_band_keeps_a_shallow_trace_seen_in_a_minority_of_nearby_strips():
    P, fi, O, truth = cloud(shape='flat')
    width = 5 + BEVEL_W
    along = (P - truth['S']) @ truth['u'] * 1000
    lateral = (P - truth['S']) @ truth['w'] * 1000 + 5
    visible = np.floor((along + 2.5) / 5).astype(int) % 5 < 2
    height = .32 * visible * np.maximum(0., 1 - ((lateral - width / 2) / (width / 2))**2)
    P += height[:, None] * np.array([0., .001, 0.])

    g = estimate_surface_band(P, fi, O, up=[0, 1, 0], reference={'bevel_world': [1, 0, 0]})

    band = g['surface_band']
    assert band['detection'] == 'repeated_profiles'
    assert band['coverage'] > .75 and band['centre_rms_mm'] < .1
    for end in ('S', 'E'):
        assert abs((g[end] - truth[end]) @ truth['w']) < .0005


@pytest.mark.parametrize('shape', ['flat', 'speckles', 'double', 'one_toe'])
def test_no_unique_continuous_band_refuses(shape):
    P, fi, O, _ = cloud(shape=shape)
    with pytest.raises(GrooveEstimateError, match='continuous unique band'):
        estimate_surface_band(P, fi, O, up=[0,1,0], reference={'bevel_world':[1,0,0]})


def test_scan_stopping_on_plate_refuses():
    P, fi, O, _ = cloud()
    mask = (fi >= 40) & (fi <= 220)
    with pytest.raises(GrooveEstimateError, match='scan starts on the plate'):
        estimate_surface_band(P[mask], fi[mask]-40, O[40:221], up=[0,1,0], reference={'bevel_world':[1,0,0]})


def test_reverse_scan_keeps_bevel_side_in_world():
    P, fi, O, truth = cloud()
    g = estimate_surface_band(P, len(O)-1-fi, O[::-1], up=[0,1,0],
                             reference={'bevel_world':[1,0,0]})
    assert g['bevel_side'] == 'left'
    np.testing.assert_allclose(g['bevel_world'], truth['w'], atol=.002)
    np.testing.assert_allclose(g['S'], truth['E'], atol=.0011)
    np.testing.assert_allclose(g['E'], truth['S'], atol=.0011)
