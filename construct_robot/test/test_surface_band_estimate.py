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


@pytest.mark.parametrize('shape', ['flat', 'speckles', 'double'])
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
