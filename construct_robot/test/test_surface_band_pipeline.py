import json
import numpy as np
import pytest
from construct_robot.application import kiro_estimate as ke
from construct_robot.core import surface_band_estimate as sb


def test_fallback_requires_explicit_cap_selection(monkeypatch):
    def failed(*args, **kw):
        raise ke.GrooveEstimateError('unreadable')
    monkeypatch.setattr(ke, 'estimate_groove_model', failed)
    monkeypatch.setattr(ke, 'estimate_groove', failed)
    monkeypatch.setattr(ke, 'outline_reference', lambda _: None)
    monkeypatch.setattr(ke, 'surface_band_reference', lambda _: dict(bevel_world=[1,0,0], specimen=ke.DEFAULT_SPEC))
    calls = []
    def band(*args, **kw):
        calls.append(kw)
        return dict(surface_band={'coverage': .9, 'centre_rms_mm': .2})
    monkeypatch.setattr(sb, 'estimate_surface_band', band)
    args = (np.zeros((1,3)), [0], np.zeros((1,3)), ke.DEFAULT_SPEC, [0,1,0])
    with pytest.raises(ke.GrooveEstimateError, match='outline'):
        ke.estimate_groove_3g(*args, scan_dir='x', log=lambda _: None)
    assert not calls
    g = ke.estimate_groove_3g(*args, scan_dir='x', allow_surface_band=True, log=lambda _: None)
    assert len(calls) == 1 and 'unreadable' in g['fallback_reasons']


def test_reference_uses_measured_handedness_and_matching_calibration_only(tmp_path):
    current = tmp_path/'20261113-201259_scan'
    old = tmp_path/'20261113-200612_scan'
    inferred = tmp_path/'20261113-201000_scan'
    calib = {'xyz':[0,0,0], 'rpy':[0,0,0]}
    for p in (current, old, inferred):
        (p/ke.ESTIMATE_DIR).mkdir(parents=True)
        (p/ke.ESTIMATE_DIR/'calib_used.json').write_text(json.dumps({'used':calib}))
    doc = {'groove':{'method':'specimen model', 'bevel_side_source':'groove wall','bevel_world':[1,0,0]}, 'specimen':ke.DEFAULT_SPEC}
    (old/ke.ESTIMATE_DIR/'estimate.json').write_text(json.dumps(doc))
    doc['groove']['method'] = 'surface band'
    (inferred/ke.ESTIMATE_DIR/'estimate.json').write_text(json.dumps(doc))
    ref = ke.surface_band_reference(current)
    assert ref['source'] == old.name and len(ref['estimate_sha256']) == 64
    assert 'S' not in ref and 'E' not in ref
    (old/ke.ESTIMATE_DIR/'calib_used.json').write_text(json.dumps({'used':{'xyz':[.1,0,0], 'rpy':[0,0,0]}}))
    assert ke.surface_band_reference(current) is None
