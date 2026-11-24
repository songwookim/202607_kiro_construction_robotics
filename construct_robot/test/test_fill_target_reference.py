"""P2 empirical target calibration: end mapping, frame covariance, no cumulative update."""
import json
import numpy as np
import pytest
import yaml
from construct_robot.application.scan_four_pass import apply_fill_reference, load_fill_reference


def make_scan(tmp_path, rotation=None, translation=None, direction='S->E'):
    R = np.eye(3) if rotation is None else rotation
    t = np.zeros(3) if translation is None else translation
    est = {'u': (R @ [0,0,1]).tolist(), 'n_plate': (R @ [0,1,0]).tolist(),
           'bevel_sign_w':1,'weld_direction':direction,'groove':{'root_gap_mm':5},
           'corner2':{'S':t.tolist(),'E':(R @ [0,0,.2]+t).tolist()}}
    p=tmp_path/'hongik_estimate'
    p.mkdir(parents=True)
    (p/'estimate.json').write_text(json.dumps(est))
    return tmp_path


def reference():
    return {'schema':'fill_aim_reference_3g_v1','enabled':True,'file':'test.yaml','id':'IJ',
            'reference_scan':'reference','baseline_method':'bevel_bead_toe',
            'residual_inward_bevel_normal_mm':{'start':[1,-2,-3],'goal':[.5,-1,-4]}}


def test_two_end_residuals_follow_rotated_translated_specimen(tmp_path):
    scan=make_scan(tmp_path/'base')
    R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    t=np.array([.2,-1.5,.4])
    moved=make_scan(tmp_path/'moved',R,t)
    raw=np.array([.006,.005,.003])
    for end in ('start','goal'):
        a,info=apply_fill_reference(scan,end,raw,{'method':'bevel_bead_toe'},reference())
        b,_=apply_fill_reference(moved,end,R@raw+t,{'method':'bevel_bead_toe'},reference())
        np.testing.assert_allclose(b,R@a+t,atol=1e-14)
        expected_z=.001 if end=='start' else -.0005
        assert a[2]-raw[2]==pytest.approx(expected_z)
        # Raw input/diagnostics remain independent, re-generation does not add twice.
        again,_=apply_fill_reference(scan,end,raw,{'method':'bevel_bead_toe'},reference())
        np.testing.assert_array_equal(a,again)
        np.testing.assert_array_equal(raw,[.006,.005,.003])
        assert info['taught_reference']['raw_aim_world_m']==raw.tolist()


def test_reversed_start_mapping_uses_inward_sign(tmp_path):
    scan=make_scan(tmp_path,direction='E->S')
    raw=np.array([.006,.005,.2])
    a,_=apply_fill_reference(scan,'start',raw,{'method':'bevel_bead_toe'},reference())
    assert a[2]==pytest.approx(.199)


def test_fallback_never_receives_bead_residual(tmp_path):
    scan=make_scan(tmp_path)
    a,info=apply_fill_reference(scan,'start',np.zeros(3),{'method':'groove_fallback'},reference())
    np.testing.assert_array_equal(a,np.zeros(3))
    assert info['target_review_required']
    assert info['taught_reference']['applied'] is False
    a,info=apply_fill_reference(scan,'start',np.zeros(3),{'method':'groove_fallback'},None)
    np.testing.assert_array_equal(a,np.zeros(3))


def test_configuration_requires_finite_bounded_values(tmp_path):
    p=tmp_path/'ref.yaml'
    assert load_fill_reference(p) is None
    r=reference();p.write_text(yaml.safe_dump(r))
    assert load_fill_reference(p)['id']=='IJ'
    for v in ([1,2], [float('nan'),0,0], [0,0,7]):
        r['residual_inward_bevel_normal_mm']['start']=v
        p.write_text(yaml.safe_dump(r))
        with pytest.raises(ValueError):
            load_fill_reference(p)
    p.write_text('enabled: false\n')
    assert load_fill_reference(p) is None
