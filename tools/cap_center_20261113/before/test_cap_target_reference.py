"""Taught cap rule follows a new specimen and does not reuse old defect insets."""
import json
import numpy as np
import pytest
import yaml
from construct_robot.application.scan_four_pass import load_cap_reference, apply_cap_reference


def make_scan(path, R=None, t=None, length=.2, depth=10.):
    R=np.eye(3) if R is None else R
    t=np.zeros(3) if t is None else t
    est={'u':(R@[0,0,1]).tolist(),'n_plate':(R@[0,1,0]).tolist(),'bevel_sign_w':1,
         'weld_direction':'S->E','groove':{'root_gap_mm':5.,'depth_mm':depth},
         'corner2':{'S':t.tolist(),'E':(t+R@[0,0,length]).tolist()}}
    (path/'hongik_estimate').mkdir(parents=True)
    (path/'hongik_estimate/estimate.json').write_text(json.dumps(est))
    return path


def reference():
    return {'schema':'cap_aim_reference_3g_v1','enabled':True,'id':'P3-IJ','file':'ref.yaml','reference_scan':'old',
            'ends':{'start':{'inset_mm':-.2,'opening_fraction':.5,'above_top_mm':-2.},
                    'goal':{'inset_mm':1.6,'opening_fraction':.7,'above_top_mm':-3.}}}


def raw_info(inset=8.,opening=10.):
    return {'method':'cap_rule','end_inset_mm':inset,'opening_mm':opening,'reason':'defect heuristic'}


def test_caps_follow_translation_rotation_and_new_length(tmp_path):
    base=make_scan(tmp_path/'base')
    angle=.21
    R=np.array([[1.,0,0],[0,np.cos(angle),-np.sin(angle)],[0,np.sin(angle),np.cos(angle)]])
    t=np.array([.05,-1.7,.8])
    moved=make_scan(tmp_path/'moved',R,t)
    longer=make_scan(tmp_path/'longer',length=.38)
    for end in ('start','goal'):
        p,info=apply_cap_reference(base,end,np.zeros(3),raw_info(),reference())
        q,_=apply_cap_reference(moved,end,t,raw_info(),reference())
        np.testing.assert_allclose(q,R@p+t,atol=1e-12)
        q,_=apply_cap_reference(longer,end,np.zeros(3),raw_info(),reference())
        np.testing.assert_allclose(q-p,[0,0,0 if end=='start' else .18],atol=1e-12)
        assert info['taught_reference']['applied']
        assert info['end_inset_mm']==reference()['ends'][end]['inset_mm']


def test_new_opening_and_top_height_are_used_not_saved_absolute_point(tmp_path):
    a=make_scan(tmp_path/'a')
    b=make_scan(tmp_path/'b',depth=11.)
    for end,fraction in [('start',.5),('goal',.7)]:
        p,_=apply_cap_reference(a,end,np.zeros(3),raw_info(opening=10),reference())
        q,_=apply_cap_reference(b,end,np.zeros(3),raw_info(opening=12),reference())
        np.testing.assert_allclose(q-p,[.002*fraction,.001,0],atol=1e-12)


def test_reference_inset_replaces_defect_skip_without_compounding(tmp_path):
    s=make_scan(tmp_path)
    p,info=apply_cap_reference(s,'start',np.zeros(3),raw_info(8.),reference())
    q,_=apply_cap_reference(s,'start',np.ones(3),raw_info(1.5),reference())
    again,_=apply_cap_reference(s,'start',p,raw_info(8.),reference())
    np.testing.assert_array_equal(p,q)
    np.testing.assert_array_equal(p,again)
    assert p[2]==pytest.approx(-.0002)  # explicit taught boundary uncertainty, not -6.5 mm residual
    assert info['taught_reference']['raw_rule']['end_inset_mm']==8.


def test_missing_geometry_only_marks_cap_for_review(tmp_path):
    p=np.array([1.,2.,3.])
    q,info=apply_cap_reference(tmp_path,'start',p,{'method':'design_layout'},reference())
    np.testing.assert_array_equal(q,p)
    assert info['target_review_required']
    q,info=apply_cap_reference(tmp_path,'start',p,{'method':'design_layout'},None)
    assert 'target_review_required' not in info


def test_config_validation_and_incompatible_geometry(tmp_path):
    p=tmp_path/'ref.yaml'
    assert load_cap_reference(p) is None
    r=reference();p.write_text(yaml.safe_dump(r))
    assert load_cap_reference(p)['id']=='P3-IJ'
    for value in [float('nan'),1.1,-.1]:
        r['ends']['start']['opening_fraction']=value;p.write_text(yaml.safe_dump(r))
        with pytest.raises(ValueError):load_cap_reference(p)
    s=make_scan(tmp_path/'scan')
    r=reference();r['ends']['start']['inset_mm']=150
    with pytest.raises(ValueError,match='incompatible'):apply_cap_reference(s,'start',np.zeros(3),raw_info(),r)
    r=reference();r['ends']['goal']['above_top_mm']=-20
    with pytest.raises(ValueError,match='incompatible'):apply_cap_reference(s,'goal',np.zeros(3),raw_info(),r)
