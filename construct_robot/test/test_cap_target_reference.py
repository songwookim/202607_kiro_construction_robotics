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


@pytest.mark.parametrize('gap_mm', [5., 6.2])
def test_default_cap_weave_is_centred_on_rotated_opening(tmp_path, gap_mm):
    from construct_robot.application.kiro_estimate import cap_aim_3g
    angle = .3
    R = np.array([[np.cos(angle), -np.sin(angle), 0.],
                  [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
    origin = np.array([.05, -1.7, .8])
    scan = make_scan(tmp_path, R, origin)
    path = scan / 'hongik_estimate/estimate.json'
    est = json.loads(path.read_text())
    est['estimator'] = 'kiro'
    est['groove'].update(root_gap_mm=gap_mm, bevel_deg_from_vertical=30.)
    path.write_text(json.dumps(est))
    opening_m = (gap_mm + 10. * np.tan(np.radians(30.))) * .001
    for end, along in [('start', .003), ('goal', .197)]:
        design = origin + R @ [0., 0., along]
        aim, info = cap_aim_3g(scan, end, design, points=np.empty((0, 3)))
        local = R.T @ (aim - origin)
        assert local[0] == pytest.approx(opening_m - local[0], abs=1e-12)
        np.testing.assert_allclose(local[1:], [.011, along], atol=1e-12)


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


def test_v2_common_offset_rotates_with_specimen_and_applies_once(tmp_path):
    s=make_scan(tmp_path/'base')
    theta=.25
    R=np.array([[np.cos(theta),0,np.sin(theta)],[0,1,0],[-np.sin(theta),0,np.cos(theta)]])
    t=np.array([.1,-1.8,1.])
    moved=make_scan(tmp_path/'moved',R,t)
    ref=reference()
    ref.update(schema='cap_aim_reference_3g_v2', origin_offset_travel_bevel_normal_mm=[8.,5.,-3.])
    path=tmp_path/'ref.yaml';path.write_text(yaml.safe_dump(ref));ref=load_cap_reference(path)
    for end in ('start','goal'):
        base,_=apply_cap_reference(s,end,np.zeros(3),raw_info(),reference())
        p,_=apply_cap_reference(s,end,np.zeros(3),raw_info(),ref)
        q,_=apply_cap_reference(moved,end,np.zeros(3),raw_info(),ref)
        again,_=apply_cap_reference(s,end,p,raw_info(),ref)
        np.testing.assert_allclose(p-base,[.005,-.003,.008],atol=1e-12)
        np.testing.assert_allclose(q,R@p+t,atol=1e-12)
        np.testing.assert_array_equal(again,p)
    ref['schema']='cap_aim_reference_3g_v1';path.write_text(yaml.safe_dump(ref))
    with pytest.raises(ValueError,match='schema v2'):load_cap_reference(path)


def test_v2_common_offset_independent_of_scan_direction(tmp_path):
    base=make_scan(tmp_path/'forward');rev=make_scan(tmp_path/'reverse')
    path=rev/'hongik_estimate/estimate.json';e=json.loads(path.read_text())
    e['u']=[0,0,-1];e['bevel_sign_w']=-1;e['weld_direction']='E->S'
    e['corner2']['S'],e['corner2']['E']=e['corner2']['E'],e['corner2']['S'];path.write_text(json.dumps(e))
    ref=reference();ref.update(schema='cap_aim_reference_3g_v2',origin_offset_travel_bevel_normal_mm=[8.,5.,-3.])
    for end in ('start','goal'):
        a,_=apply_cap_reference(base,end,np.zeros(3),raw_info(),ref)
        b,_=apply_cap_reference(rev,end,np.zeros(3),raw_info(),ref)
        np.testing.assert_allclose(a,b,atol=1e-12)
