"""Fit P3-only empirical I/J rule; validate candidate before --activate.
No ROS, controller, robot motion or welding calls.
"""
from pathlib import Path
from unittest.mock import patch
import sys,hashlib,json
import numpy as np
import yaml
from construct_robot.application import scan_four_pass as fp
from construct_robot.application.scan_correction import load_estimate_detail, history_dir
from construct_robot.application.kiro_estimate import _groove_end_frame
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.teaching_yaml import atomic_yaml, read_pass_teaching_reference
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CFG=ROOT/'construct_description/config'
SCAN=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-203525_scan')
REF=CFG/'scan_teaching/cap_aim_reference_3g.yaml'
EV=OUT/'evidence';EV.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
inputs={'I_start.yaml':CFG/'welding_3g/right_manipulator_weld_start_state.yaml',
        'J_goal.yaml':CFG/'welding_3g/right_manipulator_weld_end_state.yaml',
        'estimate.json':SCAN/'hongik_estimate/estimate.json',
        'calib_used.json':SCAN/'hongik_estimate/calib_used.json',
        'previous_cap_reference.yaml':REF,
        'adjustment.yaml':CFG/'scan_teaching/four_pass_adjustment_3g.yaml',
        'wire.yaml':CFG/'scan_teaching/wire_tip_offset.yaml',
        'fill_reference.yaml':CFG/'scan_teaching/fill_aim_reference_3g.yaml',
        'handeye.yaml':CFG/'scan_teaching/eoat_kiro_handeye_3g.yaml',
        'orientations.yaml':CFG/'scan_teaching/pass_orientations_3g.yaml'}
manifest_path=OUT/'manifest.json'
if not manifest_path.exists():
    manifest={}
    for name,path in inputs.items():
        data=path.read_bytes();(EV/name).write_bytes(data)
        manifest[name]={'source':str(path),'sha256':hashlib.sha256(data).hexdigest()}
    manifest_path.write_text(json.dumps(manifest,indent=2))
manifest=json.loads(manifest_path.read_text())
def check():
    for name,row in manifest.items():
        if sha(Path(row['source']))!=row['sha256']:raise RuntimeError('Input changed: '+name)
check()
est=json.loads((EV/'estimate.json').read_text())
L=next(row['L_m'] for row in load_estimate_detail(SCAN)['passes'] if row['k']==3)
ori=fp.load_pass_orientations(weld_position='3G')
before=fp.four_pass_targets(SCAN,None,ori,position='3G',passes=(3,))
shift=fp.pass_target_adjustment(fp.load_target_adjustment('3G'),3)['tcp_shift_world_m']
local={};truth={}
for end,file in [('start','I_start.yaml'),('goal','J_goal.yaml')]:
    doc=yaml.safe_load((EV/file).read_text());p=doc['tcp_pose_world']
    truth[end]=aim_from_tcp([p['position_m'][a] for a in 'xyz'],[p['orientation_xyzw'][a] for a in 'xyzw'],L)
direction=truth['goal']-truth['start'];direction/=np.linalg.norm(direction)
inset=fp.pass_target_adjustment(fp.load_target_adjustment('3G'),3)['end_inset_m']
for end,sign in [('start',-1),('goal',1)]:
    # Invert the common final path trim; the generated final tip must equal I/J.
    target_before_trim=truth[end]+sign*direction*inset
    origin,u,w,n,inward,length=_groove_end_frame(est,end)
    local[end]=np.linalg.solve(np.c_[u*inward,w,n],target_before_trim-shift-origin)*1000
opening=before[3]['cap_aim_3g']['start']['opening_mm'];depth=est['groove']['depth_mm']
common=np.array([(local['start'][0]-local['goal'][0])/2,
                 (local['start'][1]+local['goal'][1])/2-opening/2,
                 (local['start'][2]+local['goal'][2])/2-(depth+1.)])
ends={}
for end,sgn in [('start',1),('goal',-1)]:
    v=local[end]-common*np.array([sgn,1,1])
    ends[end]={'inset_mm':float(v[0]),'opening_fraction':float(v[1]/opening),'above_top_mm':float(v[2]-depth)}
ref={'schema':'cap_aim_reference_3g_v2','enabled':True,'id':'P3_IJ_203830_20261113',
     'reference_scan':str(SCAN),'origin_offset_travel_bevel_normal_mm':common.tolist(),'ends':ends,
     'reference_wire_model_m':np.asarray(L).tolist(),'fitted_final_end_inset_m':float(inset),'reference_target_adjustment':before[3]['target_adjustment'],
     'reference_posture_3g':before[3].get('posture_3g'),'evidence_directory':str(EV),
     'evidence_manifest':manifest,
     'note':'P3-only empirical scan-to-wire position calibration from current I/J. Common offset expressed in '
            'START->GOAL travel / bevel / plate-normal axes; per-end placement relative to corrected frame. '
            'Replaces cap defect-skipping insets, retains existing global correction exactly once. '
            'Not a hand-eye solution or independent accuracy validation. New placements need validation.'}
CANDIDATE=OUT/'cap_aim_reference_3g.yaml';atomic_yaml(CANDIDATE,ref)
active=fp.load_cap_reference(CANDIDATE)
with patch.object(fp,'load_cap_reference',lambda:active),patch.object(fp,'history_dir',lambda _:OUT/'candidate_history'):
    folder,after=fp.write_four_pass_teaching(SCAN,None,ori,position='3G',passes=(3,),out_dir=OUT/'generated')
rows={}
for end in ('start','goal'):
    tip=aim_from_tcp(*after[3][end],L)
    np.testing.assert_allclose(tip,truth[end],atol=1e-12,rtol=0)
    np.testing.assert_array_equal(after[3][end][1],before[3][end][1])
    rows[end]={'delta_world_mm':((tip-aim_from_tcp(*before[3][end],L))*1000).tolist(),
               'fit_residual_mm':((tip-truth[end])*1000).tolist(), 'taught_tip_world_m':truth[end].tolist(),
               'raw_local_mm':local[end].tolist(),'rule':ends[end]}
parsed=read_pass_teaching_reference(folder/'pass_3.yaml',3)
assert parsed['requires_ik'] and not parsed.get('target_review_required')
report={'scan':str(SCAN),'reference_id':ref['id'],'origin_offset_travel_bevel_normal_mm':common.tolist(),
        'ends':rows,'same_data_fit_not_independent_validation':True,'orientation_preserved':True,'robot_commands':False}
# Re-run the rule on the previous independent scan, without changing its output.
with patch.object(fp,'load_cap_reference',lambda:active):
    prior=fp.four_pass_targets(SCAN.parent/'20261113-201259_scan',None,ori,position='3G',passes=(3,))
report['previous_scan_difference_mm']={e:((aim_from_tcp(*prior[3][e],L)-truth[e])*1000).tolist() for e in ('start','goal')}
check()
if '--activate' in sys.argv:
    if (OUT/'activated.json').exists():raise RuntimeError('Already activated')
    current=fp.four_pass_dir(SCAN,'3G')/'pass_3.yaml'
    archive=history_dir(SCAN)/'four_pass_3G/pass_3.yaml'
    for name,path in [('operating_pass_3_before.yaml',current),('archived_pass_3_before.yaml',archive)]:
        if path.exists():
            doc=yaml.safe_load(path.read_text()) or {}
            if doc.get('correction_history') or doc.get('generated_from',{}).get('touch_correction'):
                raise RuntimeError('Additional touch correction must be reconciled: '+str(path))
            (EV/name).write_bytes(path.read_bytes())
    check()
    atomic_yaml(REF,ref)
    for path in (current,archive):atomic_yaml(path,yaml.safe_load((folder/'pass_3.yaml').read_text()))
    for name,row in manifest.items():
        if name!='previous_cap_reference.yaml':assert sha(Path(row['source']))==row['sha256']
    verify=fp.four_pass_targets(SCAN,None,ori,position='3G',passes=(3,))
    for end in ('start','goal'):np.testing.assert_allclose(aim_from_tcp(*verify[3][end],L),truth[end],atol=1e-12,rtol=0)
    report.update(config=str(REF),operating_pass=str(current),requires_gui_restart_for_v2=True)
    (OUT/'activated.json').write_text(json.dumps(report,indent=2))
else:(OUT/'candidate_report.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
