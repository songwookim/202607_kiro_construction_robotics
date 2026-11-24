"""Fit P3 rule from archived I/J and replay saved scans; no robot/ROS calls.
Leaves the operating pass folders and original teaching files untouched.
"""
from pathlib import Path
from unittest.mock import patch
import json,hashlib,time
import numpy as np
import yaml
from construct_robot.application import scan_four_pass as fp
from construct_robot.application.kiro_estimate import _groove_end_frame
from construct_robot.application.scan_correction import load_estimate_detail
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.teaching_yaml import read_pass_teaching_reference
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
CFG=ROOT/'construct_description/config/scan_teaching'
EVIDENCE=CFG/'history/cap_P3_IJ_20261113-081342'
OBS=yaml.safe_load((EVIDENCE/'reference.yaml').read_text())
SCAN=Path(OBS['reference_scan'])
ref_path=OUT/'cap_aim_reference_3g.yaml'
ori=fp.load_pass_orientations(weld_position='3G')
with patch.object(fp,'load_cap_reference',lambda:None):
    raw=fp.four_pass_targets(SCAN,None,ori,position='3G')
est=json.loads((SCAN/'hongik_estimate/estimate.json').read_text())
detail=load_estimate_detail(SCAN)
L=next(p['L_m'] for p in detail['passes'] if p['k']==3)
adj=fp.load_target_adjustment('3G')
shift=adj['tcp_shift_world_m'] if adj else np.zeros(3)
ends={};taught={}
for end,name in [('start','I_start.yaml'),('goal','J_goal.yaml')]:
    doc=yaml.safe_load((EVIDENCE/name).read_text());p=doc['tcp_pose_world']
    xyz=[p['position_m'][a] for a in 'xyz'];q=[p['orientation_xyzw'][a] for a in 'xyzw']
    taught[end]=aim_from_tcp(xyz,q,L)
    origin,u,w,n,sign,_=_groove_end_frame(est,end)
    local=np.linalg.solve(np.c_[u*sign,w,n],taught[end]-shift-origin)*1000
    ends[end]={'inset_mm':float(local[0]),
               'opening_fraction':float(local[1]/raw[3]['cap_aim_3g'][end]['opening_mm']),
               'above_top_mm':float(local[2]-est['groove']['depth_mm'])}
ref={'schema':'cap_aim_reference_3g_v1','enabled':True,'id':'P3_IJ_20261113_0805',
     'reference_scan':str(SCAN),'ends':ends,'evidence_directory':str(EVIDENCE),
     'evidence_manifest':OBS['evidence'],'reference_wire_model_m':np.asarray(L).tolist(),
     'reference_target_adjustment':raw[3].get('target_adjustment'),
     'reference_posture_3g':raw[3].get('posture_3g'),
     'note':'Empirical taught wire-tip rule in each newly scanned end/section frame. '
     'Replaces defect-skipping inset; no World-position anchor or specimen length scaling. '
     'Keeps current saved cap orientation. Start inset is slightly negative from taught data. '
     'Reference used groove-interior fallback and damaged start; new-specimen accuracy remains unverified.'}
ref_path.write_text(yaml.safe_dump(ref,sort_keys=False,allow_unicode=True))
active=fp.load_cap_reference(ref_path)
report=[]
for name in ['20261113-080502_scan','20261113-080257_scan']:
    scan=SCAN.parent/name
    with patch.object(fp,'load_cap_reference',lambda:None):
        before=fp.four_pass_targets(scan,None,ori,position='3G')
    started=time.perf_counter()
    with patch.object(fp,'load_cap_reference',lambda:active), patch.object(fp,'history_dir',lambda _:OUT/'history'/name):
        folder,after=fp.write_four_pass_teaching(scan,None,ori,position='3G',out_dir=OUT/name,ik_seed=ori[3]['joints'])
    elapsed=time.perf_counter()-started
    rows={}
    for k in (1,2,4):
        for pose in fp.START_SIDE_POSES+fp.GOAL_SIDE_POSES:
            np.testing.assert_array_equal(before[k][pose][0],after[k][pose][0])
    for k in fp.PASSES:
        assert read_pass_teaching_reference(folder/f'pass_{k}.yaml',k)['requires_ik']
    for end in fp.ENDS:
        new=aim_from_tcp(*after[3][end],L)
        rows[end]={'predicted_wire_world_m':new.tolist(),
                   'difference_to_reference_teaching_mm':((new-taught[end])*1000).tolist(),
                   'raw_cap':before[3]['cap_aim_3g'][end], 'corrected_cap':after[3]['cap_aim_3g'][end]}
        np.testing.assert_array_equal(before[3][end][1],after[3][end][1])
        if scan==SCAN:
            np.testing.assert_allclose(new,taught[end],atol=1e-12,rtol=0)
    report.append({'scan':str(scan),'output':str(folder),'generation_write_s':elapsed,
                   'robot_motion_s':0,'comparison':rows,'other_passes_unchanged':True,
                   'note':'Reference scan is fitting data; other scan has no independently taught ground truth.'})
(OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for r in report:
    print(Path(r['scan']).name,{e:d['difference_to_reference_teaching_mm'] for e,d in r['comparison'].items()})
print('Candidate config:',ref_path)
