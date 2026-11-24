"""Offline fit of the operator's P2 I/J. No ROS service, robot motion, or GUI changes.
Run once; refuses to overwrite evidence/config. Generated references require IK on load.
"""
from pathlib import Path
import hashlib
import json
import shutil
from unittest.mock import patch
import numpy as np
import yaml
from construct_robot.application import scan_four_pass as fp
from construct_robot.application.kiro_estimate import _groove_end_frame

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SCAN = Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-053911_scan')
CFG = ROOT / 'construct_description/config'
REF = CFG / 'scan_teaching/fill_aim_reference_3g.yaml'
DEST = Path('/home/irs/ros2_ws/weld_feedback/3g/scan_four_pass_20261113-053911_scan_3G_P2_IJ')
if REF.exists() or (OUT / 'evidence').exists():
    raise SystemExit('Evidence/config already exists; inspect it rather than fitting cumulatively')
(OUT / 'evidence').mkdir()
files = {
    'I.yaml': CFG / 'welding_3g/right_manipulator_weld_start_state.yaml',
    'J.yaml': CFG / 'welding_3g/right_manipulator_weld_end_state.yaml',
    'fill_posture.yaml': CFG / 'welding_3g/pass_postures/fill_20261113-054246.yaml',
    'target_adjustment.yaml': CFG / 'scan_teaching/four_pass_adjustment_3g.yaml',
    'wire_tip_offset.yaml': CFG / 'scan_teaching/wire_tip_offset.yaml',
    'estimate.json': SCAN / 'hongik_estimate/estimate.json',
    'scan.json': SCAN / 'scan.json',
    'calib_used.json': SCAN / 'hongik_estimate/calib_used.json',
}
manifest = {}
for name, path in files.items():
    if path.is_file():
        shutil.copy2(path, OUT / 'evidence' / name)
        manifest[name] = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
original = Path('/home/irs/ros2_ws/weld_feedback/3g/scan_four_pass_20261113-053911_scan_3G')
for k in fp.PASSES:
    shutil.copy2(original / f'pass_{k}.yaml', OUT / 'evidence' / f'original_pass_{k}.yaml')
ori = fp.load_pass_orientations(weld_position='3G')
raw = fp.four_pass_targets(SCAN, None, ori, position='3G')
est = json.loads(files['estimate.json'].read_text())
taught = {end: yaml.safe_load(files[name].read_text()) for end,name in [('start','I.yaml'),('goal','J.yaml')]}
residuals, report = {}, {}
for end, doc in taught.items():
    p = np.array([doc['tcp_pose_world']['position_m'][a] for a in 'xyz'])
    _,u,w,n,inward,_ = _groove_end_frame(est,end)
    delta = p - raw[2][end][0]
    residuals[end] = (np.linalg.solve(np.c_[u*inward,w,n],delta)*1000).tolist()
    report[end] = {'taught_tcp_world_m':p.tolist(), 'raw_tcp_world_m':raw[2][end][0].tolist(),
                   'delta_world_mm':(delta*1000).tolist(),'raw_fill_diagnostics':raw[2]['fill_aim_3g'][end]}
ref = {'schema':'fill_aim_reference_3g_v1','enabled':True,'id':'P2_IJ_20261113_0544',
       'reference_scan':str(SCAN),'baseline_method':'bevel_bead_toe',
       'residual_inward_bevel_normal_mm':residuals,
       'note':'P2 only: empirical target residual with existing 3G global adjustment and saved fill posture. '
              'Includes teaching/calibration errors; not sensor truth or independent accuracy validation. '
              'Revalidate if wire, posture, calibration or bead class changes. I=start/lower; J=goal/upper.',
       'evidence':manifest,'reference_target_adjustment':raw[2].get('target_adjustment'),
       'reference_posture_3g':raw[2].get('posture_3g')}
REF.write_text(yaml.safe_dump(ref,sort_keys=False,allow_unicode=True))
seed_doc = taught['start']['joint_state']
with patch.object(fp,'history_dir',lambda _: OUT / 'generated_history'):
    folder, corrected = fp.write_four_pass_teaching(SCAN,None,ori,position='3G',out_dir=DEST,
        ik_seed=(seed_doc['names'],seed_doc['positions_rad']))
for end in taught:
    actual = corrected[2][end][0]
    report[end]['corrected_tcp_world_m'] = actual.tolist()
    report[end]['fit_error_mm'] = float(np.linalg.norm(actual-np.array(report[end]['taught_tcp_world_m']))*1000)
    assert report[end]['fit_error_mm'] < 1e-7
for k in (1,3,4):
    for name in fp.START_SIDE_POSES + fp.GOAL_SIDE_POSES:
        np.testing.assert_array_equal(raw[k][name][0], corrected[k][name][0])
report.update({'output_folder':str(folder), 'other_passes_unchanged':True,'robot_motion_s':0,
               'validation':'Same-data fit only. No live robot/IK validation; requires_ik=true.'})
(OUT/'comparison.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
