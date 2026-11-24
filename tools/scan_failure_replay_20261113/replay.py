"""Offline post-processing of saved scans. No ROS calls, motion, or operational-file overwrite."""
from pathlib import Path
from unittest.mock import patch
import json,time
import numpy as np
from construct_robot.application import scan_four_pass as fp
from construct_robot.application.multipass_controller import require_usable_pass_target
from construct_robot.io.teaching_yaml import read_pass_teaching_reference
OUT=Path(__file__).resolve().parent
ori=fp.load_pass_orientations(weld_position='3G')
report=[]
for name in ('20261113-060451_scan','20261113-060733_scan'):
    scan=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g')/name
    begin=time.perf_counter()
    with patch.object(fp,'history_dir',lambda _:OUT/'history'/name):
        folder,targets=fp.write_four_pass_teaching(scan,None,ori,position='3G',out_dir=OUT/name,
                                                 ik_seed=ori[2]['joints'])
    duration=time.perf_counter()-begin
    results={}
    for k,row in targets.items():
        ref=read_pass_teaching_reference(folder/f'pass_{k}.yaml',k)
        try:
            require_usable_pass_target(ref,k)
            review=False
        except ValueError:
            review=True
        for p in fp.START_SIDE_POSES+fp.GOAL_SIDE_POSES:
            assert np.isfinite(row[p][0]).all()
        results[k]={'review_required':review,'reasons':ref.get('target_review_required'),
                    'fill':row.get('fill_aim_3g'),'cap':row.get('cap_aim_3g'),
                    'requires_ik':ref['requires_ik']}
    assert results[2]['review_required'] and not results[3]['review_required']
    report.append({'scan':str(scan),'output':str(folder),'target_generation_and_yaml_s':duration,
                   'robot_motion_s':0,'note':'Offline generation/loader checks only; no fresh scan, IK or execution.',
                   'passes':results})
(OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
for r in report:
    print(Path(r['scan']).name,'generation+YAML seconds',round(r['target_generation_and_yaml_s'],3),
          'review passes',[k for k,v in r['passes'].items() if v['review_required']], 'robot motion 0s')
