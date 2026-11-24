"""Offline re-estimate and P3 target calculation. No robot/controller commands."""
import json,time
from pathlib import Path
from construct_robot.application.kiro_estimate import run_kiro_estimate
from construct_robot.application.scan_four_pass import four_pass_targets,load_pass_orientations
import numpy as np
out=Path(__file__).parent
scan=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-201259_scan')
calib='/home/irs/ros2_ws/src/construct_robot_ros2/construct_description/config/scan_teaching/eoat_kiro_handeye_3g.yaml'
lines=[]
def log(line):
 lines.append(line);print(line,flush=True)
t=time.perf_counter()
r=run_kiro_estimate(scan,weld_direction='S->E',calib_path=calib,allow_surface_band=True,log=log)
r['offline_elapsed_s']=time.perf_counter()-t
(out/'pipeline_result.json').write_text(json.dumps(r,indent=2,default=str))
(out/'pipeline_progress.log').write_text('\n'.join(lines)+'\n')
t=time.perf_counter()
p=four_pass_targets(scan,None,load_pass_orientations(weld_position='3G'),position='3G',passes=(3,))
(out/'p3_targets.json').write_text(json.dumps(p,indent=2,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v)))
print('Offline estimate seconds',r['offline_elapsed_s'],'targets seconds',time.perf_counter()-t)
print('No robot motion, no IK/controller calls, no teaching or calibration update')
