import json
from pathlib import Path
import numpy as np
from construct_robot.application.scan_four_pass import four_pass_targets, load_pass_orientations
scan=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-201259_scan')
targets=four_pass_targets(scan,None,load_pass_orientations(weld_position='3G'),position='3G',passes=(3,))
Path(__file__).with_name('p3_targets.json').write_text(json.dumps(targets,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else str(v),indent=2))
for end in ('start','goal'):
 print(end,'aim World mm',np.asarray(targets[3]['aim_'+end])*1000)
print('P3 targets calculated; no IK, robot command, or active teaching write')
