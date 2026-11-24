import sys,json,time
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/irs/ros2_ws/src/construct_robot_ros2/construct_robot')
from construct_robot.core.surface_band_estimate import estimate_surface_band
from construct_robot.core.groove_estimate import plate_up
root=Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g')
ref=json.loads((root/'20261113-200612_scan/hongik_estimate/estimate.json').read_text())
d=np.load(root/'20261113-201259_scan/scan.npz'); P=d['points_world_m'];T=d['T_world_optical'];t=time.perf_counter()
g=estimate_surface_band(P,d['points_frame_index'],T[:,:3,3],up=plate_up(T[:,:3,2],P),reference={'bevel_world':ref['groove']['bevel_world'],'source':'20261113-200612_scan'})
print('SECONDS',time.perf_counter()-t)
print({k:v for k,v in g.items() if k!='surface_band'})
print({k:v for k,v in g['surface_band'].items() if k!='observed_centres_mm'})
Path(__file__).with_name('result.json').write_text(json.dumps(g,default=lambda v:v.tolist(),indent=2))
