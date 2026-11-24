"""Materialize a file-only preflight case using the running server's parameters."""
from pathlib import Path
import json,hashlib
import rclpy
from rcl_interfaces.srv import GetParameters
from std_srvs.srv import Trigger
from ament_index_python.packages import get_package_share_directory
from welding_interfaces.action import PrecisionSensing
from hongik_scan_ros.kiro_teach import load_teach_file,teach_goal_id
from hongik_scan_ros.kiro_case import Context,materialize_goal
from hongik_scan_ros.precision_sensing_server import _platform_params,kiro_platform,gravity_in_base
from hongik_scan_ros.kiro_r5_io import goal_inputs
R=Path('/home/irs/Downloads/hongik_z_adjust_184mm_20261106');P=Path('/home/irs/hongik_fine_sensing_bf930d0');teach=load_teach_file(P/'kiro_teach_scan184_oldz.yaml')
rclpy.init();n=rclpy.create_node('scan184_file_preflight')
def call(kind,topic,req):
 c=n.create_client(kind,topic);assert c.wait_for_service(timeout_sec=10),topic
 f=c.call_async(req);rclpy.spin_until_future_complete(n,f,timeout_sec=15);assert f.done() and f.result() is not None;return f.result()
r=call(Trigger,'/hongik_fine_sensing/hongik_auto_teach_server/status',Trigger.Request());assert r.success and 'running=False' in r.message,r.message
keys=['platform_config','setup_file','pack_dir','r5_python','r5_source_root','r5_native_environment','r5_kernel_environments','calib_file','client_python','computation_limit_s','computation_limit_source','r5_threads']
r=call(GetParameters,'/hongik_fine_sensing/hongik_precision_sensing_server/get_parameters',GetParameters.Request(names=keys))
v={k:(x.double_value if x.type==3 else x.string_value) for k,x in zip(keys,r.values)}
r=call(GetParameters,'/robot_state_publisher/get_parameters',GetParameters.Request(names=['robot_description']));xml=r.values[0].string_value
params=_platform_params(v['platform_config']);plat=kiro_platform(params)
ctx=Context(out_root=R/'preflight_cases',acquisition_root=P/'runs/acq',pack_dir=Path(v['pack_dir'] or str(Path(get_package_share_directory('hongik_scan_ros'))/'config/kiro/pack')),platform_config=Path(v['platform_config']),platform_params=params,base_frame=plat['base_frame'],world_frame=plat['world_frame'],tcp_frame=plat['tcp_frame'],flange_frame=plat['flange_frame'],tool_links=plat['tool_links'],arm_links=plat['arm_links'],gravity_base=gravity_in_base(xml,plat),r5_python=v['r5_python'],r5_root=Path(v['r5_source_root']),native_environment=v['r5_native_environment'],kernel_environments=v['r5_kernel_environments'].split(),cell_reference_posture=str(P/'cell_reference_posture.yaml'),calib_file=v['calib_file'],client_python=v['client_python'] or '/usr/bin/python3',computation_limit_s=v['computation_limit_s'],computation_limit_source=v['computation_limit_source'],robot_description=xml,package_share=get_package_share_directory,r5_environment={k:v['r5_threads'] for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
g=PrecisionSensing.Goal();g.welding_position=teach['welding_position']
for attr,key in [('pose_a','pose_a_m'),('pose_b','pose_b_m')]:
 pose=getattr(g,attr);pose.orientation.w=1.
 for axis,value in zip('xyz',teach[key]):setattr(pose.position,axis,value)
case=materialize_goal(goal_inputs(g),v['setup_file'],ctx,teach_path=teach['path'],goal_id=teach_goal_id(teach['sha256']),delivery='ends')
(R/'preflight_case.json').write_text(json.dumps(case,indent=2));print(json.dumps(case['capture'],indent=2));n.destroy_node();rclpy.shutdown()
