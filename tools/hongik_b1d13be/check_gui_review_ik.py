"""Read-only endpoint IK + FK checks; no trajectory or robot action client."""
from pathlib import Path
import json,time,hashlib
import numpy as np,yaml,rclpy
from moveit_msgs.srv import GetPositionIK
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.srv import GetParameters
from scipy.spatial.transform import Rotation
from hongik_scan_ros.pose_fk import FkPoseModel
from scan_l0.arm_configuration import arm_branch
OUT=Path('/home/irs/ros2_ws/weld_feedback/scan_four_pass_hongik_b1d13be_20261106_131313_calibration_review');RUN=Path('/home/irs/hongik_fine_sensing_b1d13be/runs/20261106_131313_196_ps')
rclpy.init();n=rclpy.create_node('hongik_review_ik_only');c=n.create_client(GetPositionIK,'/compute_ik');assert c.wait_for_service(timeout_sec=10)
pc=n.create_client(GetParameters,'/robot_state_publisher/get_parameters');assert pc.wait_for_service(timeout_sec=10);f=pc.call_async(GetParameters.Request(names=['robot_description']));rclpy.spin_until_future_complete(n,f,timeout_sec=10);xml=f.result().values[0].string_value
assert hashlib.sha256(xml.encode()).hexdigest()==hashlib.sha256((RUN/'robot/robot_description.urdf').read_bytes()).hexdigest(),'live URDF differs'
model=FkPoseModel(xml,'World','right_manipulator_ee_point','live URDF');records=[]
for k in range(1,5):
 path=OUT/f'pass_{k}.yaml';d=yaml.safe_load(path.read_text());docchanged=False
 for name,p in d['poses'].items():
  a=p['tcp_pose_world'];req=GetPositionIK.Request();q=req.ik_request;q.group_name='right_manipulator';q.ik_link_name='right_manipulator_ee_point';q.pose_stamped.header.frame_id='World'
  for axis in 'xyz':setattr(q.pose_stamped.pose.position,axis,a['position_m'][axis])
  for axis in 'xyzw':setattr(q.pose_stamped.pose.orientation,axis,a['orientation_xyzw'][axis])
  q.robot_state.joint_state.name=p['joint_state']['names'];q.robot_state.joint_state.position=p['joint_state']['positions_rad'];q.robot_state.is_diff=True;q.avoid_collisions=True;q.timeout.nanosec=150000000
  f=c.call_async(req);rclpy.spin_until_future_complete(n,f,timeout_sec=5);answer=f.result() if f.done() else None;row={'pass':k,'pose':name,'error_code':None if answer is None else answer.error_code.val,'collision_check_scene':'current MoveIt scene only, no generated scan specimen/support objects','path_checked':False}
  if answer is not None and answer.error_code.val==1:
   m=dict(zip(answer.solution.joint_state.name,answer.solution.joint_state.position));names=list(model.joint_names);joints=[float(m[x]) for x in names];T=model.fk(joints);pos=np.array([a['position_m'][x] for x in 'xyz']);rot=Rotation.from_quat([a['orientation_xyzw'][x] for x in 'xyzw']).as_matrix();row.update(position_error_mm=float(np.linalg.norm(T[:3,3]-pos)*1000),rotation_error_deg=float(Rotation.from_matrix(T[:3,:3].T@rot).magnitude()*180/np.pi),branch=arm_branch(model.chain,names,np.array(joints)))
   if row['position_error_mm']<1 and row['rotation_error_deg']<.2 and row['branch']=='elbow_up/shoulder-':
    p['joint_state']={'names':names,'positions_rad':joints};p['capture_provenance']['joint_state']='read-only /compute_ik solution + URDF FK checked; not a trajectory admission';docchanged=True;row['acceptable_endpoint_seed']=True
   else:row['acceptable_endpoint_seed']=False
  else:row['acceptable_endpoint_seed']=False
  records.append(row)
 d['review']['endpoint_ik_ok']=all(r['acceptable_endpoint_seed'] for r in records if r['pass']==k)
 path.write_text(yaml.safe_dump(d,sort_keys=False))
(OUT/'endpoint_ik_review.json').write_text(json.dumps({'no_robot_motion':True,'collision_scene_limit':'Endpoint checks do not include missing physical jig or generated scan scene; no path admission.','records':records},indent=2));print('IK usable',sum(r['acceptable_endpoint_seed'] for r in records),'/',len(records));print([(r['pass'],r['pose'],r['error_code'],r.get('branch')) for r in records if not r['acceptable_endpoint_seed']]);n.destroy_node();rclpy.shutdown()
