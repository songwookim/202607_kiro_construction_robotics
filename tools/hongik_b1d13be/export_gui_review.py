"""Export review-only four-pass folder; schema verification and optional endpoint IK, no movement."""
from pathlib import Path
import copy,json,hashlib,csv,shutil,math
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from hongik_scan_ros.precision_sensing_server import convert_plan,_platform_params,kiro_platform
from construct_robot.io.teaching_yaml import read_pass_teaching_reference
from construct_robot.application.scan_four_pass import WAIT_LIFT_M,WELD_WAIT_LIFT_M
from construct_robot.core.scan_reference import plate_weave_direction
RUN=Path('/home/irs/hongik_fine_sensing_b1d13be/runs/20261106_131313_196_ps');W=RUN/'calibration_review';est=W/'ends/end_estimate.json';assert est.is_file(),'offline estimator not ready'
OUT=Path('/home/irs/ros2_ws/weld_feedback/scan_four_pass_hongik_b1d13be_20261106_131313_calibration_review');assert not OUT.exists(),'do not overwrite';OUT.mkdir()
plat=kiro_platform(_platform_params('/home/irs/hongik_fine_sensing_b1d13be/src/scan_stack/hongik_scan_ros/config/hongik_kiro.yaml'))
result=convert_plan(W,est,plat,(RUN/'robot/robot_description.urdf').read_text());assert int(result['outcome'].code)==0 if hasattr(result['outcome'],'code') else True
snap=W/'calibration_snapshot';orients=yaml.safe_load((snap/'pass_orientations.yaml').read_text())['passes'];tip=np.array(yaml.safe_load((snap/'wire_tip_offset.yaml').read_text())['tip_tcp_m']);doc=json.loads(est.read_text());orig=json.loads((RUN/'ends/end_estimate.json').read_text());trans=np.array(result['world_from_base']['matrix']);n=np.array(doc['seam_frame']['n']);u=np.array(doc['seam_frame']['u']);w=np.array(doc['seam_frame']['w']);S=np.array(doc['seam_frame']['S_mm'])/1000;S_world=trans[:3,:3]@S+trans[:3,3];normal=trans[:3,:3]@n;transverse_axis=trans[:3,:3]@w
reports=[]
for k in range(1,5):
 source=W/'kiro'/f'pass_{k}.yaml';d=yaml.safe_load(source.read_text());raw=yaml.safe_load((RUN/'kiro'/f'pass_{k}.yaml').read_text());poses={};pqs={}
 for end in ['start','goal']:
  pd=d['current_'+end];p=np.array([pd['position_m'][a] for a in 'xyz']);q=np.array([pd['orientation_xyzw'][a] for a in 'xyzw']);R=Rotation.from_quat(q).as_matrix();pqs[end]=(p,q);baseaim=p+R@tip
  # Match current GUI policy: Pass 2 waits over groove center; other waits over own wire aim.
  aim=baseaim.copy()
  if k==2:aim-=transverse_axis*float((aim-S_world)@transverse_axis)
  pqs[end+'_wait']=(aim+np.array([0,0,WAIT_LIFT_M])-R@tip,q)
  pqs['weld_wait' if end=='start' else 'weld_finish']=(aim+np.array([0,0,WELD_WAIT_LIFT_M])-R@tip,q)
  oldp=np.array([raw['current_'+end]['position_m'][a] for a in 'xyz']);oldq=np.array([raw['current_'+end]['orientation_xyzw'][a] for a in 'xyzw']);guiq=np.array([orients[k]['orientation_xyzw'][a] for a in 'xyzw'])
  reports.append({'pass':k,'endpoint':end,'original_world_mm':(oldp*1000).tolist(),'gui_rebased_world_mm':(p*1000).tolist(),'delta_mm':((p-oldp)*1000).tolist(),'delta_norm_mm':float(np.linalg.norm(p-oldp)*1000),'orientation_change_from_original_deg':float(Rotation.from_matrix(Rotation.from_quat(oldq).as_matrix().T@R).magnitude()*180/np.pi),'source_attitude_difference_from_GUI_taught_deg':float(Rotation.from_matrix(Rotation.from_quat(guiq).as_matrix().T@R).magnitude()*180/np.pi)})
 mapping={'start_wait':'weld_start_wait','start':'weld_start','goal_wait':'weld_goal_wait','goal':'weld_end','weld_wait':'weld_wait','weld_finish':'weld_finish'}
 for endpoint,name in mapping.items():
  p,q=pqs[endpoint];seed=orients[k]['joint_state'];poses[name]={'planning_group':'right_manipulator','joint_state':copy.deepcopy(seed),'tcp_pose_world':{'position_m':dict(zip('xyz',map(float,p))),'orientation_xyzw':dict(zip('xyzw',map(float,q)))},'capture_provenance':{'capture_source':'hongik_offline_calibration_review','joint_state':'GUI taught seed only; not IK validated','source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}}
 out={'schema':'construct_robot_pass_teaching_v1','pass':k,'frame_id':'World','tcp_frame':'right_manipulator_ee_point','status':'calibration_review_unvalidated','requires_ik':True,'poses':poses,'source_reference':str(source),'source_reference_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_reference_kind':'hongik_offline_end_estimate','weave_geometry':{'reference':'scan_plate_plane','normal_world':normal.tolist(),'transverse_vector_world':plate_weave_direction(pqs['start'][0],pqs['goal'][0],normal).tolist()},'generated_from':{'scan_capture':str(RUN),'handeye':str(snap/'eoat_kiro_handeye.yaml'),'wire_tip':str(snap/'wire_tip_offset.yaml'),'attitude':'Hongik source B2 programme attached to measured seam; GUI I/O/P attitude NOT substituted','wait_policy':f'{WAIT_LIFT_M*1000:.1f}mm start/goal waits; {WELD_WAIT_LIFT_M*1000:.1f}mm weld wait/finish World +Z; P2 centered over groove'},'review':{'execution_qualified':False,'optical_calibration_validated_at_this_scan_attitude':False,'trajectory_collision_checked':False,'physical_tip_alignment_checked':False,'reason':'Current GUI hand-eye is attitude-specific; Hongik scan attitude differs about 56 degrees. Load for review and plan preview only.'}}
 path=OUT/f'pass_{k}.yaml';path.write_text(yaml.safe_dump(out,sort_keys=False));read_pass_teaching_reference(path,k)
shutil.copytree(snap,OUT/'calibration_snapshot');(OUT/'pose_comparison.json').write_text(json.dumps(reports,indent=2));(W/'gui_export.json').write_text(json.dumps({'folder':str(OUT),'loader_verified_passes':[1,2,3,4],'execution_qualified':False},indent=2));print(OUT)
