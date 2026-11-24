"""Offline recalibration trial; immutable raw source, no robot commands."""
from pathlib import Path
import json,hashlib,shutil
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from hongik_scan_ros.pose_fk import FkPoseModel
R=Path('/home/irs/hongik_fine_sensing_b1d13be/runs/20261106_131313_196_ps');W=R/'calibration_review';W.mkdir(exist_ok=True)
C=Path('/home/irs/ros2_ws/src/construct_robot_ros2/construct_description/config/scan_teaching');files=['eoat_kiro_handeye.yaml','wire_tip_offset.yaml','handeye_reference.yaml','pass_orientations.yaml'];snap=W/'calibration_snapshot';snap.mkdir(exist_ok=True)
for name in files:shutil.copy2(C/name,snap/name)
he=yaml.safe_load((snap/files[0]).read_text());tip=yaml.safe_load((snap/files[1]).read_text());ref=yaml.safe_load((snap/files[2]).read_text())
model=FkPoseModel((R/'robot/robot_description.urdf').read_text(),'robot_base_link','hongik_flange','captured model')
Tfl,moving=model.fixed_transform('hongik_flange','hongik_laser_link');assert Tfl is not None and not moving
Tlo=np.eye(4);Tlo[:3,:3]=Rotation.from_euler('xyz',he['rpy']).as_matrix();Tlo[:3,3]=he['xyz'];new=Tfl@Tlo
cap=json.loads((R/'capture.json').read_text());oldcap=Path(cap['out_dir']);log=json.loads((oldcap/'run_log.json').read_text());outcap=W/'rebased_capture';outcap.mkdir(exist_ok=True);newlog=json.loads(json.dumps(log));displacements=[];Ds=[]
for lg in newlog['legs']:
 oldpath=Path(lg['raw']);target=outcap/'legs'/oldpath.parent.name/'raw.npz';target.parent.mkdir(parents=True,exist_ok=True)
 with np.load(oldpath,allow_pickle=False) as raw:data={k:raw[k] for k in raw.files}
 cal=json.loads(str(data['calib_json']));old=np.array(cal['T_flange_opt']);bf=np.array(data['robot_T_base_flange']);mid=bf[len(bf)//2];D=mid@new@np.linalg.inv(old)@np.linalg.inv(mid);Ds.append(D)
 # Preserve recorded timing/noise policy; update hand-eye geometry only. GUI priors are lab-derived and not transferred.
 cal['T_flange_opt']=new.tolist();cal['source']=str(snap/'eoat_kiro_handeye.yaml')+'; geometry-only offline trial; timing/noise from original raw';data['calib_json']=np.array(json.dumps(cal));np.savez_compressed(target,**data);lg['raw']=str(target);lg['offline_rebased_from']=str(oldpath)
 p0=np.array(log['inputs']['rough_start_m']);p1=np.array(log['inputs']['rough_end_m']);points=np.array([p0,p1]);displacements.append(((points@D[:3,:3].T+D[:3,3])-points).tolist())
(outcap/'run_log.json').write_text(json.dumps(newlog,indent=2));req=json.loads((R/'ends/request.json').read_text());req['captures']=[str(outcap)];D=Ds[0]
for k in ['S0_m','E0_m']:req[k]=(D[:3,:3]@np.array(req[k])+D[:3,3]).tolist()
req['plate_normal']=(D[:3,:3]@np.array(req['plate_normal'])).tolist();req['plate_normal_source']='offline transform of rough prior with current GUI hand-eye, unvalidated at Hongik scan attitude'
req['tcp_from_wire_mm']=np.eye(4).tolist()
for i,v in enumerate(tip['tip_tcp_m']):req['tcp_from_wire_mm'][i][3]=float(v)*1000
# Do not promote the generated support's old coordinates into new end evidence.
req['support_tops']={};req['support_declared']={'note':'omitted in recalibration trial; require measured end-face evidence'}
(W/'request.json').write_text(json.dumps(req,indent=2));scanR=np.array(log['plan']['T_from'])[:3,:3]@np.array(log['plan']['tool_geometry']['T_flange_tcp'])[:3,:3];refR=Rotation.from_quat(ref['attitude_xyzw']).as_matrix();angle=float(Rotation.from_matrix(refR.T@scanR).magnitude()*180/np.pi)
calibdelta=np.linalg.norm(np.array(tip['tip_tcp_m'])-[0,0,.020])*1000
info={'status':'OFFLINE_RECALIBRATION_TRIAL_NOT_PHYSICALLY_VALIDATED','original_result_preserved':True,'files':{name:{'original':str(C/name),'snapshot':str(snap/name),'sha256':hashlib.sha256((snap/name).read_bytes()).hexdigest()} for name in files},'new_T_flange_opt':new.tolist(),'old_T_flange_opt':old.tolist(),'handeye_translation_difference_in_flange_mm':((new[:3,3]-old[:3,3])*1000).tolist(),'handeye_rotation_difference_deg':float(Rotation.from_matrix(old[:3,:3].T@new[:3,:3]).magnitude()*180/np.pi),'scan_tcp_attitude_difference_from_gui_calibration_reference_deg':angle,'point_displacements_at_rough_ends_mm':(np.array(displacements)*1000).tolist(),'wire_tip_nominal_tcp_m':[0,0,.020],'wire_tip_calibrated_tcp_m':tip['tip_tcp_m'],'wire_tip_vector_change_norm_mm':float(calibdelta),'timing_noise_policy':'original recording; GUI lab g1 priors not transferred','validation_limit':'GUI hand-eye translation calibrated in one scan attitude; height left to start touch; no physical verification at automatic Hongik scan attitude'}
(W/'calibration_audit.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))
