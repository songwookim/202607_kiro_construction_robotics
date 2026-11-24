"""File-only scan geometry audit: no ROS node or motion."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
from hongik_scan_ros.pose_fk import FkPoseModel
from scan_core.path_gen import laser_plane_line_param
ROOT=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106')
CAP=Path('/home/irs/hongik_fine_sensing_bf930d0/runs/acq/ps20261106112459535_S1_cap')
d=json.loads((CAP/'run_log.json').read_text());p=d['plan'];record=json.loads((CAP/'commanded_trajectories.json').read_text())
S=np.array(d['inputs']['rough_start_m']);E=np.array(d['inputs']['rough_end_m']);L=np.linalg.norm(E-S);u=(E-S)/L;n=np.array(d['inputs']['job']['surface_normal']);w=np.cross(n,u);axes=np.array([u,w,n]);fo=np.array(p['tool_geometry']['T_flange_opt']);ft=np.array(p['tool_geometry']['T_flange_tcp']);A=np.array(p['T_from']);B=np.array(p['T_to'])
def points(T):
    O=T@fo;C=T@ft;t=np.sum((S-O[:,:3,3])*n,axis=1)/np.sum(O[:,:3,2]*n,axis=1)
    return dict(flange=T[:,:3,3],optical=O[:,:3,3],torch_tcp=C[:,:3,3],axis_hit=O[:,:3,3]+t[:,None]*O[:,:3,2],nominal_hit=S+laser_plane_line_param(O,S,u)[:,None]*u)
def local(P):return (P-S)@axes.T*1000
planned=points(np.array([A,B]));out={'base_frame':'robot_base_link','teach_start_mm':(S*1000).tolist(),'teach_end_mm':(E*1000).tolist(),'teach_length_mm':L*1000,'seam_unit':u.tolist(),'normal_unit':n.tolist(),'planned_length_mm':np.linalg.norm(B[:3,3]-A[:3,3])*1000,'planned_points_base_mm':{k:(v*1000).tolist() for k,v in planned.items()},'planned_points_seam_mm':{k:local(v).tolist() for k,v in planned.items()},'legs':{},'approach_rotation_deg':d['moves'][0]['rot_deg'],'pitch_deg':p['job']['pitch_deg'],'stripe_yaw_deg':p['stripe_yaw']['commanded_deg'],'standoff_mm':p['job']['standoff_m']*1000,'overscan_per_end_mm':p['coverage']['S']['scanned_beyond_m']*1000}
plot={'teach_base_mm':(np.array([S,E])*1000).tolist(),'planned_base_mm':out['planned_points_base_mm'],'planned_seam_mm':out['planned_points_seam_mm'],'moves':[],'legs':[]}
model=FkPoseModel((Path('/home/irs/hongik_fine_sensing_bf930d0/runs/20261106_112459_535_ps/robot/robot_description.urdf')).read_text(),'robot_base_link','hongik_flange','saved run URDF')
for move in record['moves']:
    cmd=move['commands'][0];idx=[cmd['joint_names'].index(x) for x in model.joint_names];Q=np.array([row['positions'] for row in cmd['points']]);T=np.array([model.fk(q[idx]) for q in Q]);P=points(T)
    plot['moves'].append({'name':move['name'],'torch_base_mm':(P['torch_tcp']*1000).tolist(),'torch_seam_mm':local(P['torch_tcp']).tolist()})
    if move['name'].startswith('leg'):
        delta=T[-1,:3,3]-T[0,:3,3];heading=delta/np.linalg.norm(delta);angle=np.degrees(np.arctan2(np.linalg.norm(np.cross(heading,u)),abs(heading@u)))
        command_perp=np.linalg.norm(np.cross(T[:,:3,3]-T[0,:3,3],heading),axis=1)*1000
        out['legs'][move['name']]={'command_heading_difference_from_teach_deg':float(angle),'command_knot_straightness_max_mm':float(command_perp.max()),'command_points':len(T)}
for i,leg in enumerate(['01_leg1_S_to_E','02_leg2_E_to_S']):
    with np.load(CAP/'legs'/leg/'raw.npz',allow_pickle=False) as raw:
        T=raw['robot_T_base_flange'];P=points(T);v=P['flange'];center=v.mean(axis=0);_,_,vh=np.linalg.svd(v-center,full_matrices=False);heading=vh[0];s=(v-center)@heading;res=np.linalg.norm((v-center)-s[:,None]*heading,axis=1)*1000
        # Same rigid-body orientation bound at every recorded robot sample, including pre/post roll.
        rots=Rotation.from_matrix(np.array([A[:3,:3].T@R for R in T[:,:3,:3]])).magnitude()*180/np.pi
        m=out['legs']['leg1_S_to_E' if i==0 else 'leg2_E_to_S'];m.update({'robot_samples':len(T),'measured_heading_difference_from_teach_deg':float(np.degrees(np.arctan2(np.linalg.norm(np.cross(heading,u)),abs(heading@u)))),'measured_flange_straightness_rms_mm':float(np.sqrt(np.mean(res**2))),'measured_flange_straightness_max_mm':float(res.max()),'measured_orientation_deviation_max_deg':float(rots.max()),'measured_tcp_cross_track_from_nominal_line_max_mm':float(np.max(np.linalg.norm(np.cross(P['torch_tcp']-planned['torch_tcp'][0],u),axis=1))*1000)} )
        # Absolute cross track includes fixed TCP offset only when comparing with taught line; nominal line above includes it.
        for k in ['torch_tcp','nominal_hit']:
            line_start=planned[k][0];res0=np.linalg.norm(np.cross(P[k]-line_start,u),axis=1)*1000;m[k+'_deviation_from_nominal_line_max_mm']=float(res0.max())
        plot['legs'].append({'name':leg,'torch_base_mm':(P['torch_tcp']*1000).tolist(),'hit_base_mm':(P['nominal_hit']*1000).tolist(),'torch_seam_mm':local(P['torch_tcp']).tolist(),'hit_seam_mm':local(P['nominal_hit']).tolist()})
(ROOT/'scan_geometry.json').write_text(json.dumps(out,indent=2));(ROOT/'scan_geometry_plot_data.json').write_text(json.dumps(plot));print(json.dumps(out,indent=2))
