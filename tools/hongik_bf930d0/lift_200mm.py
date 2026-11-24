"""Operator-authorized +World Z 200 mm, fixed attitude, no welding commands."""
import copy,json,time
from pathlib import Path
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from rbpodo_msgs.msg import SystemState
from moveit_msgs.srv import GetPositionFK
from std_srvs.srv import Trigger
from rcl_interfaces.srv import GetParameters
from construct_msgs.action import CartesianPath
from rosidl_runtime_py.convert import message_to_ordereddict
ROOT=Path('/home/irs/Downloads/hongik_run_bf930d0_20261106')
rclpy.init();node=rclpy.create_node('authorized_hongik_clearance_lift');state={};rows=[];active=None;pending=None
names=[f'right_manipulator_joint{i}' for i in range(1,7)]
def joint(m):
    q=dict(zip(m.name,m.position))
    if not all(n in q for n in names):return
    state.update(js=m,joint_at=time.monotonic());rows.append([time.monotonic()]+[q[n] for n in names])
node.create_subscription(JointState,'/joint_states',joint,qos_profile_sensor_data)
node.create_subscription(SystemState,'/right_rbpodo_hardware/system_state',lambda m:state.update(rb=message_to_ordereddict(m),rb_at=time.monotonic()),10)
node.create_subscription(Bool,'/touch/contact',lambda m:state.update(touch=m.data),qos_profile_sensor_data)
def wait(future,seconds):
    rclpy.spin_until_future_complete(node,future,timeout_sec=seconds)
    assert future.done(),'ROS response timeout'
    return future.result()
def service(kind,name,request):
    c=node.create_client(kind,name);assert c.wait_for_service(timeout_sec=10),name
    return wait(c.call_async(request),15)
def problem():
    now=time.monotonic()
    if now-state.get('joint_at',0)>.5 or now-state.get('rb_at',0)>.5:return 'stale robot feedback'
    if state.get('touch') is not False:return 'touch active or missing'
    rb=state['rb']
    for key in ['is_freedrive_mode','op_stat_collision_occur','op_stat_self_collision','op_stat_soft_estop_occur','op_stat_ems_flag','op_stat_sos_flag','init_error']:
        if rb.get(key):return key
    if any(rb.get('digital_out',[])) or any(rb.get('tfb_digital_out',[])):return 'digital output active'
    return None
try:
    r=service(Trigger,'/hongik_fine_sensing/hongik_auto_teach_server/status',Trigger.Request());assert r.success and 'running=False' in r.message,r.message
    r=service(GetParameters,'/cartesian_path_action_server/get_parameters',GetParameters.Request(names=['use_moveit','execute_motion','planning_frame']))
    assert r.values[0].bool_value and r.values[1].bool_value and r.values[2].string_value=='World',r
    end=time.monotonic()+3
    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
    assert not problem(),problem()
    recent=np.asarray([r for r in rows if r[0]>time.monotonic()-1]);assert len(recent)>30 and np.max(np.ptp(recent[:,1:],axis=0))<.001,'not stationary'
    req=GetPositionFK.Request();req.header.frame_id='World';req.fk_link_names=['right_manipulator_ee_point'];req.robot_state.joint_state=state['js']
    fk=service(GetPositionFK,'/compute_fk',req);assert fk.error_code.val==1,fk
    start=fk.pose_stamped[0].pose;target=copy.deepcopy(start);target.position.z+=.200
    goal=CartesianPath.Goal();goal.planning_group='right_manipulator';goal.interpolation_step=.002;goal.velocity_scale=.05;goal.tcp_speed_m_s=.010;goal.linear_motion_profile=True;goal.visualize_path=False;goal.waypoints=[start,target]
    client=ActionClient(node,CartesianPath,'/cartesian_path');assert client.wait_for_server(timeout_sec=10)
    print('Requested +World Z 200 mm, fixed attitude, cruise 10 mm/s. Planning only.',flush=True)
    h=wait(client.send_goal_async(goal),10);assert h.accepted
    planned=wait(h.get_result_async(),90);assert planned.status==4 and planned.result.success,planned.result.message
    print('PLAN:',planned.result.message,flush=True)
    rclpy.spin_once(node,timeout_sec=.02);assert not problem(),problem()
    qnow=dict(zip(state['js'].name,state['js'].position));qstart=dict(zip(req.robot_state.joint_state.name,req.robot_state.joint_state.position))
    assert max(abs(qnow[n]-qstart[n]) for n in names)<.001,'start changed after preview'
    goal.execute_requested=True;goal.reuse_approved_plan=True
    active=wait(client.send_goal_async(goal),10);assert active.accepted;pending=active.get_result_async();began=time.monotonic()
    print('EXECUTING approved lift.',flush=True)
    while not pending.done():
        rclpy.spin_once(node,timeout_sec=.02)
        why=problem()
        if why or time.monotonic()-began>90:
            print('Cancel:',why or 'timeout',flush=True);active.cancel_goal_async();wait(pending,20);raise RuntimeError(why or 'execution timeout')
    result=pending.result();assert result.status==4 and result.result.success,result.result.message
    end=time.monotonic()+1
    while time.monotonic()<end:rclpy.spin_once(node,timeout_sec=.02)
    req.robot_state.joint_state=state['js'];fk=service(GetPositionFK,'/compute_fk',req);assert fk.error_code.val==1
    actual=fk.pose_stamped[0].pose
    dp=np.array([getattr(actual.position,a)-getattr(start.position,a) for a in 'xyz'])
    expected=np.array([0.,0.,.2]);error=float(np.linalg.norm(dp-expected))
    doc={'status':result.status,'message':result.result.message,'start':message_to_ordereddict(start),'target':message_to_ordereddict(target),'actual':message_to_ordereddict(actual),'measured_delta_m':dp.tolist(),'position_error_m':error,'elapsed_s':time.monotonic()-began}
    (ROOT/'lift_result.json').write_text(json.dumps(doc,indent=2));print(json.dumps(doc,indent=2),flush=True)
    assert error<.002,'lift final position error >2 mm'
except BaseException:
    if active is not None and pending is not None and not pending.done():active.cancel_goal_async();rclpy.spin_until_future_complete(node,pending,timeout_sec=20)
    raise
finally:
    if rows:np.savetxt(ROOT/'lift_joint_states.csv',np.array(rows),delimiter=',',header='monotonic,'+','.join(names))
    node.destroy_node();rclpy.shutdown()
