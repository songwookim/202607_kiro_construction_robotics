"""One operator-authorized PrecisionSensing goal, with status monitoring and cancel.

No calibration, contact, welder, direct controller or robot vendor calls.
"""
import json,time,hashlib
from pathlib import Path
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool
from std_srvs.srv import Trigger
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import JointState
from unique_identifier_msgs.msg import UUID
from welding_interfaces.action import PrecisionSensing
from rbpodo_msgs.msg import SystemState
from rosidl_runtime_py.convert import message_to_ordereddict
from hongik_scan_ros.kiro_teach import load_teach_file,teach_goal_id

ROOT=Path('/home/irs/Downloads/hongik_run_b1d13be_184mm_retry_20261106')
PREFIX=Path('/home/irs/hongik_fine_sensing_b1d13be')
assert json.loads(Path('/home/irs/Downloads/hongik_run_b1d13be_184mm_retry_20261106/dry_run_result.json').read_text())['status']=='DRY_RUN'
teach=load_teach_file(PREFIX/'kiro_teach_scan184.yaml')
assert teach['sha256']==json.loads((PREFIX/'copied_field_inputs.json').read_text())['kiro_teach_scan184.yaml']['sha256']
rclpy.init();node=rclpy.create_node('kiro_authorized_sensing_client');rows=[];state={};handle=None;result_future=None;stop_reason=None
names=[f'right_manipulator_joint{i}' for i in range(1,7)]
def joints(msg):
    m=dict(zip(msg.name,msg.position))
    if not all(j in m for j in names):return
    state['joints_at']=time.monotonic();rows.append([state['joints_at'],msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9]+[m[j] for j in names])
node.create_subscription(JointState,'/joint_states',joints,qos_profile_sensor_data)
node.create_subscription(Bool,'/touch/contact',lambda m:state.update(touch=bool(m.data),touch_at=time.monotonic()),qos_profile_sensor_data)
status=node.create_client(Trigger,'/hongik_fine_sensing/hongik_auto_teach_server/status')
assert status.wait_for_service(timeout_sec=10)
f=status.call_async(Trigger.Request());rclpy.spin_until_future_complete(node,f,timeout_sec=10)
r=f.result();assert r and r.success and 'running=False' in r.message and 'ready=True' in r.message,r
node.create_subscription(SystemState,'/right_rbpodo_hardware/system_state',lambda m:state.update(rb=message_to_ordereddict(m),rb_at=time.monotonic()),10)
stop_pub=node.create_publisher(Bool,'/hongik_fine_sensing/estop_request',10)
params=node.create_client(GetParameters,'/hongik_fine_sensing/hongik_precision_sensing_server/get_parameters')
assert params.wait_for_service(timeout_sec=10)
f=params.call_async(GetParameters.Request(names=['teach_file']));rclpy.spin_until_future_complete(node,f,timeout_sec=10)
assert Path(f.result().values[0].string_value).resolve()==Path(teach['path']).resolve(),'server teach_file differs'
client=ActionClient(node,PrecisionSensing,'/hongik_fine_sensing/precision_sensing')
assert client.wait_for_server(timeout_sec=10)
end=time.monotonic()+10
while time.monotonic()<end:
    rclpy.spin_once(node,timeout_sec=.05)
    if len(rows)>100 and 'rb' in state and 'touch' in state:break

def problem():
    now=time.monotonic()
    if now-state.get('joints_at',0)>.5:return 'joint feedback stale'
    if now-state.get('rb_at',0)>.5:return 'robot hardware feedback stale'
    if state.get('touch') is not False:return 'touch active or missing'
    rb=state['rb']
    for key in ['is_freedrive_mode','op_stat_collision_occur','op_stat_self_collision','op_stat_soft_estop_occur','op_stat_ems_flag','op_stat_sos_flag','init_error']:
        if rb.get(key):return 'hardware status: '+key
    if any(rb.get('digital_out',[])) or any(rb.get('tfb_digital_out',[])):return 'robot digital output active'
    return None
assert len(rows)>30 and not problem(),problem()
recent=np.asarray([r for r in rows if r[0]>time.monotonic()-1])
assert np.max(np.ptp(recent[:,2:],axis=0))<.001,'robot not stationary'
goal=PrecisionSensing.Goal();goal.welding_position=teach['welding_position']
for name,xyz in [('pose_a',teach['pose_a_m']),('pose_b',teach['pose_b_m'])]:
    pose=getattr(goal,name)
    for axis,v in zip('xyz',xyz):setattr(pose.position,axis,float(v))
    pose.orientation.w=1.
last_report=[0.]
def feedback(msg):
    elapsed=float(msg.feedback.elapsed_time)
    if elapsed-last_report[0]>=10:
        last_report[0]=elapsed;print(f'FEEDBACK: elapsed {elapsed:.0f} s',flush=True)
started=time.monotonic()
try:
    f=client.send_goal_async(goal,feedback_callback=feedback,goal_uuid=UUID(uuid=list(teach_goal_id(teach['sha256']))))
    rclpy.spin_until_future_complete(node,f,timeout_sec=15);handle=f.result();assert handle and handle.accepted
    print('Accepted: scan only, no contact/calibration/arc.',flush=True)
    result_future=handle.get_result_async()
    while not result_future.done():
        rclpy.spin_once(node,timeout_sec=.05)
        why=problem()
        if why or time.monotonic()-started>600:
            stop_reason=why or 'overall 600 s timeout'
            print('STOP requested:',stop_reason,flush=True)
            stop_pub.publish(Bool(data=True));handle.cancel_goal_async()
            rclpy.spin_until_future_complete(node,result_future,timeout_sec=30)
            break
    result=result_future.result() if result_future.done() else None
    doc={'elapsed_s':time.monotonic()-started,'stop_reason':stop_reason,'teach_sha256':teach['sha256'],'runtime_bundle':'b1d13be04a079f733ca4bc0542c6c23f5167878b','status':None if result is None else result.status,'result':None if result is None else message_to_ordereddict(result.result)}
    (ROOT/'sensing_result.json').write_text(json.dumps(doc,indent=2))
    print(json.dumps(doc,indent=2),flush=True)
except BaseException:
    if handle is not None and result_future is not None and not result_future.done():
        stop_pub.publish(Bool(data=True));handle.cancel_goal_async()
        rclpy.spin_until_future_complete(node,result_future,timeout_sec=30)
    raise
finally:
    if rows:np.savetxt(ROOT/'sensing_joint_states.csv',np.asarray(rows),delimiter=',',header='receive_monotonic,ros_stamp,'+','.join(names))
    (ROOT/'final_monitor_state.json').write_text(json.dumps(state,indent=2))
    node.destroy_node();rclpy.shutdown()
