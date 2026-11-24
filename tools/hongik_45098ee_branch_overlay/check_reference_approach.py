import dataclasses,json
from pathlib import Path
import numpy as np
import pytest
from hongik_scan_ros.pose_fk import FkPoseModel
from scan_l0.move_plan import MoveContext,move_to
from scan_l0.reference_approach import move_via_reference

@pytest.fixture
def context():
    root=Path('/home/irs/Downloads/hongik_approach_45098ee_20261106')
    snapshot=sorted(root.glob('approach_*'))[-1]
    d=json.loads((snapshot/'context.json').read_text())
    model=FkPoseModel((snapshot/'robot.urdf').read_text(),'robot_base_link','hongik_flange','offline snapshot')
    calls=[]
    def check(goal, W, label):
        calls.append((np.asarray(goal),None if W is None else np.asarray(W),label))
        return {'ok':True,'plan':{}}
    kw={k:v for k,v in d.items() if k not in ['joint_names','candidates']}
    return MoveContext(chain=model.chain,check=check,plan_text=lambda _: 'offline geometry only',**kw),d['candidates'],calls


def test_recorded_direct_failure_can_use_taught_reference_with_same_rules(context):
    ctx,goals,calls=context
    before=np.asarray(ctx.q_now).copy()
    direct=move_to(goals,ctx)
    assert not direct.ok and 'joint4' in direct.reason
    result=move_via_reference(goals,ctx)
    assert result.ok
    assert len(calls)==3
    for _,path,_ in calls:
        assert path is not None
        np.testing.assert_array_equal(path[0],before)
    assert calls[-1][1] is not None
    np.testing.assert_array_equal(result.W,calls[-1][1])
    assert any(np.allclose(q,ctx.ref['q_ref'],atol=1e-9,rtol=0) for q in result.W)
    np.testing.assert_array_equal(result.W[0],before)
    np.testing.assert_array_equal(ctx.q_now,before)
    np.testing.assert_allclose(result.W[-1],result.q_goal)
    assert result.branch_from==result.branch_to==ctx.ref['key']


def test_combined_backend_refusal_is_not_overridden(context):
    ctx,goals,calls=context
    def check(goal,W,label):
        if label.startswith('via taught'):return {'ok':False,'reason':'wire near obstacle'}
        return ctx.check(goal,W,label)
    result=move_via_reference(goals,dataclasses.replace(ctx,check=check))
    assert not result.ok and 'wire near obstacle' in result.reason


def test_first_leg_backend_refusal_stops_planning(context):
    ctx,goals,_=context
    result=move_via_reference(goals,dataclasses.replace(ctx,check=lambda *args:{'ok':False,'reason':'left-arm collision'}))
    assert not result.ok and 'current -> i' in result.reason and 'left-arm collision' in result.reason


def test_already_at_reference_does_not_loop(context):
    ctx,goals,_=context
    result=move_via_reference(goals,dataclasses.replace(ctx,q_now=ctx.ref['q_ref']))
    assert not result.ok and 'already at' in result.reason
