import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import yaml
from hongik_scan_ros.pose_fk import FkPoseModel
from scan_l0.scan_back_forth import ScanBackForth
from scan_l0.arm_configuration import arm_branch, reference_branch
from scan_l0.acquisition import rank_reach_candidates

@pytest.fixture
def fixture():
    root=Path('/home/irs/hongik_fine_sensing_45098ee')
    model=FkPoseModel(Path('/home/irs/Downloads/hongik_run_45098ee_20261106/robot.urdf').read_text(),'robot_base_link','hongik_flange','offline test snapshot')
    chain=model.chain
    ref=yaml.safe_load((root/'cell_reference_posture.yaml').read_text())
    q=np.array([dict(zip(ref['joint_names'],ref['joints_rad']))[name] for name in chain.joint_names])
    rows=SimpleNamespace(cell_reference=lambda:(q,{'file':str(root/'cell_reference_posture.yaml')}))
    platform=SimpleNamespace(chain=lambda:chain,backend=None,tool_pose_rows=lambda _:rows)
    host=object.__new__(ScanBackForth)
    host.rs=platform;host.optical_owner=None;host.arm_configuration=None
    good=dict(ok=True,names=list(chain.joint_names),q=q.copy(),dist_rad=10.0)
    bad=dict(ok=True,names=list(chain.joint_names),q=np.radians([289.4,143.2,-77.9,180.1,-113.2,89.0]),dist_rad=1.0)
    assert arm_branch(chain,good['names'],good['q'])==reference_branch(platform)['key']
    assert arm_branch(chain,bad['names'],bad['q'])!=reference_branch(platform)['key']
    return host,good,bad,rows


def apply(host,cands):
    host._arm_filter(cands,('w2neg','w2pos','w2neg_elbow_down','w2pos_elbow_down'),'nominal')


def test_cheaper_wrong_branch_does_not_hide_valid_candidate(fixture):
    host,good,bad,_=fixture
    before=good['q'].copy()
    apply(host,[bad,good])
    assert not bad['ok'] and 'branch change is never planned' in bad['reason']
    assert good['ok']
    assert rank_reach_candidates([bad,good])==[good]
    np.testing.assert_array_equal(good['q'],before)


def test_prior_safety_rejection_is_preserved(fixture):
    host,good,_,_=fixture
    good.update(ok=False,reason='clearance or cable constraint')
    apply(host,[good])
    assert good['reason']=='clearance or cable constraint' and not good['ok']


def test_missing_reference_refuses_candidates(fixture):
    host,good,_,rows=fixture
    def unavailable():raise ValueError('reference posture missing')
    rows.cell_reference=unavailable
    apply(host,[good])
    assert not good['ok'] and 'reference posture missing' in good['reason']


def test_unknown_joint_mapping_refuses_candidate(fixture):
    host,good,_,_=fixture
    good['names']=['unknown']*6
    apply(host,[good])
    assert not good['ok']
