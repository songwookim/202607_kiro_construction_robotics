"""Welding sequences run without MoveIt collision checking, the original matrix restored after (operator 2026-11-23)."""

import pytest
from moveit_msgs.msg import AllowedCollisionEntry, AllowedCollisionMatrix

from construct_robot.application import welding_collisions as wc

NAMES = ["hongik_hbeam_link", "hongik_torch_body_link", "right_manipulator_link4"]


def _acm():
    acm = AllowedCollisionMatrix()
    acm.entry_names = list(NAMES)
    acm.entry_values = [AllowedCollisionEntry(enabled=[i == j for j in range(3)]) for i in range(3)]
    return acm


class Node:
    def __init__(self, fail_apply=False):
        self.acm, self.applied, self.fail_apply = _acm(), [], fail_apply

    def read_allowed_collision_matrix(self):
        return self.acm

    def apply_allowed_collision_matrix(self, acm):
        if self.fail_apply:
            raise RuntimeError("refused")
        self.acm = acm
        self.applied.append(acm)


class Host:
    def __init__(self, node):
        self.node, self.lines = node, []
        self.log = lambda text: self.lines.append(text)
        self.error = lambda text: self.lines.append("ERROR " + text)

    def post(self, fn, *args):
        fn(*args)


@pytest.fixture(autouse=True)
def _backup(tmp_path, monkeypatch):
    monkeypatch.setenv("CONSTRUCT_WELDING_ACM_BACKUP", str(tmp_path / "acm.json"))
    wc._ACTIVE.update(count=0, base=None)


WELD = [{"type": "named_pose"}, {"type": "motion", "weld_scenario_id": "w1"}]


def _all_allowed(acm):
    return all(all(e.enabled) for e in acm.entry_values) and all(acm.default_entry_values)


def test_a_welding_run_allows_everything_and_puts_the_original_back():
    node = Node()
    host = Host(node)
    token = wc.collisions_off(host, WELD)
    assert _all_allowed(node.acm) and set(node.acm.default_entry_names) == set(NAMES)
    assert wc.backup_path().is_file()
    wc.restore(host, token)
    assert node.acm.entry_values[0].enabled == [True, False, False] and not node.acm.default_entry_values
    assert not wc.backup_path().exists()


def test_other_sequences_keep_collision_checking():
    node = Node()
    assert wc.collisions_off(Host(node), [{"type": "named_pose"}, {"type": "motion"}]) is None
    assert node.applied == []


def test_flat_pass_weld_keeps_the_configured_collision_matrix():
    node = Node()
    steps = [dict(step) for step in WELD]
    steps[0]["keep_moveit_collision_checking"] = True
    assert wc.is_welding_sequence(steps)
    assert wc.collisions_off(Host(node), steps) is None
    assert node.applied == [] and not wc.backup_path().exists()


def test_overlapping_runs_restore_once_at_the_end():
    node = Node()
    host = Host(node)
    first, second = wc.collisions_off(host, WELD), wc.collisions_off(host, WELD)
    wc.restore(host, first)
    assert _all_allowed(node.acm)                       # the second run is still welding
    wc.restore(host, second)
    assert not _all_allowed(node.acm) and len(node.applied) == 2


def test_a_run_the_gui_never_finished_is_restored_at_the_next_run():
    node = Node()
    host = Host(node)
    wc.collisions_off(host, WELD)                       # GUI dies: no restore
    wc._ACTIVE.update(count=0, base=None)               # a new GUI process
    assert wc.restore_stale(host)
    assert not _all_allowed(node.acm) and not wc.backup_path().exists()


def test_a_refused_switch_off_keeps_the_checks_and_the_run_goes_on():
    host = Host(Node(fail_apply=True))
    assert wc.collisions_off(host, WELD) is None
    assert not wc.backup_path().exists() and any("끄기 실패" in line for line in host.lines)


def test_the_sequence_worker_restores_even_when_the_run_raises():
    from construct_robot.application.sequence_executor import SequenceExecutor
    node = Node()
    host = Host(node)
    executor = SequenceExecutor.__new__(SequenceExecutor)
    executor.host = host
    seen = []

    def body(steps, indices, execute):
        seen.append(_all_allowed(node.acm))
        raise RuntimeError("boom")

    executor._run_worker = body
    with pytest.raises(RuntimeError):
        executor.run_worker(WELD, [0, 1], True)
    assert seen == [True] and not _all_allowed(node.acm)
