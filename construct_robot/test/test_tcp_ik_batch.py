"""IK readiness includes the UI's actual application/save, not just solver return."""
from types import SimpleNamespace

import pytest

from construct_robot.application import tcp_ik_batch as batch
from construct_robot.nodes.weld_runtime_node import WeldGuiNode


class InlineThread:
    def __init__(self, target, daemon):
        self.target = target

    def start(self):
        self.target()


def test_batch_waits_for_all_ui_updates_and_propagates_save_failure(monkeypatch):
    monkeypatch.setattr(batch.threading, "Thread", InlineThread)
    queue = []
    host = SimpleNamespace(welding_position="3G", post=lambda fn, *args: queue.append((fn, args)))
    applied = []

    def resolve(targets, task_position, on_finished):
        for target in targets:
            host.post(applied.append, target[4])
        host.post(on_finished, True)

    host.node = SimpleNamespace(resolve_tcp_joint_states=resolve)
    targets = [("start", "right_manipulator", None, (), "weld_start"),
               ("start", "right_manipulator", None, (), "weld_wait")]
    batch.start_tcp_ik_batch(host, targets, "3G", on_applied=lambda: applied.append("reference"))
    assert not batch.tcp_ik_ready(host)
    with pytest.raises(RuntimeError, match="still applying"):
        batch.start_tcp_ik_batch(host, targets, "3G")
    for _ in range(2):
        fn, args = queue.pop(0)
        fn(*args)
        assert not batch.tcp_ik_ready(host)
    fn, args = queue.pop(0)
    fn(*args)
    assert applied == ["weld_start", "weld_wait", "reference"] and batch.tcp_ik_ready(host)

    batch.start_tcp_ik_batch(host, targets, "3G", on_applied=lambda: applied.append("reference on failure"))
    batch.mark_tcp_ik_failed(host, "weld_wait", "YAML save failed")
    for fn, args in queue:
        fn(*args)
    with pytest.raises(RuntimeError, match="YAML save failed"):
        batch.tcp_ik_ready(host)
    assert "reference on failure" not in applied


def test_solver_completion_is_queued_after_pose_updates_and_reports_failure():
    queue = []
    node = SimpleNamespace(ui=SimpleNamespace(post=lambda fn, *args: queue.append((fn, args))))

    def resolve(group, pose, names, endpoint, name, seed, task_position):
        queue.append(("applied", name))
        return name != "weld_wait"

    node.resolve_tcp_joint_state = resolve
    targets = [("start", "right_manipulator", None, (), name) for name in ("weld_start", "weld_wait")]
    WeldGuiNode.resolve_tcp_joint_states(node, targets, task_position="3G", on_finished="done")
    assert queue == [("applied", "weld_start"), ("applied", "weld_wait"), ("done", (False,))]
