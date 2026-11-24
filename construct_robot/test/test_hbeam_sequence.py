"""H-beam sequence: 1G P1/P2 then 3G P1/P2 (operator 2026-11-23)."""

from types import SimpleNamespace

import pytest
import yaml

from construct_robot.application import hbeam_sequence as hs
from construct_robot.application import scan_cycle_params as scp


def test_the_stages_follow_the_operator_order():
    """2026-11-24: 3G ref -> 1G ref -> scan -> ref -> init -> weld -> init -> ref -> cut ...; the 3G cut goes via
    3G/1G ref; every scan returns to its reference before the Initial pose."""
    r1, r3 = ("to_ref", "1G", 0), ("to_ref", "3G", 0)

    def weld(p, k):
        return [("scan", p, 0), ("to_ref", p, 0), ("init", p, 0), ("weld", p, k), ("init", p, 0), ("to_ref", p, 0)]
    assert [(s.kind, s.position, s.k) for s in hs.STAGES] == [
        r3, r1, *weld("1G", 1), ("cut", "1G", 0), r1, *weld("1G", 2), ("cut", "1G", 0), r1,
        r3, *weld("3G", 1), r1, ("cut", "3G", 0), r1, r3, *weld("3G", 2), r1, ("cut", "3G", 0), r1, r3]
    steps = hs.plan(4, 5)
    assert steps == [(4, "select"), (4, "init"), (5, "select"), (5, "apply"), (5, "build"), (5, "execute")]
    assert hs.plan(8, 8) == [(8, "select"), (8, "build_cut"), (8, "execute")]
    assert hs.plan(0, 0) == [(0, "move")]
    with pytest.raises(ValueError):
        hs.plan(5, 2)
    plan = hs.plan(2, 5)                                  # scan, ref, init, weld
    after_scan = plan.index((3, "move"))
    assert hs.motion_run(plan, after_scan, "1G") == [after_scan, after_scan + 1, after_scan + 2]   # ref + init
    assert hs.motion_run(plan, after_scan, "3G") == [after_scan]          # init's task not selected: not joined


def test_the_init_move_goes_to_the_taught_initial_pose_at_the_robots_wrist_branch():
    import math
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    taught = ("right_manipulator", names, (5.34, 1.15, 1.07, 5.77, 0.56, -0.61), None)
    step = hs.init_move_step(taught, 0.3)
    assert step["positions"] == taught[2] and step["use_joint_planning"] and not step["touch_guard"]
    assert step["pose_name"] != "robot_start" and step["velocity_scale"] == 0.3
    robot = dict(zip(names, (5.0, 0.6, 1.8, -0.6, -0.26, 0.1)))      # J4 one turn under, J6 near
    q = hs.init_move_step(taught, 0.3, robot)["positions"]
    assert q[3] == pytest.approx(5.77 - 2 * math.pi) and q[:3] == taught[2][:3] and q[5] == -0.61
    robot["right_manipulator_joint1"] = -1.0                          # J1 5.34 - 2 pi = -0.94: within the limits
    assert hs.init_move_step(taught, 0.3, robot)["positions"][0] == pytest.approx(5.34 - 2 * math.pi)
    robot["right_manipulator_joint4"] = 12.0                          # would pass +360 deg: kept
    assert hs.init_move_step(taught, 0.3, robot)["positions"][3] == 5.77
    robot["right_manipulator_joint4"] = math.radians(-354.7)          # two turns away: one turn, within the limits
    assert hs.init_move_step(taught, 0.3, robot)["positions"][3] == pytest.approx(5.77 - 2 * math.pi)
    with pytest.raises(ValueError):
        hs.init_move_step(None, 0.3)


def test_hbeam_tables_save_only_their_passes(tmp_path):
    path = tmp_path / "hbeam_1g.yaml"
    scp.save_params(scp.default_params("1G"), path, "1G", passes=(1, 2))
    doc = yaml.safe_load(path.read_text())
    assert list(doc["passes"]) == [1, 2] and list(doc["arc"]["passes"]) == [1, 2]
    assert set(scp.load_params(path, "1G")["passes"]) == {1, 2, 3, 4}     # the hidden rows read as defaults


class _Widget:
    def __init__(self):
        self.calls = []

    def after(self, _ms, fn):
        self.calls.append(fn)
        return len(self.calls)

    def after_cancel(self, _id):
        pass


class _Var:
    def __init__(self, value=None):
        self.value = value

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


def _panel(host):
    from construct_robot.gui.hbeam_sequence_panel import HBeamSequencePanel
    panel = HBeamSequencePanel.__new__(HBeamSequencePanel)
    panel.host, panel.widget = host, _Widget()
    panel.plan, panel.index, panel.active, panel._after_id = [], 0, False, None
    panel._started, panel._command, panel._move_busy, panel.done = 0.0, None, False, set()
    panel._cut_from_start = None
    panel.status = _Var("")
    panel._fill_list = lambda current=None: None
    return panel


def _drain(panel):
    while panel.widget.calls:
        panel.widget.calls.pop(0)()


def test_a_weld_stage_selects_the_task_applies_builds_and_executes(monkeypatch):
    import construct_robot.gui.hbeam_sequence_panel as mod
    monkeypatch.setattr(mod, "tcp_ik_ready", lambda host: True)
    log = []
    host = SimpleNamespace(welding_position="1G", sequence_stop_requested=False, sequence_running=False,
                           log=log.append, error=lambda text: log.append("ERROR " + text),
                           scan_cycle_traverse_enabled=_Var(True), sequence_steps=[],
                           sequence_model=SimpleNamespace(status=""))
    host.hbeam_params_panels = {"3G": SimpleNamespace(apply_pass=lambda k: log.append(f"apply P{k}") or True)}
    host.build_sensed_weld_sequence = lambda: setattr(host, "sequence_steps", [{"type": "digital_weld"}])

    def run_sequence(run_all, execute, confirmed=False):
        log.append(f"execute confirmed={confirmed}")
        host.sequence_model.status = "complete"
    host.run_sequence = run_sequence
    panel = _panel(host)
    panel._select_task = lambda position: (log.append(f"select {position}"),
                                           setattr(host, "welding_position", position))
    panel.plan, panel.active = hs.plan(22, 22), True                   # 3G P1 weld
    panel._run_action()
    _drain(panel)
    assert [line for line in log if not line.startswith("H-BEAM")] == [
        "select 3G", "apply P1", "execute confirmed=True"]
    assert not panel.active and panel.done == {22}


def test_a_failed_execute_ends_the_run_without_going_on(monkeypatch):
    import construct_robot.gui.hbeam_sequence_panel as mod
    monkeypatch.setattr(mod, "tcp_ik_ready", lambda host: True)
    lines = []
    host = SimpleNamespace(welding_position="1G", sequence_stop_requested=False, sequence_running=False,
                           log=lines.append, error=lambda text: lines.append("ERROR " + text),
                           sequence_steps=[], sequence_model=SimpleNamespace(status=""),
                           build_torch_clean_sequence=lambda cut_only, panel=None: True)
    host.run_sequence = lambda *a, **k: setattr(host.sequence_model, "status", "failed: touch")
    panel = _panel(host)
    panel._select_task = lambda position: None
    panel.plan, panel.active = hs.plan(8, 10), True                     # cut, ref, then scan
    panel._run_action()
    _drain(panel)
    assert not panel.active and panel.plan[panel.index] == (8, "execute")
    assert any(line.startswith("ERROR") and "시퀀스 실패" in line for line in lines)


def test_plan_switches_keyboard_teaching_off_and_continues_after_the_handover():
    """2026-11-23: 'Disable Keyboard Teaching ... before planning' - but there is no disable button (a checkbox)."""
    from unittest.mock import Mock
    from construct_robot.gui.weld_action_gui import WeldActionGui
    lines = []
    host = SimpleNamespace(keyboard_velocity_switching=False, keyboard_velocity_arm="right", _after_keyboard_disabled=None,
                           keyboard_jog_enabled=_Var(True), keyboard_jog_enable_changed=Mock(),
                           log=lines.append, error=lambda text: lines.append("ERROR " + text))
    retry = Mock()
    assert WeldActionGui._keyboard_off_then(host, retry, "Plan") is True
    assert host.keyboard_jog_enabled.get() is False and host._after_keyboard_disabled is retry
    host.keyboard_jog_enable_changed.assert_called_once()
    host.keyboard_velocity_arm = None                                   # handed over: the button just runs
    assert WeldActionGui._keyboard_off_then(host, retry, "Plan") is False
    host.keyboard_velocity_switching = True                             # still switching: stop, no retry queued twice
    assert WeldActionGui._keyboard_off_then(host, retry, "Plan") is True and lines[-1].startswith("ERROR")


def test_the_hbeam_cleaner_tab_takes_the_cleaner_keys_and_the_sequence_cut():
    """2026-11-23: H-BEAM PARAMS > H-beam Cleaner (own teaching set): visible -> cleaner keys / Shift cut act on it;
    the H-beam sequence's wire cut builds from it."""
    from types import SimpleNamespace
    from construct_robot.gui.weld_action_gui import WeldActionGui
    from construct_robot.gui.torch_cleaner_panel import TEACHING_FOLDERS
    assert TEACHING_FOLDERS["HBEAM"] == "torch_cleaner_teaching_hbeam"
    hbeam, normal = object(), object()
    state = {"op": "params", "inner": "cleaner"}
    host = SimpleNamespace(hbeam_cleaner_panel=hbeam, torch_cleaner_panel=normal,
                           operator_notebook=SimpleNamespace(select=lambda: state["op"]),
                           hbeam_params_notebook=SimpleNamespace(select=lambda: state["inner"]),
                           _hbeam_params_operator_tab="params", hbeam_cleaner_tab="cleaner")
    host._hbeam_cleaner_tab_selected = lambda: WeldActionGui._hbeam_cleaner_tab_selected(host)
    assert WeldActionGui._visible_cleaner_panel(host) is hbeam
    state["inner"] = "3G"
    assert WeldActionGui._visible_cleaner_panel(host) is normal
    state.update(op="task", inner="cleaner")
    assert WeldActionGui._visible_cleaner_panel(host) is normal

    from construct_robot.gui.hbeam_sequence_panel import HBeamSequencePanel
    calls = []
    panel = HBeamSequencePanel.__new__(HBeamSequencePanel)
    panel.host = SimpleNamespace(sequence_steps=[1], hbeam_cleaner_panel=hbeam,
                                 build_torch_clean_sequence=lambda **kw: calls.append(kw) or True)
    panel._next = lambda: calls.append("next")
    panel._do_build_cut(None)
    assert calls == [{"cut_only": True, "panel": hbeam}, "next"]


def test_the_hbeam_cut_only_cleaner_goes_to_the_1g_reference_first(monkeypatch):
    """2026-11-24: H-beam cut-only cleaner = H-beam 1G scan reference posture -> '01. start' -> the cut."""
    from types import SimpleNamespace
    from construct_robot.application import hbeam_sense_poses as hsp
    from construct_robot.gui import torch_cleaner_panel as tcp
    names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
    monkeypatch.setattr(hsp, "load_scan_postures", lambda position: {"poses": {"reference": {"joint_state": {
        "names": names, "positions_rad": [0.1 * i for i in range(6)]}}}})
    cut = [{"type": "named_pose", "pose_label": "Cleaner start", "parallel_slot": 1, "torch_clean_scenario": True},
           {"type": "digital_output", "port": 7, "parallel_slot": 2, "torch_clean_scenario": True}]
    steps = tcp.with_hbeam_reference_first(cut, 40.0)
    assert [s.get("pose_label") for s in steps][:2] == ["Cleaner · H-beam 1G 기준 자세", "Cleaner start"]
    first = steps[0]
    assert first["pose_name"] == "hbeam_scan_1g_reference" and first["use_joint_planning"]
    assert first["positions"] == tuple(0.1 * i for i in range(6)) and first["torch_clean_scenario"]
    assert first["velocity_scale"] == 0.4 and [s["parallel_slot"] for s in steps] == [1, 2, 3]
    assert cut[0]["parallel_slot"] == 1                                    # the input is not changed

    panel = tcp.TorchCleanerPanel.__new__(tcp.TorchCleanerPanel)
    panel.position = "HBEAM"
    panel.gui = SimpleNamespace(velocity_percent=SimpleNamespace(get=lambda: 40.0))
    panel.refresh_teaching_index = lambda: None
    panel.load_pose = None
    panel.folder = SimpleNamespace(get=lambda: "/nonexistent")
    monkeypatch.setattr(tcp, "build_cleaner_sequence_steps", lambda *a: [dict(s) for s in cut])
    monkeypatch.setattr(tcp, "cleaner_cut_only_tokens", lambda tokens: tokens)
    monkeypatch.setattr(tcp.Path, "is_file", lambda self: True)
    panel.order = SimpleNamespace(get=lambda: "start, DO7:ON, DO7:OFF")
    assert tcp.TorchCleanerPanel.build_sequence_steps(panel, cut_only=True)[0]["pose_name"] == "hbeam_scan_1g_reference"
    assert tcp.TorchCleanerPanel.build_sequence_steps(panel, cut_only=False)[0]["pose_label"] == "Cleaner start"
    panel.position = "3G"
    assert tcp.TorchCleanerPanel.build_sequence_steps(panel, cut_only=True)[0]["pose_label"] == "Cleaner start"


def test_the_init_stage_moves_to_the_selected_tasks_initial_pose():
    import math
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    sent, log = [], []
    host = SimpleNamespace(welding_position="1G", sequence_stop_requested=False, log=log.append,
                           error=lambda text: log.append("ERROR " + text), velocity_percent=_Var(25.0),
                           taught_robot_poses={"robot_start": ("right_manipulator", names, (0.0,) * 3 + (5.0, 0.0, 0.0),
                                                               None)},
                           _measured_arm_q=lambda poses: {names[3]: -1.0},
                           node=SimpleNamespace(run_sequence_named_pose=lambda step, ex: sent.append((step, ex))
                                                or (True, "ok")))
    panel = _panel(host)
    panel._select_task = lambda position: log.append(f"select {position}")
    panel.plan, panel.active = hs.plan(14, 14), True                    # 1G init after P2
    panel._run_action()
    for _ in range(200):
        _drain(panel)
        if not panel.active:
            break
    assert panel.done == {14} and len(sent) == 1 and sent[0][1] is True
    assert sent[0][0]["positions"][3] == 5.0 - 2 * math.pi and sent[0][0]["velocity_scale"] == 0.25


def test_motions_in_a_row_run_as_one_blended_move_ending_at_the_cleaner_start():
    """2026-11-24 "구분동작 없이 interpolation": init -> 3G ref -> 1G ref -> cleaner '01. start' is one move."""
    assert hs.motion_run(hs.plan(23, 26), 1) == [1, 2, 3]                 # (23 select) 23 init, 24 ref, 25 ref
    assert hs.cut_after(hs.plan(23, 26), 4) == 26 and hs.cut_after(hs.plan(23, 26), 3) is None
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    blended, single, log = [], [], []
    host = SimpleNamespace(welding_position="3G", sequence_stop_requested=False, log=log.append,
                           error=lambda text: log.append("ERROR " + text), velocity_percent=_Var(30.0),
                           taught_robot_poses={"robot_start": ("right_manipulator", names, (0.1,) * 6, None)},
                           _measured_arm_q=lambda poses: None, sequence_steps=[],
                           node=SimpleNamespace(
                               run_blended_joint_path=lambda *a: blended.append(a) or (True, "ok"),
                               run_sequence_named_pose=lambda step, ex: single.append(step) or (True, "ok")))
    start_row = {"type": "named_pose", "pose_label": "Cleaner start", "planning_group": "right_manipulator",
                 "joint_names": names, "positions": (0.5,) * 6, "velocity_scale": 0.3, "parallel_slot": 2}
    cut_rows = [dict(start_row, pose_label="Cleaner · H-beam 1G 기준 자세", parallel_slot=1), start_row,
                {"type": "named_pose", "pose_label": "Cleaner clear1_1", "parallel_slot": 3},
                {"type": "digital_output", "port": 7, "parallel_slot": 4}]
    host.hbeam_cleaner_panel = SimpleNamespace(build_sequence_steps=lambda cut_only: [dict(r) for r in cut_rows])
    host.build_torch_clean_sequence = lambda cut_only, panel=None: setattr(host, "sequence_steps",
                                                                         [dict(r) for r in cut_rows]) or True
    host.run_sequence = lambda *a, **k: None
    panel = _panel(host)
    panel._select_task = lambda position: None
    panel.plan, panel.active = hs.plan(23, 26), True
    panel._run_action()
    for _ in range(200):
        _drain(panel)
        if panel.plan[panel.index] == (26, "execute"):
            break
    assert len(blended) == 1 and not single
    group, joint_names, targets, scale, _label = blended[0]
    assert group == "right_manipulator" and len(targets) == 4 and targets[-1] == (0.5,) * 6 and scale == 0.3
    assert {23, 24, 25} <= panel.done
    assert [r.get("pose_label") for r in host.sequence_steps] == ["Cleaner clear1_1", None]
    assert [r["parallel_slot"] for r in host.sequence_steps] == [1, 2]


def test_a_blend_that_cannot_be_used_moves_the_postures_one_by_one():
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    single = []
    host = SimpleNamespace(sequence_stop_requested=False, log=lambda t: None, error=lambda t: None,
                           node=SimpleNamespace(run_blended_joint_path=lambda *a: (None, "collision"),
                                                run_sequence_named_pose=lambda s, ex: single.append(s) or (True, "ok")))
    panel = _panel(host)
    panel.plan, panel.index, panel.active = [(0, "move"), (1, "move")], 0, True
    steps = [{"planning_group": "right_manipulator", "joint_names": names, "positions": (0.0,) * 6,
              "velocity_scale": 0.2, "pose_label": n} for n in ("a", "b")]
    panel._move_to(steps, "test", skip=1)
    for _ in range(200):
        _drain(panel)
        if not panel.active:
            break
    assert [s["pose_label"] for s in single] == ["a", "b"] and panel.done == {0, 1}


def test_the_sequence_scan_is_approved_without_waiting_for_run():
    """2026-11-24 "run승인은 따로 안기다려도 되도록": the sequence approves its own scan motions (switchable)."""
    log, approved = [], []
    command = object()
    sensing = SimpleNamespace(command=command, confirmation="service", status=_Var("전체 스캔 승인 대기"),
                              last_finished=None)

    def confirm():
        approved.append(1)
        sensing.confirmation = None
    sensing._confirm = confirm
    host = SimpleNamespace(sequence_stop_requested=False, log=log.append, error=log.append)
    panel = _panel(host)
    panel.active, panel.plan, panel.index = True, [(2, "scan")], 0
    panel._started = 0.0
    import time as _time
    panel._started = _time.monotonic()
    panel._wait_sensing(sensing, "1G 스캔", "스캔 중")
    panel.widget.calls.pop(0)()                     # one poll: approves
    assert approved == [1] and any("자동 승인" in line for line in log)
    panel.auto_scan_approval = _Var(False)          # switched off: waits for RUN
    sensing.confirmation = "service"
    panel.widget.calls.pop(0)()
    assert approved == [1] and "스캔 이동 승인 (RUN)" in panel.status.get()


def test_after_a_scan_the_reference_and_the_initial_pose_are_one_move():
    """2026-11-24 "모든 스캔 끝나면 스캔 기준 자세로 이동 후 init pose": scan -> ref -> init, no stop at the ref."""
    import math
    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    blended, log = [], []
    host = SimpleNamespace(welding_position="1G", sequence_stop_requested=False, log=log.append, error=log.append,
                           velocity_percent=_Var(30.0), _measured_arm_q=lambda poses: None,
                           taught_robot_poses={"robot_start": ("right_manipulator", names, (0.1,) * 6, None)},
                           node=SimpleNamespace(run_blended_joint_path=lambda *a: blended.append(a) or (True, "ok")))
    panel = _panel(host)
    panel._select_task = lambda position: None
    panel.plan, panel.active = hs.plan(3, 4), True                       # 1G ref after the scan, 1G init
    panel._run_action()
    for _ in range(200):
        _drain(panel)
        if not panel.active:
            break
    assert len(blended) == 1 and len(blended[0][2]) == 2 and blended[0][2][-1] == (0.1,) * 6
    assert panel.done == {3, 4}


def test_a_failed_scan_or_estimate_goes_on_but_a_stopped_one_ends_the_run():
    """2026-11-24 "에러 나와도 그냥 진행": 3G estimate 'no acquisition locates the design' must not end the run."""
    log = []
    host = SimpleNamespace(sequence_stop_requested=False, log=log.append, error=lambda t: log.append("ERROR " + t))
    panel = _panel(host)
    nexts = []
    panel._next = lambda: nexts.append(1)
    import time as _time
    for stopped, rc, expect_active in ((False, 1, True), (True, 1, False)):
        command = object()
        sensing = SimpleNamespace(command=command, confirmation=None, status=_Var("estimate 종료"),
                                  last_finished=None)
        panel.active, panel.plan, panel.index, panel._started = True, [(29, "estimate")], 0, _time.monotonic()
        panel._wait_sensing(sensing, "3G 끝점 계산", "계산 중")
        sensing.command = None
        sensing.last_finished = {"command": command, "stopped": stopped, "rc": rc}
        panel.widget.calls.pop(0)()
        assert panel.active is expect_active
    assert nexts == [1] and any("무시하고 다음 단계" in line for line in log)
    sensing = SimpleNamespace(command=None, status=_Var("busy"))       # never started: skipped, no abort
    panel.active = True
    panel._wait_sensing(sensing, "1G 스캔", "스캔 중")
    assert panel.active and nexts == [1, 1]
