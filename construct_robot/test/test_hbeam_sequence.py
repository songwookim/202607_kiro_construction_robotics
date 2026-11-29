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
    assert [hs.scan_pass(i) for i, stage in enumerate(hs.STAGES) if stage.kind == "scan"] == [1, 2, 1, 2]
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
    panel.motion_owner = None
    panel._saved_targets = None
    panel.status = _Var("")
    panel.use_corrected_targets = _Var(False)
    panel._fill_list = lambda current=None: None
    return panel


def _drain(panel):
    while panel.widget.calls:
        panel.widget.calls.pop(0)()


@pytest.mark.parametrize(("checked", "dynamic", "has_target"), [
    (False, False, True),
    (True, False, True),
    (True, False, False),
    (True, True, True),
])
def test_corrected_toggle_routes_weld_stage_and_requires_its_target(
        tmp_path, monkeypatch, checked, dynamic, has_target):
    from unittest.mock import Mock

    import construct_robot.gui.hbeam_sequence_panel as mod

    found = Mock() if has_target else Mock(side_effect=ValueError("3G P2 목표 계산이 필요합니다"))
    live = Mock()
    confirm = Mock(return_value=True)
    monkeypatch.setattr(mod.scan_weld, "load_saved_targets", found)
    monkeypatch.setattr(mod.scan_weld, "load_targets", live)
    monkeypatch.setattr(mod.messagebox, "askyesno", confirm)
    sensing = SimpleNamespace(command=None, arrival=None, files=SimpleNamespace(session=tmp_path),
                              _live_blocker=lambda _step: "")
    host = SimpleNamespace(root=object(), hbeam_mode="real", hbeam_sensing_panel=sensing,
                           fake_arc_enabled=_Var(True), log=Mock(), error=Mock(),
                           lock_hbeam_navigation=Mock(), _refresh_keyboard_fast_context=Mock())
    panel = _panel(host)
    panel._blocked = lambda: None
    panel._run_action = Mock()
    panel.use_corrected_targets.set(checked)
    stage = next(i for i, s in enumerate(hs.STAGES) if (s.kind, s.position, s.k) == ("weld", "3G", 2))
    panel.start(stage, only=True, scan_based=dynamic)
    if checked and not dynamic:
        found.assert_called_once_with("3G", 2)
    else:
        found.assert_not_called()
    if dynamic:
        live.assert_called_once_with(mod.HBeamFiles(tmp_path.resolve(), "web"), 2, for_weld=True)
    else:
        live.assert_not_called()
    if not has_target:
        assert not panel.active
        confirm.assert_not_called()
        panel._run_action.assert_not_called()
        assert "3G P2 목표 계산" in host.error.call_args.args[0]
        return
    assert panel.active and panel.scan_based is dynamic
    assert (panel._saved_targets is not None) == (checked and not dynamic)
    assert panel.plan == hs.plan(stage, stage)
    prompt = confirm.call_args.args[1]
    text = "저장된 스캔·터치 보정값" if dynamic else "Apply P1·P2에 저장된 보정 목표" if checked else "원래 P1·P2 교시값"
    assert text in prompt
    assert "왕복 스캔합니다" not in prompt
    panel._run_action.assert_called_once()


def test_saved_goal_checkbox_does_not_switch_the_scan_path_and_is_disabled_during_run():
    tk = pytest.importorskip("tkinter")
    from construct_robot.gui.hbeam_sequence_panel import HBeamSequencePanel

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    try:
        root.withdraw()
        panel = HBeamSequencePanel(SimpleNamespace(), root)
        first_scan = next(i for i, stage in enumerate(hs.STAGES) if stage.kind == "scan")
        panel.listbox.selection_set(first_scan)
        assert not panel.use_corrected_targets.get()
        assert "스캔 + 끝점 계산" in panel.listbox.get(first_scan)
        panel.corrected_check.invoke()
        assert panel.use_corrected_targets.get()
        assert "스캔 + 끝점 계산" in panel.listbox.get(first_scan)
        assert panel.listbox.curselection() == (first_scan,)
        panel.active = panel.scan_based = True
        panel._fill_list()
        assert panel.corrected_check.instate(("disabled",))
        assert panel.hongik_check.instate(("disabled",))
        panel.corrected_check.invoke()
        assert panel.use_corrected_targets.get()
        panel.active = False
        panel._fill_list()
        assert panel.corrected_check.instate(("!disabled",))
    finally:
        root.destroy()


def test_hongik_checkbox_routes_to_the_independent_geometry_runner():
    from unittest.mock import Mock

    development = Mock(sequence_panel=None)
    sensing = SimpleNamespace(command=None, development=development)
    host = SimpleNamespace(hbeam_mode="real", hbeam_sensing_panel=sensing, log=Mock(), error=Mock())
    panel = _panel(host)
    panel._blocked = lambda: None
    panel._run_action = Mock()
    panel.use_hongik_scan = _Var(True)

    panel.start(2, only=True)

    development.start.assert_called_once_with(2, only=True, sequence_panel=panel)
    panel._run_action.assert_not_called()
    development.sequence_panel = panel
    panel.confirm_scan()
    panel.abort("운전자 중단")
    development.confirm_scan.assert_called_once()
    development.stop.assert_called_once()


def test_p2_scan_preflight_can_use_the_p1_target_from_the_same_run(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import construct_robot.gui.hbeam_sequence_panel as mod

    inputs = Mock()
    monkeypatch.setattr(mod.scan_weld, "check_scan_inputs", inputs)
    monkeypatch.setattr(mod.HBeamFiles, "placement_matches_teach", lambda *_: True)
    files = mod.HBeamFiles(tmp_path, "top_flange")
    files.reference.parent.mkdir()
    files.reference.touch()
    sensing = SimpleNamespace(arrival=None, command=None, _live_blocker=lambda _: "", site_placement=None)
    panel = _panel(SimpleNamespace(hbeam_sensing_panel=sensing, hbeam_mode="real"))
    panel.scan_session = tmp_path
    root_scan, cap_scan = (i for i, stage in enumerate(hs.STAGES) if (stage.kind, stage.position) == ("scan", "1G"))

    panel._check_scan_stages(root_scan, cap_scan)
    assert [call.kwargs["require_saved_p1"] for call in inputs.call_args_list] == [False, False]
    inputs.reset_mock()
    panel._check_scan_stages(cap_scan, cap_scan)
    inputs.assert_called_once_with(files, 2, require_saved_p1=True)


def test_a_weld_stage_selects_the_task_applies_builds_and_executes(monkeypatch):
    import construct_robot.gui.hbeam_sequence_panel as mod
    monkeypatch.setattr(mod, "tcp_ik_ready", lambda host: True)
    log = []
    host = SimpleNamespace(welding_position="1G", sequence_stop_requested=False, sequence_running=False,
                           log=log.append, error=lambda text: log.append("ERROR " + text),
                           scan_cycle_traverse_enabled=_Var(True), sequence_steps=[],
                           sequence_model=SimpleNamespace(status=""))
    def apply(number, *, use_saved_targets):
        assert not use_saved_targets
        log.append(f"apply P{number}")
        return True

    host.hbeam_params_panels = {"3G": SimpleNamespace(apply_pass=apply)}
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


@pytest.mark.parametrize("dynamic", [False, True])
def test_corrected_weld_uses_bound_targets_and_keeps_builder_rows(tmp_path, monkeypatch, dynamic):
    import construct_robot.gui.hbeam_sequence_panel as mod
    from construct_robot.application.hbeam_sensing import hbeam_motion_owner
    monkeypatch.setattr(mod, "tcp_ik_ready", lambda host: True)
    target = (tmp_path / "pass.json", {"states": {"weld_start": {}}, "normal_world": [0., 1., 0.]})
    capture = tmp_path / "current.json"
    calls = []

    def read(files, number, *, capture=None, for_weld=False):
        calls.append((files.joint, number, capture, for_weld))
        return target

    monkeypatch.setattr(mod.scan_weld, "load_targets", read)
    pose = {"weld_start": "measured by IK"}
    original = [{"type": "user row"}]
    host = SimpleNamespace(welding_position="3G", sequence_stop_requested=False, sequence_running=False,
                           sequence_steps=original, sequence_model=SimpleNamespace(status=""),
                           taught_robot_poses=pose, scan_cycle_traverse_enabled=_Var(True), fake_arc_enabled=_Var(True),
                           log=lambda _: None, error=pytest.fail, lock_hbeam_navigation=lambda _: None,
                           _refresh_keyboard_fast_context=lambda: None)

    def apply(number, *, corrected_poses):
        assert number == 1 and corrected_poses["source"] == target[0]
        assert corrected_poses["states"] == target[1]["states"]
        return True

    host.hbeam_params_panels = {"3G": SimpleNamespace(apply_pass=apply)}

    def build(**opts):
        assert opts == dict(teaching_poses=pose, append=False, force_unsensed=True, hbeam_normal=[0., 1., 0.])
        return [{"type": "digital_weld"}]

    host.build_sensed_weld_sequence = build

    def execute(all_steps, execute_requested, *, steps_override, confirmed):
        assert all_steps and execute_requested and confirmed and steps_override[0]["keep_moveit_collision_checking"]
        assert hbeam_motion_owner.get() is panel.motion_owner
        host.sequence_model.status = "complete"
        return True

    host.run_sequence = execute
    panel = _panel(host)
    panel.scan_based, panel._confirmed_fake_arc = dynamic, True
    panel.motion_owner = object()
    panel.scan_session = tmp_path
    panel._fresh_scans = {("3G", 1): capture}
    if not dynamic:
        panel._saved_targets = {("3G", 1): target}
    panel.plan, panel.active = hs.plan(22, 22), True
    panel._run_action()
    _drain(panel)
    assert calls == ([("web", 1, capture, True)] * 2 if dynamic else [])
    assert host.sequence_steps == original and panel.done == {22}


def test_failed_scan_in_scan_based_sequence_cannot_reach_weld():
    lines = []
    command = object()
    sensing = SimpleNamespace(command=command, status=_Var("끝점 추정 실패"))
    host = SimpleNamespace(sequence_stop_requested=False, hbeam_sensing_panel=sensing,
                           log=lines.append, error=lambda msg: lines.append("ERROR " + msg),
                           lock_hbeam_navigation=lambda _: None, _refresh_keyboard_fast_context=lambda: None)
    panel = _panel(host)
    panel.scan_based = True
    panel.plan, panel.active = hs.plan(2, 5), True
    panel._wait_sensing(sensing, "1G 스캔", "스캔 중")
    sensing.command = None
    sensing.last_finished = {"command": command, "rc": 2}
    _drain(panel)
    assert not panel.active and panel.index == 0 and "끝점 추정 실패" in lines[-1]


@pytest.mark.parametrize("hongik", [False, True])
def test_sequence_records_a_scan_without_replacing_its_saved_targets(hongik, monkeypatch, tmp_path):
    from unittest.mock import Mock

    import construct_robot.gui.hbeam_sequence_panel as mod

    scan = Mock()
    estimate = Mock()
    invalidate = Mock()
    monkeypatch.setattr(mod.scan_weld, "invalidate_target", invalidate)
    sensing = SimpleNamespace(command=None, files=mod.HBeamFiles(tmp_path, "top_flange"),
                              joint=_Var(), _change_scan_selection=Mock(), _scan=scan,
                              result=tmp_path / "fresh.json", run_name=_Var("fresh"), _estimate=estimate)
    panel = _panel(SimpleNamespace(hbeam_mode="real", hbeam_sensing_panel=sensing))
    panel.scan_based = False
    panel.use_hongik_scan = _Var(hongik)
    saved = {("1G", 1): object()}
    panel._saved_targets = saved
    panel._end_capture_scan, panel._end_capture_estimate = Mock(), Mock()
    panel._wait_sensing = Mock()
    stage = hs.STAGES[2]

    panel._do_scan(stage)
    panel._do_estimate(stage)
    assert panel._saved_targets is saved
    invalidate.assert_not_called()
    if hongik:
        scan.assert_called_once_with(True)
        estimate.assert_called_once_with()
        panel._end_capture_scan.assert_not_called()
    else:
        scan.assert_not_called()
        estimate.assert_not_called()
        panel._end_capture_scan.assert_called_once_with(stage)
        panel._end_capture_estimate.assert_called_once_with(stage)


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
    panel.motion_owner = None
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


@pytest.mark.parametrize("scan_based", [False, True])
def test_a_blend_that_cannot_be_used_moves_the_postures_one_by_one(scan_based):
    from construct_robot.application.hbeam_sensing import hbeam_motion_owner
    from construct_robot.gui.hbeam_sensing_panel import HBeamSensingPanel

    names = tuple(f"right_manipulator_joint{i}" for i in range(1, 7))
    single = []
    host = SimpleNamespace(sequence_stop_requested=False, log=lambda t: None, error=pytest.fail,
                           lock_hbeam_navigation=lambda _: None, _refresh_keyboard_fast_context=lambda: None)
    panel = _panel(host)
    host.hbeam_sequence_panel = panel
    sensing = HBeamSensingPanel.__new__(HBeamSensingPanel)
    sensing.gui, sensing.step, sensing.posture_busy = host, None, False
    panel.scan_based = scan_based
    panel.motion_owner = object() if scan_based else None

    def send(step, _execute):
        assert not sensing.blocks_motion(hbeam_motion_owner.get())
        single.append(step)
        return True, "ok"

    def blend(*_args):
        assert not sensing.blocks_motion(hbeam_motion_owner.get())
        return None, "collision"

    host.node = SimpleNamespace(run_blended_joint_path=blend, run_sequence_named_pose=send)
    panel.plan, panel.index, panel.active = [(0, "move"), (1, "move")], 0, True
    assert sensing.jog_blocked == scan_based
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


def test_double_speed_rows_are_faster_except_the_touch_rows():
    """Operator 2026-11-27: '2배속' for FAKE ARC motion tests - moves and weld travel x2, touch rows unchanged."""
    rows = [{"type": "named_pose", "velocity_scale": .33, "weld_scenario_id": "w", "weld_scenario_stage": "weld_wait"},
            {"type": "named_pose", "velocity_scale": .33, "touch_guard": True, "weld_scenario_id": "w"},
            {"type": "motion", "velocity_scale": .33, "tcp_speed_m_s": .002, "touch_guard": True,
             "weld_scenario_stage": "start_contact", "weld_scenario_id": "w"},
            {"type": "motion", "velocity_scale": .6, "tcp_speed_m_s": .00325, "weld_tcp_speed_mm_s": 3.25,
             "weld_scenario_stage": "weld_motion", "weld_scenario_id": "w"},
            {"type": "digital_weld", "command": "on", "duration": 0.5},
            {"type": "named_pose", "velocity_scale": .33, "pose_label": "Cleaner start"}]
    out = hs.faster_rows(rows)
    assert [r.get("velocity_scale") for r in out] == [.5, .33, .33, 1.0, None, .5]     # joint moves at most 50 %
    assert hs.faster_joint_scale(.2) == pytest.approx(.4) and hs.faster_joint_scale(.6) == .6
    assert out[2]["tcp_speed_m_s"] == .002 and out[3]["tcp_speed_m_s"] == pytest.approx(.0065)
    assert out[3]["weld_tcp_speed_mm_s"] == 3.25 and out[4]["duration"] == .5     # recipe value / timings kept
    assert all(r["fake_arc_speed_factor"] == 2.0 for r in out) and "fake_arc_speed_factor" not in rows[0]
    with pytest.raises(ValueError):
        hs.faster_rows(rows, .5)


@pytest.mark.parametrize("fake", [True, False])
def test_double_speed_weld_stage_runs_only_with_fake_arc(monkeypatch, fake):
    import construct_robot.gui.hbeam_sequence_panel as mod
    monkeypatch.setattr(mod, "tcp_ik_ready", lambda host: True)
    log = []
    host = SimpleNamespace(welding_position="3G", sequence_stop_requested=False, sequence_running=False,
                           log=log.append, error=lambda text: log.append("ERROR " + text),
                           scan_cycle_traverse_enabled=_Var(True), sequence_steps=[], fake_arc_enabled=_Var(fake),
                           sequence_model=SimpleNamespace(status=""), velocity_percent=_Var(33.0))
    host.hbeam_params_panels = {"3G": SimpleNamespace(apply_pass=lambda number, **kw: True)}
    host.build_sensed_weld_sequence = lambda: setattr(host, "sequence_steps", [
        {"type": "motion", "velocity_scale": .33, "tcp_speed_m_s": .00325, "weld_scenario_id": "w",
         "weld_scenario_stage": "weld_motion"}, {"type": "digital_weld"}])
    executed = []
    host.run_sequence = lambda *a, **k: (executed.append(list(host.sequence_steps)),
                                         setattr(host.sequence_model, "status", "complete"))
    panel = _panel(host)
    panel._select_task = lambda position: None
    panel._speed_factor = 2.0
    assert panel._scale() == pytest.approx(.5)          # 09:20: 67 % joint moves broke the 0.15 rad path tolerance
    panel.plan, panel.active = hs.plan(22, 22), True
    panel._run_action()
    _drain(panel)
    if fake:
        assert executed and executed[0][0]["tcp_speed_m_s"] == pytest.approx(.0065)
        assert executed[0][0]["velocity_scale"] == pytest.approx(.66)
    else:
        assert not executed and not panel.active
        assert any("FAKE ARC" in line for line in log if line.startswith("ERROR"))
