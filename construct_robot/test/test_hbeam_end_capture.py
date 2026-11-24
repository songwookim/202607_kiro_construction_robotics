"""H-beam sequence scan without the Hongik server: laser at rest at the taught scan start / end, ends computed for
reference only (operator 2026-11-24): a recorded sweep start -> end."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from construct_robot.application import hbeam_end_capture as ec

NAMES = [f"right_manipulator_joint{i}" for i in range(1, 7)]


def write_scan(folder, a, b, frames=60, surface_z_mm=290.0, depth_mm=12.0, floor=True):
    """A recorded sweep: the groove bottom runs from a to b (World) over the frames; each profile is a flat surface at
    surface_z with a V groove depth_mm deeper at x = 3 mm, plus a far floor return."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    x = np.linspace(-60, 60, 241)
    z = surface_z_mm + np.clip(depth_mm - np.abs(x - 3.0), 0.0, None)
    points, index, Ts = [], [], []
    for i in range(frames):
        groove = np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * i / (frames - 1)
        T = np.eye(4)
        T[:3, 3] = groove - np.array([0.003, 0.0, (surface_z_mm + depth_mm) * 1e-3])
        local = np.c_[x, np.zeros_like(x), z] * 1e-3
        if floor:
            local = np.vstack([local, [[0.05, 0.0, 0.9]]])
        points.append((T @ np.c_[local, np.ones(len(local))].T).T[:, :3])
        index.append(np.full(len(local), i))
        Ts.append(T)
    np.savez_compressed(folder / "scan.npz", points_world_m=np.concatenate(points).astype(np.float32),
                        points_frame_index=np.concatenate(index).astype(np.int32), T_world_optical=np.array(Ts))
    return folder


def test_the_ends_are_the_deepest_returns_of_the_first_and_last_frames_not_a_far_floor(tmp_path):
    a, b = np.array([0.11, -2.005, 1.064]), np.array([0.118, -1.81, 1.071])
    ends = ec.groove_ends(write_scan(tmp_path / "s", a, b))
    length = np.linalg.norm(b - a)
    step = length / 59
    assert np.linalg.norm(np.asarray(ends["start"]["point_world_m"]) - a) < 1.5 * step
    assert np.linalg.norm(np.asarray(ends["end"]["point_world_m"]) - b) < 1.5 * step
    assert ends["start"]["spread_mm"] < 0.5
    with pytest.raises(ValueError, match="usable frames"):
        ec.groove_ends(write_scan(tmp_path / "few", a, b, frames=8))


def pose(x, y, z):
    from geometry_msgs.msg import Pose
    p = Pose()
    p.position.x, p.position.y, p.position.z = x, y, z
    p.orientation.w = 1.0
    return p


@pytest.mark.parametrize("position,end_tcp", [
    ("1G", (0.1, -1.8, 1.4)),
    ("3G", (0.1, -1.99, 1.6)),
])
def test_the_scan_sweeps_from_the_taught_start_to_the_taught_end_recording_and_the_estimate_is_not_applied(
        tmp_path, monkeypatch, position, end_tcp):
    monkeypatch.setattr(ec, "capture_root", lambda position, session=None: tmp_path / position)
    monkeypatch.setattr(ec, "load_scan_postures", lambda position: {"poses": {
        end: {"joint_state": {"names": NAMES, "positions_rad": [0.1 * k] * 6}} for k, end in enumerate(ec.ENDS, 1)}})
    start_tcp = (0.1, -2.0, 1.4)
    scan_delta = np.subtract(end_tcp, start_tcp)
    a = np.array([0.11, -2.005, 1.064])
    b = a + scan_delta
    events = []
    tcp = {(0.1,) * 6: pose(*start_tcp), (0.2,) * 6: pose(*end_tcp)}
    node = SimpleNamespace(
        _fk_pose_for_joints=lambda group, names, positions: tcp[tuple(round(v, 3) for v in positions)],
        run_sequence_named_pose=lambda step, wait: events.append(("joint", step["pose_name"])) or (True, "ok"),
        run_sequence_cartesian_motion=lambda step, wait: events.append(
            ("line", step["tcp_speed_m_s"], len(step["points"]))) or (True, "ok"))

    class Session:
        def __init__(self, sensor, meta):
            self.sensor, self.meta = sensor, meta

        def start(self):
            events.append(("laser on", self.meta["kind"]))

        def stop(self):
            events.append(("laser off",))
            folder = Path(self.sensor["out_root"]) / "x_scan"
            write_scan(folder, a, b)
            return {"status": "OK", "folder": str(folder), "stats": {"frames": 60}}

    capture = ec.capture_ends(node, position, {"ip": "s", "port": 1, "calib_file": "c"}, 0.3, Session,
                              sleep=lambda s: None)
    assert [e[0] for e in events] == ["joint", "laser on", "line", "laser off"]
    assert events[0][1] == f"hbeam_scan_{position.lower()}_start"
    assert events[2][1] == pytest.approx(ec.SCAN_SPEED_M_S)
    assert capture["length_mm"] == pytest.approx(np.linalg.norm(scan_delta) * 1e3)
    tips = {"weld_start": a + [0.0, 0.0, 0.002], "weld_end": b + [0.001, 0.0, 0.0]}
    doc, text = ec.estimate_ends(position, capture, tips=tips)
    assert doc["applied"] is False and "반영 안 함" in text
    assert doc["ends"]["start"]["nearest_taught"] == "weld_start" and doc["ends"]["end"]["nearest_taught"] == "weld_end"
    assert (Path(capture["folder"]) / "end_estimate.json").is_file()


def test_a_refused_move_or_stop_raises_before_recording(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "capture_root", lambda position, session=None: tmp_path / position)
    monkeypatch.setattr(ec, "load_scan_postures", lambda position: {"poses": {
        end: {"joint_state": {"names": NAMES, "positions_rad": [float(k)] * 6}} for k, end in enumerate(ec.ENDS)}})
    refused = SimpleNamespace(run_sequence_named_pose=lambda step, wait: (False, "MoveIt code -2"),
                              _fk_pose_for_joints=lambda group, names, positions: pose(0.1, -2.0 + 0.2 * positions[0], 1.4))
    with pytest.raises(RuntimeError, match="이동 실패"):
        ec.capture_ends(refused, "3G", {}, 0.3, None, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="STOP"):
        ec.capture_ends(refused, "3G", {}, 0.3, None, stop_requested=lambda: True, sleep=lambda s: None)


def test_the_sequence_scan_stage_uses_the_end_capture_and_a_failure_goes_on(monkeypatch):
    import construct_robot.gui.hbeam_sequence_panel as mod
    from test_hbeam_sequence import _Var, _drain, _panel
    assert mod.SCAN_WITH_HONGIK is False
    log = []
    host = SimpleNamespace(sequence_stop_requested=False, log=log.append, error=lambda t: log.append("ERROR " + t),
                           velocity_percent=_Var(30.0), post=lambda fn, *a: fn(*a),
                           node=SimpleNamespace(precision_sensing_test=SimpleNamespace(busy=False), scanner_live=None),
                           precision_sensing_test_panel=SimpleNamespace(_sensor=lambda: {"ip": "s", "calib_file": "c"}))
    calls = []
    monkeypatch.setattr(ec, "capture_ends", lambda node, position, sensor, scale, factory, **k: calls.append(
        (position, sensor["calib_file"], scale)) or {"folder": "/tmp/x", "position": position, "ends": {}})
    monkeypatch.setattr(ec, "estimate_ends", lambda position, capture: ({}, f"{position} 끝점 계산 (참고용, 반영 안 함)"))
    panel = _panel(host)
    panel._select_task = lambda position: None
    panel.plan, panel.active = [(2, "scan"), (2, "estimate"), (3, "move")], True
    panel._do_move = lambda stage: setattr(panel, "active", False)
    panel._run_action()
    for _ in range(50):
        _drain(panel)
        if not panel.active:
            break
    assert calls == [("1G", "c", 0.3)] and any("반영 안 함" in line for line in log)
    monkeypatch.setattr(ec, "capture_ends", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("MoveIt code -2")))
    panel.plan, panel.index, panel.active = [(2, "scan"), (2, "estimate"), (3, "move")], 0, True
    panel._run_action()
    for _ in range(50):
        _drain(panel)
        if not panel.active:
            break
    assert any("스캔 실패" in line and "무시하고" in line for line in log)
    assert any("끝점 계산 생략" in line for line in log)


def test_the_hongik_server_checkbox_switches_the_sequence_scan_back_to_the_hongik_scan():
    from test_hbeam_sequence import _Var, _panel
    host = SimpleNamespace(sequence_stop_requested=False, log=lambda t: None, error=lambda t: None)
    panel = _panel(host)
    used = []
    panel._end_capture_scan = lambda stage: used.append("sweep")
    panel._end_capture_estimate = lambda stage: used.append("sweep estimate")

    def hongik(*_a):
        used.append("hongik")
        raise RuntimeError("stop here")
    panel._sensing = hongik
    stage = SimpleNamespace(position="1G")
    panel.use_hongik_scan = _Var(False)
    panel._do_scan(stage)
    panel._do_estimate(stage)
    panel.use_hongik_scan = _Var(True)
    for action in (panel._do_scan, panel._do_estimate):
        with pytest.raises(RuntimeError, match="stop here"):
            action(stage)
    assert used == ["sweep", "sweep estimate", "hongik", "hongik"]
