"""Next-pass targets from the post-weld rescan: specimen move + measured groove surface; Scan + 4 Passes rebuild."""

import math

import numpy as np
import pytest

from construct_robot.application import rescan_targets as rt
from construct_robot.application import wire_tip_pivot
from construct_robot.core.bead_surface import frame_coordinates, groove_interior, landing_height, surface_profile
from construct_robot.core.groove_estimate import estimate_groove
from construct_robot.core.scan_reference import quat_matrix
from construct_robot.core.specimen_fit import specimen_frame
from test_specimen_fit import groove_scan


@pytest.fixture(scope="module")
def reference():
    P0, f0, O0 = groove_scan()
    return P0, f0, estimate_groove(P0, f0, O0)


def aim_at(frame, along, lateral, height):
    return frame["S"] + frame["u"] * along + frame["w"] * frame["side"] * lateral + frame["n"] * height


def turn(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def scans(monkeypatch, reference, rescan):
    monkeypatch.setattr(rt, "reference_scan", lambda _scan: reference)
    monkeypatch.setattr(wire_tip_pivot, "_rebased_scan", lambda _scan: (rescan[0], rescan[1], None, None, None))


def row_for(frame, lateral, height):
    q = [0.0, 0.0, 0.0, 1.0]
    out = {}
    for side, along in (("start", 0.19), ("goal", 0.01)):
        aim = aim_at(frame, along, lateral, height)
        out[f"aim_{side}"] = aim.tolist()
        for key, lift in ((side, 0.0), (f"{side}_wait", 0.005), ("weld_wait" if side == "start" else "weld_finish", 0.1)):
            out[key] = ((aim + [0, 0, lift - 0.03]).tolist(), q)
    out["weave_geometry"] = {"normal_world": [0, 0, 1.0]}
    return out


def test_surface_profile_of_the_bare_groove_and_a_bead(reference):
    P0, _f0, g = reference
    frame = specimen_frame(g)
    centres, bare = surface_profile(frame_coordinates(P0, frame), 0.1, frame)
    interior = groove_interior(centres, bare, frame["depth"])
    assert np.nanmax(bare[interior]) < frame["depth"] - 0.0009 and np.nanmin(bare[interior]) == pytest.approx(0, abs=1e-4)
    P1, f1, _ = groove_scan(bead_mm=3.0)
    _c, now = surface_profile(frame_coordinates(P1, frame), 0.1, frame)
    h, _lat = landing_height(centres, now, interior, -0.002)
    assert h == pytest.approx(0.003, abs=2e-4)


def test_an_aim_at_the_wall_lands_on_the_nearest_groove_surface(reference):
    P0, _f0, g = reference
    frame = specimen_frame(g)
    centres, bare = surface_profile(frame_coordinates(P0, frame), 0.1, frame)
    interior = groove_interior(centres, bare, frame["depth"])
    wall = centres[interior].min()
    h, lat = landing_height(centres, bare, interior, wall - 0.003)      # aimed 3 mm into the wall
    assert wall <= lat <= wall + 0.0015 and h < frame["depth"] - 0.001


def test_next_pass_follows_the_specimen_move_and_the_bead_height(monkeypatch, reference):
    frame = specimen_frame(reference[2])
    Rk, tk = turn(0.5), np.array([0.0015, -0.001, 0.0008])
    P1, f1, _ = groove_scan(Rk, tk, bead_mm=3.0)
    scans(monkeypatch, reference, (P1, f1))
    row = row_for(frame, -frame["gap"] / 2, 0.005)                       # designed 5 mm up; the bead is at 3 mm
    new, report = rt.rescan_pass_update("ref", "rescan", row)
    n = Rk @ frame["n"]
    for side in ("start", "goal"):
        expected = Rk @ np.asarray(row[f"aim_{side}"]) + tk - 0.002 * n
        assert np.linalg.norm(np.asarray(new[f"aim_{side}"]) - expected) < 3e-4
        assert report["ends"][side]["height_change_mm"] == pytest.approx(-2.0, abs=0.2)
    tcp = np.asarray(new["weld_wait"][0])
    assert np.linalg.norm(tcp - (Rk @ np.asarray(row["weld_wait"][0]) + tk - 0.002 * n)) < 3e-4
    assert np.allclose(quat_matrix(new["start"][1]), Rk, atol=1e-6)
    assert new["weave_geometry"]["normal_world"] == pytest.approx(Rk @ [0, 0, 1.0])
    assert report["registration"]["rotation_deg"] == pytest.approx(0.5, abs=0.05)


def test_a_large_move_or_height_change_keeps_the_initial_targets(monkeypatch, reference):
    frame = specimen_frame(reference[2])
    P1, f1, _ = groove_scan(bead_mm=3.0)
    scans(monkeypatch, reference, (P1, f1))
    step = {"next_pass": {"pass_number": 3, "reference_scan": "ref", "targets": row_for(frame, -0.0025, 0.0095)}}
    applied, text = rt.prepare_next_pass(step, "rescan")                 # 9.5 mm designed vs 3 mm measured
    assert not applied and "rescan_update" not in step and "P3 keeps the initial-scan targets" in text
    assert step["rescan_report"]["applied"] is False
    assert rt.prepare_next_pass({"next_pass": step["next_pass"]}, None)[0] is False


def test_prepare_next_pass_stores_the_update_and_a_plain_report(monkeypatch, reference):
    import json
    frame = specimen_frame(reference[2])
    P1, f1, _ = groove_scan(bead_mm=4.0)
    scans(monkeypatch, reference, (P1, f1))
    step = {"next_pass": {"pass_number": 2, "reference_scan": "ref", "targets": row_for(frame, -0.0025, 0.005)}}
    applied, text = rt.prepare_next_pass(step, "rescan")
    assert applied and step["rescan_update"]["rescan_applied"] and "P2 from the rescan" in text
    json.dumps(step["rescan_report"])


def test_apply_rescan_update_rebuilds_only_the_next_pass_in_place(tmp_path):
    from construct_robot.application.scan_weld_cycle import apply_rescan_update, expand_scan_weld_cycle
    from test_scan_weld_cycle import local_cycle
    rows = local_cycle(tmp_path)
    q = (0.0, 0.0, 0.0, 1.0)
    targets = {k: {"start": ((0.1, 0.2, 0.3 + k * 0.01), q), "goal": ((0.3, 0.2, 0.3 + k * 0.01), q),
                   "start_wait": ((0.1, 0.2, 0.4), q), "goal_wait": ((0.3, 0.2, 0.4), q),
                   "weld_wait": ((0.1, 0.2, 0.43), q), "weld_finish": ((0.3, 0.2, 0.43), q),
                   "weave_geometry": {"normal_world": (0, 0, 1)}} for k in range(1, 5)}
    expanded = expand_scan_weld_cycle(rows, None, local={"scan_dir": str(tmp_path / "s"), "targets": targets})
    raw = [s for s in expanded if s["type"] == "hongik_post_weld_scan"]
    assert [s.get("next_pass", {}).get("pass_number") for s in raw] == [2, 3, 4, None]
    before = [(id(s), s["type"], s["parallel_slot"]) for s in expanded]
    pass3 = [s for s in expanded if s.get("scan_cycle_phase") == "weld" and s.get("scan_cycle_pass") == 3]
    pass3[0]["execution_conditions"] = {"kept": True}
    other = [dict(s) for s in expanded if s.get("scan_cycle_pass") == 2 and s.get("scan_cycle_phase") == "weld"]
    update = dict(targets[3], start=((0.1, 0.2, 0.2955), q), goal=((0.3, 0.2, 0.2975), q))
    raw[1]["rescan_update"] = update
    assert apply_rescan_update(expanded, raw[1]) == len(pass3)
    assert [(id(s), s["type"], s["parallel_slot"]) for s in expanded] == before
    weld = next(s for s in pass3 if s.get("weld_scenario_stage") == "weld_motion")
    assert [p.position.z for p in (weld["points"][0], weld["points"][-1])] == pytest.approx([0.2955, 0.2975])
    assert pass3[0]["execution_conditions"] == {"kept": True}
    assert [dict(s) for s in expanded if s.get("scan_cycle_pass") == 2 and s.get("scan_cycle_phase") == "weld"] == other
    assert apply_rescan_update(expanded, raw[3]) == 0


def test_the_executor_rebuilds_the_next_pass_after_its_rescan(tmp_path):
    from construct_robot.application.scan_weld_cycle import expand_scan_weld_cycle
    from construct_robot.application.sequence_executor import attach_execution_conditions
    from test_scan_weld_cycle import local_cycle
    from test_sequence_executor import make_host, run
    rows = local_cycle(tmp_path)
    q = (0.0, 0.0, 0.0, 1.0)
    targets = {k: {"start": ((0.1, 0.2, 0.3), q), "goal": ((0.3, 0.2, 0.3), q),
                   "start_wait": ((0.1, 0.2, 0.4), q), "goal_wait": ((0.3, 0.2, 0.4), q),
                   "weld_wait": ((0.1, 0.2, 0.43), q), "weld_finish": ((0.3, 0.2, 0.43), q),
                   "weave_geometry": {"normal_world": (0, 0, 1)}} for k in range(1, 5)}
    host, executor = make_host(fake_arc=True)
    host._prepare_scan_weld_cycle = lambda steps, execute: expand_scan_weld_cycle(
        steps, None, local={"scan_dir": str(tmp_path), "targets": targets})
    welded = {}

    def member(step, execute):
        if step["type"] == "hongik_post_weld_scan" and step.get("next_pass"):
            k = step["next_pass"]["pass_number"]
            step["rescan_update"] = dict(targets[k], start=((0.1, 0.2, 0.3 - k * 0.001), q),
                                         goal=((0.3, 0.2, 0.3 - k * 0.001), q))
            step["rescan_report"] = {"applied": True}
        if step.get("weld_scenario_stage") == "weld_motion":
            welded[step["scan_cycle_pass"]] = step["points"][0].position.z
        return True, "ok"
    host._run_sequence_step = member
    attach_execution_conditions(rows, {"mode": "sequence_execute"})
    run(executor, rows)
    assert host._sequence_finished.call_args.args[0] is True
    assert welded == pytest.approx({1: 0.3, 2: 0.298, 3: 0.297, 4: 0.296})
