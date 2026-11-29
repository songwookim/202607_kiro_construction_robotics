"""4-PASS PARAMS: defaults = the former fixed cycle, validation, save / load, and the cycle builder using them."""

import pytest

from construct_robot.application import scan_cycle_params as scp
from construct_robot.application.scan_start_touch import START_TOUCH
from construct_robot.application.scan_weld_cycle import PASS4_WEAVE, PASS_PROFILES
from test_scan_weld_cycle import cycle, cycle_log_directory  # noqa: F401  (autouse fixture)


def test_defaults_are_the_former_fixed_cycle():
    p = scp.default_params()
    assert [(r["current_a"], r["voltage_v"], r["speed_mm_s"]) for r in p["passes"].values()] == \
        [tuple(float(v) for v in row) for row in PASS_PROFILES]
    assert [r["weave"] for r in p["passes"].values()] == [False, False, False, True]
    assert {k: p["passes"][4][k] for k in PASS4_WEAVE} == PASS4_WEAVE
    assert scp.touch_policy(p) == pytest.approx(START_TOUCH)
    assert p["cleaner"] == "cut_only"


@pytest.mark.parametrize("change, field", [
    ({"passes": {2: {"current_a": "abc"}}}, "P2 current"),
    ({"passes": {3: {"weave_pattern": "zigzag"}}}, "P3 weave pattern"),
    ({"start_touch": {"speed_mm_s": 0.6}}, "speed_mm_s"),           # the runtime refuses > 0.5 mm/s
    ({"start_touch": {"max_descent_mm": 12}}, "max_descent_mm"),
    ({"cleaner": "none"}, "cleaner"),
])
def test_out_of_range_values_name_their_field(change, field):
    with pytest.raises(ValueError, match=field):
        scp.validate_params(change)


def test_save_and_load_round_trip(tmp_path):
    p = scp.default_params()
    p["passes"][2].update(current_a="215", weave=True, weave_amplitude_mm="2.5")
    p["start_touch"]["speed_mm_s"] = "0.3"
    path = scp.save_params(p, tmp_path / "params.yaml")
    loaded = scp.load_params(path)
    assert loaded["passes"][2]["current_a"] == 215.0 and loaded["passes"][2]["weave"] is True
    assert loaded["passes"][2]["weave_amplitude_mm"] == 2.5 and loaded["start_touch"]["speed_mm_s"] == 0.3
    assert scp.load_params(tmp_path / "missing.yaml") == scp.default_params()
    assert "P2 215A/26.5V/7mm/s sine ±2.5/4mm" in scp.summary(loaded)


def test_the_cycle_takes_per_pass_recipe_weave_and_traverse_from_the_params(monkeypatch):
    import construct_robot.application.scan_weld_cycle as swc
    captured = {}
    original = swc.build_scan_weld_cycle

    def build(*args, **kwargs):
        captured["rows"] = original(*args, params=params, **kwargs)
        return captured["rows"]
    params = scp.default_params()
    params["passes"][1].update(current_a=180, voltage_v=23.0, speed_mm_s=4.5, start_touch=True)
    params["passes"][2].update(weave=True, weave_amplitude_mm=2.0, weave_pitch_mm=3.0, start_touch=False)
    params["passes"][4].update(weave=False)
    params["start_touch"].update(speed_mm_s=0.3, max_descent_mm=6.0)
    monkeypatch.setattr(swc, "build_scan_weld_cycle", build)
    import test_scan_weld_cycle
    monkeypatch.setattr(test_scan_weld_cycle, "build_scan_weld_cycle", build)
    cycle()
    welds = {r["scan_cycle_pass"]: r for r in captured["rows"] if r["type"] == "scan_weld_pass"}
    p1, p2, p4 = welds[1], welds[2], welds[4]
    assert (p1["settings"]["current_a"], p1["settings"]["voltage"], p1["weld_tcp_speed_mm_s"]) == (180, 23.0, 4.5)
    assert p1["start_touch_probe"] == pytest.approx({"speed_m_s": 0.0003, "max_descent_m": 0.006})
    assert p2["start_touch_probe"] is None
    assert p2["weld_weave_enabled"] and p2["scenario"].weave_enabled
    assert (p2["scenario"].weave_amplitude_mm, p2["scenario"].weave_pitch_mm) == (2.0, 3.0)
    assert not p4["weld_weave_enabled"] and not p4["scenario"].weave_enabled


def test_no_params_keeps_the_fixed_cycle():
    welds = [r for r in cycle() if r["type"] == "scan_weld_pass"]
    assert [(w["settings"]["current_a"], w["weld_tcp_speed_mm_s"]) for w in welds] == \
        [(int(c), s) for c, _v, s in PASS_PROFILES]
    assert [w["weld_weave_enabled"] for w in welds] == [False, False, False, True]
    assert all(w["start_touch_probe"] == START_TOUCH for w in welds)


def test_panel_reads_the_table_and_builds_with_it(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from unittest.mock import Mock
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    monkeypatch.setattr(scp, "params_path", lambda: tmp_path / "params.yaml")
    host = Mock()
    host.build_scan_weld_cycle.return_value = True
    try:
        panel = ScanCycleParamsPanel(host, ttk.Frame(root))
        panel.vars[3]["current_a"].set("205")
        panel.vars[3]["weave"].set(True)
        panel.touch_vars["speed_mm_s"].set("0.4")
        assert panel.build(rescan_after_passes=False)
        params = host.build_scan_weld_cycle.call_args.kwargs["params"]
        assert params["passes"][3]["current_a"] == 205.0 and params["passes"][3]["weave"] is True
        assert params["start_touch"]["speed_mm_s"] == 0.4
        panel.touch_vars["speed_mm_s"].set("0.9")
        assert panel.build() is False and host.error.called            # refused, nothing built
        panel.touch_vars["speed_mm_s"].set("0.4")
        panel.save()
        assert scp.load_params()["passes"][3]["current_a"] == 205.0
    finally:
        root.destroy()


@pytest.mark.parametrize("first", [1, 2, 3, 4])
def test_no_scan_can_start_at_a_later_pass(tmp_path, first):
    from construct_robot.application.scan_weld_cycle import (build_scan_weld_cycle, expand_scan_weld_cycle,
                                                             validate_scan_weld_cycle)
    import test_scan_weld_cycle as t
    folder = tmp_path / "saved"
    folder.mkdir()
    for k in range(1, 5):
        (folder / f"pass_{k}.yaml").write_text(f"pass: {k}\n")
    rows = t.cycle(rescan_after_passes=False, saved_folder=folder) if first == 1 else None
    if rows is None:
        original = t.build_scan_weld_cycle
        t.build_scan_weld_cycle = lambda *a, **kw: original(*a, start_pass=first, **kw)
        try:
            rows = t.cycle(rescan_after_passes=False, saved_folder=folder)
        finally:
            t.build_scan_weld_cycle = original
    welds = [r["scan_cycle_pass"] for r in rows if r["type"] == "scan_weld_pass"]
    cleans = sorted({r["scan_cycle_pass"] for r in rows if r["scan_cycle_phase"] == "clean"})
    assert welds == list(range(first, 5)) and cleans == list(range(first, 4))
    validate_scan_weld_cycle(rows)
    expanded = expand_scan_weld_cycle(rows)
    assert sorted({s["scan_cycle_pass"] for s in expanded if s.get("scan_cycle_phase") == "weld"}) == list(range(first, 5))
    if first > 1:                                    # dropping a later pass is still refused
        with pytest.raises(ValueError, match=f"P{first}"):
            validate_scan_weld_cycle([r for r in rows if r.get("scan_cycle_pass") != 4])


def test_a_later_start_pass_needs_no_scan():
    import test_scan_weld_cycle as t
    original = t.build_scan_weld_cycle
    t.build_scan_weld_cycle = lambda *a, **kw: original(*a, start_pass=2, **kw)
    try:
        with pytest.raises(ValueError, match="only for No Scan"):
            t.cycle(rescan_after_passes=False)
    finally:
        t.build_scan_weld_cycle = original


def test_hot_start_and_crater_per_pass_override_the_recipe_only_when_switched_on(monkeypatch):
    import construct_robot.application.scan_weld_cycle as swc
    import test_scan_weld_cycle
    params = scp.default_params()
    params["arc"]["passes"][2].update(hot_start_enabled=False, custom_hot_start_percent=35,
                                      custom_hot_start_hold_s=0.3, software_crater_enabled=True,
                                      software_crater_ratio_percent=25, software_crater_voltage_v=21,
                                      software_crater_hold_s=0.8)
    original = swc.build_scan_weld_cycle
    for use in (False, True):
        params["arc"]["use_table"] = use
        monkeypatch.setattr(test_scan_weld_cycle, "build_scan_weld_cycle",
                            lambda *a, **kw: original(*a, params=params, **kw))
        welds = {r["scan_cycle_pass"]: r for r in test_scan_weld_cycle.cycle() if r["type"] == "scan_weld_pass"}
        p2, p1 = welds[2]["settings"], welds[1]["settings"]
        if use:
            assert p2["hot_start_enabled"] is False and p2["custom_hot_start_percent"] == 35.0
            assert (p2["software_crater_ratio_percent"], p2["software_crater_voltage_v"], p2["software_crater_hold_s"]) == (25.0, 21.0, 0.8)
            assert p1["custom_hot_start_percent"] == scp.default_params()["arc"]["passes"][1]["custom_hot_start_percent"]
        else:                                     # the Build-time recipe of the cycle() helper is kept
            assert p2["custom_hot_start_percent"] == 10.0 and p2["software_crater_ratio_percent"] == 30
    assert "per-pass table" in scp.summary(params) and "crater 25%/21V/0.8s" in scp.summary(params)


@pytest.mark.parametrize("field,value", [("software_crater_ratio_percent", 55), ("hot_start_hold_adjustment", 20),
                                         ("custom_hot_start_hold_s", 0), ("software_crater_hold_s", 0)])
def test_hot_start_and_crater_ranges_are_the_recipe_ranges(field, value):
    params = scp.default_params()
    params["arc"]["passes"][3][field] = value
    with pytest.raises(ValueError, match=f"P3 {field}"):
        scp.validate_params(params)


def test_panel_copies_hot_start_and_crater_from_the_welding_tab(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from unittest.mock import Mock
    from construct_robot.core.weld_config import DEFAULT_DIGITAL_WELD_SETTINGS
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    monkeypatch.setattr(scp, "params_path", lambda: tmp_path / "params.yaml")
    host = Mock()
    host._digital_weld_settings.return_value = dict(DEFAULT_DIGITAL_WELD_SETTINGS, software_crater_enabled=True,
                                                    software_crater_ratio_percent=28.0, hot_start_percent=15.0)
    try:
        panel = ScanCycleParamsPanel(host, ttk.Frame(root))
        panel.copy_arc_from_recipe()
        panel.arc_use_table.set(True)
        panel.arc_vars[4]["software_crater_voltage_v"].set("22")
        params = panel.params()
        assert params["arc"]["use_table"] is True
        assert all(params["arc"]["passes"][k]["software_crater_ratio_percent"] == 28.0 for k in scp.PASSES)
        assert params["arc"]["passes"][1]["hot_start_percent"] == 15.0
        assert params["arc"]["passes"][4]["software_crater_voltage_v"] == 22.0
    finally:
        root.destroy()


def test_software_crater_goes_up_to_50_percent():
    from construct_robot.core.weld_config import DEFAULT_DIGITAL_WELD_SETTINGS, validate_digital_weld_settings
    ok = validate_digital_weld_settings(dict(DEFAULT_DIGITAL_WELD_SETTINGS, software_crater_enabled=True,
                                             software_crater_ratio_percent=50.0))
    assert ok["software_crater_ratio_percent"] == 50.0
    with pytest.raises(ValueError, match="20..50"):
        validate_digital_weld_settings(dict(DEFAULT_DIGITAL_WELD_SETTINGS, software_crater_ratio_percent=51.0))
    params = scp.default_params()
    params["arc"]["passes"][4]["software_crater_ratio_percent"] = 50
    assert scp.validate_params(params)["arc"]["passes"][4]["software_crater_ratio_percent"] == 50.0


def test_3g_defaults_are_the_root_fill_cap_conditions(tmp_path):
    params = scp.default_params("3G")
    assert scp.passes_for("3G") == (1, 2, 3) and scp.passes_for("1G") == (1, 2, 3, 4)
    assert sorted(params["passes"]) == sorted(params["arc"]["passes"]) == [1, 2, 3]
    rows = [params["passes"][k] for k in scp.passes_for("3G")]
    key = ("current_a", "voltage_v", "speed_mm_s", "weave_amplitude_mm", "weave_pitch_mm",
           "weave_left_dwell_s", "weave_right_dwell_s", "weave_start_side")
    # operator 2026-11-12 22:3x table: root / fill / cap
    assert [tuple(r[k] for k in key) for r in rows] == [
        (180.0, 24.5, 3.0, 1.2, 2.7, 0.2, 0.2, "left"),
        (190.0, 25.0, 2.75, 2.5, 2.5, 0.2, 0.2, "right"),
        (180.0, 24.5, 3.25, 6.0, 4.0, 0.2, 0.2, "right")]
    assert all(r["weave"] and r["start_touch"] and r["weave_pattern"] == "sine" for r in rows)
    assert params["arc"]["use_table"] is True
    for k in scp.passes_for("3G"):
        arc = params["arc"]["passes"][k]
        assert arc["software_crater_enabled"] and arc["software_crater_voltage_v"] == params["passes"][k]["voltage_v"]
        assert arc["software_crater_ratio_percent"] == 35.0 and not arc["hot_start_enabled"]
        assert arc["custom_hot_start_enabled"] is (k != 1)
        if k != 1:
            assert (arc["custom_hot_start_percent"], arc["custom_hot_start_hold_s"]) == ((30.0, 1.0) if k == 2 else (20.0, 0.1))
    assert scp.default_params()["passes"][1]["weave"] is False                 # 1G unchanged
    # saved apart from the 1G parameters
    path = tmp_path / "p3g.yaml"
    params["passes"][3]["current_a"] = 155
    scp.save_params(params, path, position="3G")
    assert scp.load_params(path, position="3G")["passes"][3]["current_a"] == 155.0
    assert scp.params_path("3G").name == "scan_four_pass_parameters_3g.yaml"
    summary = scp.summary(scp.load_params(path, position="3G"), "3G")
    assert "P3 Cap 155A/24.5V" in summary and "P4" not in summary
    assert "first right" in scp.summary(scp.load_params(path, position="3G"), "3G")
    with pytest.raises(ValueError):
        scp.default_params("2G")


def test_3g_pass_goes_into_the_welding_tab_variables():
    params = scp.default_params("3G")
    values = scp.welding_tab_values(params, 1)
    assert values["weld_current_raw"] == 180 and values["weld_voltage_raw"] == 245
    assert values["weld_tcp_speed_mm_s"] == 3.0 and values["weld_weave_enabled"] is True
    assert (values["weave_amplitude_mm"], values["weave_pitch_mm"], values["weave_left_dwell_s"],
            values["weave_right_dwell_s"], values["weave_start_side"]) == (1.2, 2.7, 0.2, 0.2, "left")
    assert values["scan_cycle_traverse_enabled"] is True
    assert values["weld_software_crater_voltage_v"] == 24.5 and values["weld_software_crater_ratio_percent"] == 35.0
    cap = scp.welding_tab_values(params, 3)
    assert cap["weave_start_side"] == "right" and cap["weld_custom_hot_start_enabled"] is True
    assert (cap["weld_custom_hot_start_percent"], cap["weld_custom_hot_start_hold_s"]) == (20.0, 0.1)
    old = scp.default_params("3G")
    del old["passes"][2]["weave_start_side"]                                   # files saved before 11-11
    assert scp.validate_params(old, "3G")["passes"][2]["weave_start_side"] == "right"   # the P2 default (11-12)
    old["passes"][2]["weave_start_side"] = "up"
    with pytest.raises(ValueError, match="first side"):
        scp.validate_params(old, "3G")
    params["arc"]["use_table"] = False
    assert not any(name.startswith(("weld_software", "weld_hot", "weld_custom"))
                   for name in scp.welding_tab_values(params, 3))


def test_3g_panel_applies_a_pass_only_in_the_3g_task(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from unittest.mock import Mock
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    monkeypatch.setattr(scp, "params_path", lambda position="1G": tmp_path / f"params_{position}.yaml")
    host = Mock(welding_position="1G", sequence_running=False, active_weld_feedback_session=None)
    try:
        panel = ScanCycleParamsPanel(host, ttk.Frame(root), position="3G")
        assert panel.params()["passes"][2]["weave_right_dwell_s"] == 0.2
        assert panel.params()["passes"][3]["weave_start_side"] == "right"
        assert sorted(panel.params()["passes"]) == [1, 2, 3]
        assert panel.apply_pass(1) is False and host.error.called            # 1G task selected: refused
        host.weld_current_raw.set.assert_not_called()
        host.apply_pass_posture.assert_not_called()
        host.welding_position = "3G"
        panel.vars[3]["current_a"].set("158")
        assert panel.apply_pass(3) is True
        host.weld_current_raw.set.assert_called_with(158)
        host.weld_voltage_raw.set.assert_called_with(245)
        host.weave_amplitude_mm.set.assert_called_with(6.0)
        host.weave_start_side.set.assert_called_with("right")
        host.save_welding_task_settings.assert_called_once()
        host.apply_pass_posture.assert_called_once_with("cap")           # Apply P3 also loads the cap posture
        host.sequence_running = True
        assert panel.apply_pass(1) is False                                   # never during a sequence
        panel.save()
        assert (tmp_path / "params_3G.yaml").is_file() and not (tmp_path / "params_1G.yaml").exists()
    finally:
        root.destroy()


def test_1g_panel_apply_buttons_give_each_pass_its_posture(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from unittest.mock import Mock
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    monkeypatch.setattr(scp, "params_path", lambda position="1G": tmp_path / f"params_{position}.yaml")
    host = Mock(welding_position="3G", sequence_running=False, active_weld_feedback_session=None)
    try:
        page = ttk.Frame(root)
        panel = ScanCycleParamsPanel(host, page)
        buttons = [w for w in page.winfo_children()[2].winfo_children() if isinstance(w, ttk.Button)]
        assert [b.cget("text") for b in buttons] == ["Apply P1", "Apply P2", "Apply P3", "Apply P4"]
        assert panel.apply_pass(2) is False and host.error.called            # 3G task selected: refused
        host.apply_pass_posture.assert_not_called()
        host.welding_position = "1G"
        buttons[1].invoke()
        host.save_welding_task_settings.assert_called_once()
        host.apply_pass_posture.assert_called_once_with("pass2")
    finally:
        root.destroy()


@pytest.mark.parametrize("position", ["1G", "3G"])
def test_hbeam_panel_keeps_its_own_values_and_postures(monkeypatch, tmp_path, position):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.application import hbeam_scan_weld
    from construct_robot.application.hbeam_sensing import HBeamFiles
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    monkeypatch.setattr(scp, "params_path", lambda position="1G": tmp_path / f"params_{position}.yaml")
    monkeypatch.setattr(scp, "hbeam_params_path", lambda position="1G": tmp_path / f"hbeam_{position}.yaml")
    saved = Mock(return_value=None)
    monkeypatch.setattr(hbeam_scan_weld, "load_saved_targets", saved)
    specimen = scp.default_params(position)
    specimen["passes"][1]["current_a"] = 171.0
    scp.save_params(specimen, position=position)
    before = (tmp_path / f"params_{position}.yaml").read_text()
    joint, other_joint = ("top_flange", "web") if position == "1G" else ("web", "top_flange")
    sensing = SimpleNamespace(files=HBeamFiles(tmp_path, other_joint), command=None, posture_busy=False,
                              publish_weld_markers=Mock())
    host = Mock(welding_position=position, sequence_running=False, active_weld_feedback_session=None,
                hbeam_sensing_panel=sensing, hbeam_sequence_panel=SimpleNamespace(active=False))
    try:
        page = ttk.Frame(root)
        panel = ScanCycleParamsPanel(host, page, position=position, variant="hbeam")
        assert panel.tag == f"H-BEAM {position} PARAMS"
        assert panel.params()["passes"][1]["current_a"] == 171.0        # starts from the specimen's saved values
        panel.vars[1]["current_a"].set("205")
        panel.vars[1]["weave_start_side"].set("right")
        assert panel.apply_pass(1) is True
        host.weld_current_raw.set.assert_called_with(205)
        host.weave_start_side.set.assert_called_with("right")
        # the H-beam posture (not root / pass1), with its taught weld places (operator 2026-11-23)
        host.apply_pass_posture.assert_called_once_with("hbeam_p1", restore_positions=True)

        table = next(widget for widget in page.winfo_children() if isinstance(widget, ttk.LabelFrame))
        buttons = {button.cget("text"): button for button in table.winfo_children() if isinstance(button, ttk.Button)}
        assert set(buttons) == {"Apply P1", "Apply P2", "Apply Corrected P1", "Apply Corrected P2"}
        states = {"weld_start": {}, "weld_end": {}, "weld_start_wait": {}, "weld_goal_wait": {}}
        load = Mock()
        p2_from_p1 = Mock()
        monkeypatch.setattr(hbeam_scan_weld, "load_targets", load)
        monkeypatch.setattr(hbeam_scan_weld, "write_p2_from_p1", p2_from_p1)
        files = HBeamFiles(tmp_path, joint)
        receipt = hbeam_scan_weld.target_path(files, 1)
        receipt.parent.mkdir()
        receipt.touch()
        panel.vars[2]["current_a"].set("182")
        for k, current in ((1, 205), (2, 182)):
            normal = buttons[f"Apply P{k}"].grid_info()
            button = buttons[f"Apply Corrected P{k}"]
            corrected = button.grid_info()
            assert (corrected["row"], corrected["column"]) == (normal["row"], normal["column"] + 1)
            path = tmp_path / joint / "runs" / f"saved_scan_p{k}" / f"weld_pass_{k}.json"
            target = {"states": states}
            poses = {"source": path, "states": states, "scan_weld": True}
            if k == 2:
                target["schema"] = hbeam_scan_weld.P2_FROM_P1_SCHEMA
                poses["capture_source"] = "hbeam_p2_from_p1"
                p2_from_p1.return_value = (path, target)
            else:
                load.return_value = (path, target)
            host.apply_pass_posture.reset_mock()
            host.weld_current_raw.set.reset_mock()
            button.invoke()
            load.assert_called_once_with(files, 1, for_weld=True)
            host.apply_pass_posture.assert_called_once_with(
                f"hbeam_p{k}", restore_positions=True, corrected_poses=poses)
            host.weld_current_raw.set.assert_called_once_with(current)
            assert f"Corrected P{k}" in panel.status.get() and f"saved_scan_p{k}" in panel.status.get()
        p2_from_p1.assert_called_once_with(files)
        sensing.publish_weld_markers.assert_called_once_with(position, 2, {}, target)
        assert "P1 기준 예상" in panel.status.get()

        saved_path = tmp_path / "hbeam_saved_p2.yaml"
        saved.return_value = (saved_path, {"states": states})
        host.apply_pass_posture.reset_mock()
        buttons["Apply P2"].invoke()
        host.apply_pass_posture.assert_called_once_with(
            "hbeam_p2", restore_positions=True,
            corrected_poses=dict(source=saved_path, states=states, scan_weld=True,
                                 capture_source="hbeam_saved_target", teaching_posture="hbeam_saved_p2"))
        p2_from_p1.assert_called_once_with(files)

        receipt.unlink()
        load.side_effect = ValueError("P1 용접 후 자체 왕복 스캔이 필요합니다.")
        host.apply_pass_posture.reset_mock()
        host.save_welding_task_settings.reset_mock()
        assert panel.apply_corrected_pass(2) is False
        load.assert_called_with(files, 2, for_weld=True)
        assert "P1 용접 후" in host.error.call_args.args[0]
        host.apply_pass_posture.assert_not_called()
        host.save_welding_task_settings.assert_not_called()

        from construct_robot.application import hongik_hbeam_development

        path = tmp_path / "apply_corrected.json"
        registration = "윗모서리 정합" if position == "1G" else "저장된 P1 보정"
        root_provenance = "hongik_1g_bevel_lip" if position == "1G" else "hongik_3g_development"
        common = dict(states={"weld_start": {}, "weld_end": {}}, capture_run="development_scan",
                      registration=registration)
        published = {
            1: dict(common, start_blocked=position == "1G"),
            2: dict(common, schema=hbeam_scan_weld.P2_FROM_P1_SCHEMA),
        }
        load_published = Mock(side_effect=lambda session, number: (path, published[number]))
        monkeypatch.setattr(hongik_hbeam_development, "load_apply_corrected", load_published)
        load.reset_mock()
        p2_from_p1.reset_mock()
        for number, source in ((1, root_provenance), (2, "hbeam_p2_from_p1")):
            host.apply_pass_posture.reset_mock()
            buttons[f"Apply Corrected P{number}"].invoke()
            load_published.assert_called_with(files, number)
            host.apply_pass_posture.assert_called_once_with(
                f"hbeam_p{number}", restore_positions=True,
                corrected_poses=dict(source=path, states=published[number]["states"],
                                     scan_weld=True, capture_source=source))
            assert registration in panel.status.get() and "development_scan" in panel.status.get()
            if number == 1 and position == "1G":
                assert "START 기둥 간섭" in panel.status.get()
        if position == "1G":
            path = tmp_path / "measured_scan" / "development_p2.json"
            published[2] = dict(common, cap_rescan={"ends": {}}, capture_run=path.parent.name,
                                registration="P1 후 재스캔 비드 보정")
            host.apply_pass_posture.reset_mock()
            buttons["Apply Corrected P2"].invoke()
            host.apply_pass_posture.assert_called_once_with(
                "hbeam_p2", restore_positions=True,
                corrected_poses=dict(source=path, states=published[2]["states"],
                                     scan_weld=True, capture_source="hongik_1g_cap_rescan"))
            assert "P1 후 재스캔 비드 보정" in panel.status.get()
            assert "P1 기준 예상" not in panel.status.get()
        load.assert_not_called()
        p2_from_p1.assert_not_called()

        panel.save()
        assert scp.load_params(tmp_path / f"hbeam_{position}.yaml", position)["passes"][1]["current_a"] == 205.0
        assert (tmp_path / f"params_{position}.yaml").read_text() == before
        panel.vars[1]["current_a"].set("100")
        panel.load_saved()
        assert panel.params()["passes"][1]["current_a"] == 205.0
    finally:
        root.destroy()


def test_3g_file_saved_with_the_old_four_row_layout_is_refused():
    old = scp.default_params("3G")
    old["passes"][4] = dict(old["passes"][3])      # the old P3 (2nd fill) must never become the cap
    with pytest.raises(ValueError, match="old layout"):
        scp.validate_params(old, "3G")


def test_3g_touch_correction_is_allowed_on_every_pass_and_off_by_default():
    """Operator 2026-11-12: the touch correction can run on P1 / P2 / P3 (20:2x); 21:1x the real scenario is scan +
    Traverse only, so it is off by default (a development measurement). 1G has none."""
    params = scp.default_params("3G")
    assert [params["passes"][k]["groove_touch"] for k in (1, 2, 3)] == [False, False, False]
    assert all(params["passes"][k]["start_touch"] for k in (1, 2, 3))
    assert "touch corr. none " in scp.summary(params, "3G")
    old = scp.default_params("3G")
    for k in (1, 2, 3):
        del old["passes"][k]["groove_touch"]                       # files saved before 11-12
    assert not any(scp.validate_params(old, "3G")["passes"][k]["groove_touch"] for k in (1, 2, 3))
    params["passes"][1]["groove_touch"] = params["passes"][3]["groove_touch"] = True
    assert "touch corr. P1,P3 " in scp.summary(scp.validate_params(params, "3G"), "3G")
    one = scp.default_params()
    assert not any(one["passes"][k]["groove_touch"] for k in scp.PASSES)
    one["passes"][1]["groove_touch"] = True
    with pytest.raises(ValueError, match="3G only"):
        scp.validate_params(one)
    assert "groove_touch" not in scp.welding_tab_values(scp.default_params("3G"), 1)


def test_hbeam_params_page_has_1g_3g_tabs_and_the_1g_pivot_buttons(monkeypatch, tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui.scan_cycle_params_panel import ScanCycleParamsPanel
    from construct_robot.gui.weld_action_gui import WeldActionGui
    monkeypatch.setattr(scp, "params_path", lambda position="1G": tmp_path / f"params_{position}.yaml")
    monkeypatch.setattr(scp, "hbeam_params_path", lambda position="1G": tmp_path / f"hbeam_{position}.yaml")
    sensing = SimpleNamespace(start_pivot_calibration_hbeam_1g=Mock(), stop_touch_calibration=Mock(),
                              apply_pivot_hbeam_1g=Mock(), pool_pivot_hbeam_1g=Mock(),
                              tcp_cal_text=tk.StringVar(master=root))
    host = Mock(welding_position="1G", sequence_running=False, active_weld_feedback_session=None,
                precision_sensing_test_panel=sensing)
    try:
        page = ttk.Frame(root)
        WeldActionGui._build_hbeam_params_page(host, page, ScanCycleParamsPanel)
        notebook = page.winfo_children()[0]
        assert [notebook.tab(t, "text") for t in notebook.tabs()] == ["H-beam 1G", "H-beam 3G", "H-beam Cleaner"]   # cleaner: 2026-11-23
        assert sorted(host.hbeam_params_panels["1G"].passes) == [1, 2]              # two passes (2026-11-23)
        assert sorted(host.hbeam_params_panels["3G"].passes) == [1, 2]       # root + cap (2026-11-23)

        def buttons(widget):
            out = []
            for child in widget.winfo_children():
                if isinstance(child, ttk.Button):
                    out.append(child)
                out += buttons(child)
            return out
        one_g = buttons(root.nametowidget(notebook.tabs()[0]))
        assert any(b.cget("text") == "위치 계산 (I/O/J + K/L)" for b in one_g)      # H-beam position calibration
        assert any(b.cget("text").startswith("s 자세로 이동") for b in one_g)        # scan teach poses
        assert any(b.cget("text").startswith("e 자세로 이동") for b in one_g)
        start = next(b for b in one_g if b.cget("text").startswith("회전 캘리브레이션 시작"))
        start.invoke()
        sensing.start_pivot_calibration_hbeam_1g.assert_called_once()
        three_g = buttons(root.nametowidget(notebook.tabs()[1]))
        assert not any(b.cget("text").startswith("회전 캘리브레이션") for b in three_g)
        for controls in (one_g, three_g):
            labels = {b.cget("text") for b in controls}
            assert {"센싱 교시 자세 가져와 저장", "기준 자세 (i) 이동", "시작 자세 (S) 이동", "끝 자세 (E) 이동"} <= labels
        assert not (tmp_path / "hbeam_1G.yaml").exists()              # building writes nothing
    finally:
        root.destroy()


def test_connection_page_wire_stickout_shares_the_scan_tab_value_and_apply():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    from tkinter import ttk
    from types import SimpleNamespace
    from unittest.mock import Mock
    from construct_robot.gui.weld_action_gui import WeldActionGui
    sensing = SimpleNamespace(wire_stickout_mm=tk.StringVar(master=root, value="19.5"), apply_wire_stickout=Mock(),
                              tcp_cal_text=tk.StringVar(master=root))
    host = SimpleNamespace(precision_sensing_test_panel=sensing)
    try:
        page = ttk.Frame(root)
        WeldActionGui._build_wire_stickout_controls(host, page)
        box = page.winfo_children()[0]
        spin = next(w for w in box.winfo_children() if isinstance(w, ttk.Spinbox))
        assert spin.get() == "19.5"
        next(w for w in box.winfo_children() if isinstance(w, ttk.Button)).invoke()
        sensing.apply_wire_stickout.assert_called_once()
    finally:
        root.destroy()


def test_hbeam_3g_summary_shows_its_two_passes_root_and_cap():
    params = scp.default_params("3G")
    text = scp.summary(params, "3G", passes=(1, 2), names={1: "Root", 2: "Cap"})
    assert text.startswith("P1 Root ") and " → P2 Cap " in text and "P3" not in text
    assert text.count(" → ") == 1 and "touch P1,P2 " in text
