"""Separate flat-plate preparation and pass export in weld_action_gui."""

import copy
from contextlib import nullcontext
from dataclasses import dataclass, field
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import threading
from time import perf_counter
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import yaml

from construct_robot.application import plate_weld, scan_cycle_params
from construct_robot.application.direct_scan import load_scan_pose, run_estimate
from construct_robot.application.kiro_estimate import estimate_points, plate_length_mm, specimen_spec, uphill_direction
from construct_robot.application.plate_preview_geometry import preview_geometry
from construct_robot.application.tcp_ik_batch import tcp_ik_ready
from construct_robot.application.welding_tasks import task_config_directory
from construct_robot.core.cartesian_path_common import named_tcp_linear_waypoints, quaternion_angular_distance
from construct_robot.core.precision_sensing_inspection import MAX_1G_SEAM_TILT_DEG
from construct_robot.core.scan_motion import MAX_SCAN_ORIENTATION_CHANGE_DEG, check_scan_line
from construct_robot.core.scan_reference import WORLD_BEVEL_DIRECTIONS, world_bevel_axis
from construct_robot.gui.precision_sensing_test_panel import SCAN_KINDS
from construct_robot.io.scan_calib import kiro_calib_path_3g
from construct_robot.io.teaching_yaml import atomic_yaml, save_initial_state_yaml
from construct_robot.nodes.robot_model import fetch_robot_description
from construct_robot.nodes.scan_estimate_markers import PlatePassViz, scan_cloud


def _fit_from_state(state):
    basis = state.get("touch_basis", "EOAT")
    if "pass_fits" in state:
        fits = state["pass_fits"].get(basis) or {}
        return plate_weld.pass_fit_set(basis, fits) if fits else None
    return state.get("fit") if basis == "EOAT" else None


@dataclass
class _PanelRecords:
    state: dict = field(default_factory=dict)
    reference: Path | None = None
    reference_doc: dict = field(default_factory=dict)
    result: dict = field(default_factory=dict)
    result_bevel: str | None = None
    corner_points: np.ndarray | None = None
    length: float | None = None
    touch_number: int = 1
    touches: tuple = ()
    ready: set = field(default_factory=set)
    fit_status: str = "대기"
    table_rows: list = field(default_factory=list)
    error: str = ""
    table_error: str = ""


class PlateWeldPanel:
    def __init__(self, host, parent):
        self.host = host
        self.busy = False
        self._refresh_generation = 0
        self._completing = False
        self._table_rows = []
        self.cancelled = threading.Event()
        self.active_scan = None
        self.endpoint_move_active = False
        self.weld_state = None
        self.view_plan = None
        self.route_plan = None
        self._pass_viz = None
        # After a scan with the raw-cloud layer on, its cloud stays in RViz (a failed scan included) until the
        # operator selects another pass / layer or a new pass result is shown (operator 2026-11-29).
        self._hold_scan_cloud = False
        self._pass_preview_key = None
        self._pass_preview_data = None
        self._workpiece_rviz = None
        self.position = tk.StringVar(value="1G")
        self.bevel_direction = tk.StringVar()
        self.length_mm = tk.StringVar()
        self._length_reference = None
        self.active_length_mm = None
        self.touch_basis = tk.StringVar(value=plate_weld.TOUCH_BASES[0])
        self.touch_pass = tk.StringVar()
        self.pass_number = tk.StringVar()
        self.progress = tk.StringVar()
        self.state_text = tk.StringVar()
        self.actions = []
        selection = ttk.Frame(parent)
        selection.pack(anchor=tk.W)
        self.position_box = ttk.Combobox(selection, textvariable=self.position, values=("1G", "3G"),
                                         state="readonly", width=6)
        self.position_box.pack(side=tk.LEFT)
        self.position_box.bind("<<ComboboxSelected>>", self._select_position)
        ttk.Label(selection, text="베벨 방향 (World)").pack(side=tk.LEFT, padx=(14, 6))
        self.bevel_box = ttk.Combobox(selection, textvariable=self.bevel_direction, values=WORLD_BEVEL_DIRECTIONS,
                                      state="readonly", width=6)
        self.bevel_box.pack(side=tk.LEFT)
        self.bevel_box.bind("<<ComboboxSelected>>", self._save_calibration_selection)
        ttk.Label(selection, text="보정 기준").pack(side=tk.LEFT, padx=(14, 6))
        self.basis_box = ttk.Combobox(selection, textvariable=self.touch_basis, values=plate_weld.TOUCH_BASES,
                                      state="readonly", width=8)
        self.basis_box.pack(side=tk.LEFT)
        self.basis_box.bind("<<ComboboxSelected>>", self._save_calibration_selection)
        ttk.Label(selection, text="1G 시편 길이 (mm)").pack(side=tk.LEFT, padx=(14, 6))
        self.length_box = ttk.Combobox(selection, textvariable=self.length_mm, values=("200", "380"), width=7)
        self.length_box.pack(side=tk.LEFT)
        view = self._section(parent, "가상 시편에서 선정한 스캔 자세")
        self._button(view, "추천 자세 계획", self.plan_scan_view)
        self.view_button = self._button(view, "추천 자세로 이동", lambda: self.plan_scan_view(execute=True))
        self._button(view, "교시 C/D 경로 계획", self.plan_initial_route)
        self.route_button = self._button(view, "계획한 C/D 저장", self.save_initial_route)
        setup = self._section(parent, "C/D 교시 및 기준 스캔")
        self._button(setup, "스캔 자세 C 기록", lambda: self.capture_pose("C"))
        self._button(setup, "스캔 자세 D 기록", lambda: self.capture_pose("D"))
        self.reference_button = self._button(setup, "기준 스캔", lambda: self.start_scan(reference=True))
        self.recent_reference_button = self._button(setup, "최근 스캔을 기준으로 저장", self.use_recent_reference)
        touch = self._section(parent, "패스 자세별 수직면 윗모서리 보정 · 와이어 18 mm")
        posture_row = ttk.Frame(touch)
        posture_row.pack(anchor=tk.W)
        ttk.Label(posture_row, text="보정 패스").pack(side=tk.LEFT, padx=(3, 6))
        self.touch_pass_box = ttk.Combobox(posture_row, textvariable=self.touch_pass, state="readonly", width=4)
        self.touch_pass_box.pack(side=tk.LEFT, padx=(0, 6))
        self.touch_pass_box.bind("<<ComboboxSelected>>", lambda _event: self.refresh())
        for end in plate_weld.ENDS:
            self._button(posture_row, f"{plate_weld.END_LABELS[end]} 자세로 전환",
                         lambda end=end: self.move_teaching_posture(int(self.touch_pass.get()), end))
        touch_actions = ttk.Frame(touch)
        touch_actions.pack(anchor=tk.W, pady=(4, 0))
        self.touch_buttons = {
            end: self._button(touch_actions, "", lambda end=end: self.capture_pose(end))
            for end in plate_weld.ENDS
        }
        self.fit_button = self._button(touch_actions, "선택 패스 2점 보정 계산", self.fit)
        self.saved_scan_button = self._button(touch_actions, "저장 스캔으로 패스 생성", self.generate_from_reference)
        run = self._section(parent, "실수행 스캔 및 패스 생성")
        self.run_button = self._button(run, "1차 스캔 → 보정 스캔 → 패스 생성", self.start_scan)
        self.stop_button = ttk.Button(run, text="스캔 중단", command=self.cancel, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=3)
        self.pass_box = ttk.Combobox(run, textvariable=self.pass_number, state="readonly", width=4)
        self.pass_box.pack(side=tk.LEFT, padx=(12, 3))
        self.pass_box.bind("<<ComboboxSelected>>", lambda _event: self._release_scan_cloud())
        self.load_button = self._button(run, "선택 패스 용접 탭으로 불러오기", self.load_pass)
        self.rescan_button = self._button(run, "선택 패스 용접 후 재스캔", lambda: self.start_scan(after_pass=True))
        endpoints = self._section(parent, "선택 패스 양끝 확인 및 용접")
        self.endpoint_buttons = [
            self._button(endpoints, "", lambda end=end: self.move_pass_endpoint(end)) for end in plate_weld.ENDS
        ]
        self.weld_button = self._button(endpoints, "", self.weld_pass)
        self.weld_stop_button = ttk.Button(endpoints, text="용접 중단", command=self.stop_pass_weld, state=tk.DISABLED)
        self.weld_stop_button.pack(side=tk.LEFT, padx=3)
        self.weld_arc_check = ttk.Checkbutton(endpoints, text="FAKE ARC (모의)", variable=host.fake_arc_enabled,
                                             command=host.fake_arc_changed)
        self.weld_arc_check.pack(side=tk.LEFT, padx=(10, 3))
        view_layers = self._section(parent, "RViz 표시")
        # operator 2026-11-29: scan data shown in RViz by default (processed sections and the raw cloud)
        self.preview_layers = tuple(tk.BooleanVar(value=default) for default in (True, True, True, False))
        for label, variable in zip(("처리 단면", "목표·자세·TF", "원시 점군 (터치 전)", "기준 형상"), self.preview_layers,
                                   strict=True):
            ttk.Checkbutton(view_layers, text=label, variable=variable,
                            command=self._release_scan_cloud).pack(side=tk.LEFT, padx=3)
        ttk.Button(view_layers, text="시편 좌표계 창", command=self.open_workpiece_view).pack(side=tk.LEFT, padx=(12, 3))
        ttk.Label(parent, textvariable=self.state_text, wraplength=1000, justify=tk.LEFT).pack(anchor=tk.W, pady=5)
        ttk.Label(parent, textvariable=self.progress, wraplength=1000, justify=tk.LEFT).pack(anchor=tk.W)
        self.results = ttk.Treeview(parent, columns=("pass", "end", "xyz", "quat", "recipe"),
                                    show="headings", height=8)
        for key, heading, width in (("pass", "패스", 55), ("end", "끝점", 65), ("xyz", "TCP World (mm)", 200),
                                    ("quat", "자세 (xyzw)", 235), ("recipe", "용접 조건 / 검토", 260)):
            self.results.heading(key, text=heading)
            self.results.column(key, width=width, stretch=key not in ("pass", "end"))
        self.results.pack(fill=tk.X, pady=6)
        self.refresh()

    @staticmethod
    def _section(parent, title):
        row = ttk.LabelFrame(parent, text=title, padding=6)
        row.pack(fill=tk.X, pady=(4, 0))
        return row

    def _button(self, parent, text, action):
        button = ttk.Button(parent, text=text, command=action)
        button.pack(side=tk.LEFT, padx=3)
        self.actions.append(button)
        return button

    @property
    def sensing(self):
        return self.host.precision_sensing_test_panel

    def _route(self, position):
        if self.state.get("initial_route_source") == "taught_cd" and (planned := self.state.get("initial_route")):
            return [Path(path) for path in planned]
        return self._taught_route(position)

    def _taught_route(self, position):
        folder = plate_weld.work_dir(position)
        own = [folder / f"scan_{letter}.yaml" for letter in "CD"]
        if any(path.is_file() for path in own):
            return own
        return [self.sensing.scan_point_path(which) for which in SCAN_KINDS[position]]

    def _record_path(self, key):
        return self.state.get(key)

    @staticmethod
    def _state_path(position):
        return plate_weld.work_dir(position) / "state.yaml"

    def _select_position(self, _event):
        self.view_plan = None
        self.route_plan = None
        self.pass_number.set("")
        self.touch_pass.set("")
        self.progress.set("")
        self.refresh()

    def _save_calibration_selection(self, _event):
        if self.busy:
            return
        try:
            self._save(self.position.get(), self.state)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as error:
            self.refresh()
            self._say(str(error), failed=True)

    def _selected_fit(self):
        return _fit_from_state(self.state)

    def _result_fit_matches(self, result, number):
        fit = result.get("reference_fit") or {}
        basis = self.state.get("touch_basis", "EOAT")
        if plate_weld.is_pass_corner_fit(fit):
            row = fit["passes"].get(number)
            return bool(row and fit["basis"] == basis and row == self.state.get("pass_fits", {}).get(basis, {}).get(number))
        return basis == "EOAT" and "pass_fits" not in self.state

    def _read_panel_records(self, position, touch_text, length_reference):
        """Load and verify the files without accessing Tk or mutable panel state."""
        records = _PanelRecords()
        location = self._state_path(position)
        state = plate_weld.read_yaml(location) if location.is_file() else {}
        reference = Path(state["reference"]) if state.get("reference") else None
        reference_doc = plate_weld.read_yaml(reference) if reference and reference.is_file() else {}
        records.state, records.reference, records.reference_doc = state, reference, reference_doc
        if reference_doc.get("opening_landmarks_world_m"):
            try:
                records.corner_points = plate_weld.opening_corners(reference_doc, square_only=True)
            except (TypeError, ValueError):
                pass
        if (position, reference) != length_reference:
            records.length = reference_doc.get("weld_length_mm")
            if records.length is None and reference_doc.get("scan"):
                geometry = plate_weld.load_scan_geometry(reference_doc["scan"]["folder"])
                records.length = geometry["specimen"].get("weld_length_mm")
        result_path = state.get("result")
        result = plate_weld.read_yaml(Path(result_path)) if result_path and Path(result_path).is_file() else {}
        records.result = result
        records.result_bevel = result.get("bevel_direction_world")
        if not records.result_bevel and (scan := result.get("rescan") or result.get("correction")):
            geometry = plate_weld.load_scan_geometry(scan["folder"])
            x = geometry["bevel_sign_w"] * geometry["frame"].w[0]
            records.result_bevel = "+X" if x > 0.0 else "-X"
        passes = scan_cycle_params.passes_for(position)
        reference_completed = int(reference_doc.get("completed_pass", 0))
        touch_number = (int(touch_text) if touch_text in tuple(map(str, passes))
                        else min(reference_completed + 1, passes[-1]))
        records.touch_number = touch_number
        bevel = state.get("bevel_direction_world", "-X" if position == "1G" else "선택")
        can_touch = records.corner_points is not None and bevel == reference_doc.get("bevel_direction_world")
        fit = _fit_from_state(state)
        per_pass = plate_weld.is_pass_corner_fit(fit)
        ready = records.ready
        touches = ()
        fit_status = "대기"
        if can_touch:
            try:
                touches = plate_weld.recorded_pass_ends(reference, touch_number)
            except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError):
                pass
            if per_pass:
                for k in fit["passes"]:
                    try:
                        plate_weld.fitted_pass_transform(reference, fit, position, k)
                    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError):
                        continue
                    ready.add(k)
                if touch_number in ready:
                    residual = fit["passes"][touch_number]["rms_mm"]
                    fit_status = f"저장됨 · RMS {residual:.2f} mm"
                elif touch_number in fit["passes"]:
                    fit_status = "재계산 필요"
            elif plate_weld.is_upper_corner_fit(fit):
                try:
                    plate_weld.fitted_upper_corner_transform(reference, fit)
                except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError):
                    fit_status = "재계산 필요"
                else:
                    ready.update(passes)
                    fit_status = "저장된 공통 보정"
        records.touches, records.fit_status = touches, fit_status
        completed = int(result.get("completed_pass", 0))
        try:
            for k, row in result.get("passes", {}).items():
                doc = plate_weld.read_yaml(plate_weld.check_record(row["file"]))
                recipe = row["recipe"]
                conditions = (f'{recipe["weld_current_raw"]} A / {recipe["weld_voltage_raw"] / 10:g} V / '
                              f'{recipe["weld_tcp_speed_mm_s"]:g} mm/s')
                if row.get("review"):
                    conditions += " · 검토 필요"
                elif completed < int(k) - 1:
                    conditions += " · 용접 전 계획점"
                for name, label in (("weld_start", "시작"), ("weld_end", "끝")):
                    pose = doc["poses"][name]["tcp_pose_world"]
                    xyz = " / ".join(f"{1000 * pose['position_m'][a]:.2f}" for a in "xyz")
                    quat = " / ".join(f"{pose['orientation_xyzw'][a]:.4f}" for a in "xyzw")
                    records.table_rows.append((f"P{k}", label, xyz, quat, conditions))
        except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as error:
            records.table_error = str(error)
        return records

    def _lock_controls(self):
        # One Tcl call also avoids yielding to the ROS threads between buttons.
        widgets = (*self.actions, self.length_box, self.position_box, self.pass_box, self.touch_pass_box,
                   self.bevel_box, self.basis_box, self.weld_arc_check)
        self.results.tk.call("apply", ("widgets", "foreach w $widgets {$w configure -state disabled}"),
                             tuple(map(str, widgets)))

    def refresh(self):
        if self.busy or self._completing:
            return
        self._refresh_generation += 1
        generation = self._refresh_generation
        position, touch_text = self.position.get(), self.touch_pass.get()
        length_reference = self._length_reference

        def read():
            try:
                return self._read_panel_records(position, touch_text, length_reference)
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
                return _PanelRecords(error=str(error))

        def show(data):
            if generation == self._refresh_generation and not self.busy:
                self._display_records(position, data)

        if getattr(self.host, "node", None) is None:
            # Initial construction precedes the ROS executor and the UI queue.
            show(read())
        else:
            self._lock_controls()
            threading.Thread(target=lambda: self.host.post(show, read()), daemon=True).start()

    def _display_records(self, position, data):
        self.state = data.state
        reference, reference_doc, corner_points = data.reference, data.reference_doc, data.corner_points
        result, result_bevel, result_path = data.result, data.result_bevel, self.state.get("result")
        if data.error:
            self.progress.set(data.error)
        elif (position, reference) != self._length_reference:
            self.active_length_mm = data.length
            if data.length is not None:
                self.length_mm.set(f"{data.length:g}")
            elif self._length_reference is None or self._length_reference[0] != position:
                self.length_mm.set(f"{specimen_spec()[0]['weld_length_mm']:g}")
            self._length_reference = (position, reference)
        default_bevel = "-X" if position == "1G" else "선택"
        bevel = self.state.get("bevel_direction_world", default_bevel)
        self.bevel_direction.set(bevel)
        basis = self.state.get("touch_basis", "EOAT")
        self.touch_basis.set(basis)
        has_bevel = bevel in WORLD_BEVEL_DIRECTIONS
        can_touch = corner_points is not None and bevel == reference_doc.get("bevel_direction_world")
        fit = self._selected_fit()
        per_pass = plate_weld.is_pass_corner_fit(fit)
        passes = scan_cycle_params.passes_for(position)
        valid_passes = [str(k) for k in passes]
        reference_completed = int(reference_doc.get("completed_pass", 0))
        saved_completed = reference_completed
        if (result.get("reference") or {}).get("path") == str(reference):
            saved_completed = max(reference_completed, int(result.get("completed_pass", 0)))
        touch_number = data.touch_number
        if self.touch_pass.get() != str(touch_number):
            self.touch_pass.set(str(touch_number))
        touches, ready, fit_status = data.touches, data.ready, data.fit_status
        fit_ready = bool(ready)
        result_matches = has_bevel and (result_bevel or default_bevel) == bevel
        if self.pass_number.get() not in valid_passes:
            next_pass = int(result.get("completed_pass", 0)) + 1
            self.pass_number.set(str(next_pass) if next_pass in result.get("passes", {}) else valid_passes[0])
        number = int(self.pass_number.get())
        matches_fit = result_matches and self._result_fit_matches(result, number) and (not per_pass or number in ready)
        route = self._route(position)
        route_ready = len(route) == 2 and all(p.is_file() for p in route)
        can_scan_opening = route_ready and number < passes[-1] - 1
        corner_text = ""
        if can_touch:
            tags = (f"{end} " + " / ".join(f"{value * 1000:.1f}" for value in point)
                    for end, point in zip(plate_weld.END_LABELS.values(), corner_points, strict=True))
            corner_text = "\n수직면 윗모서리 World (mm) · " + " · ".join(tags)
            if position == "3G":
                corner_text += "\n3G 용접 방향 · 시작은 아래, 끝은 위"
        self.state_text.set(f"{position} · C/D {'준비됨' if route_ready else '교시 필요'}"
                            f" · 기준 스캔 {'저장됨' if reference else '필요'}"
                            + (f" · {Path(reference_doc['scan']['folder']).name}" if reference_doc.get("scan") else "")
                            + (f" · 활성 기준 {self.active_length_mm:g} mm" if position == "1G" and reference and self.active_length_mm else "")
                            + (f" · P{reference_completed} 후 기준" if reference_completed else "")
                            + f" · {basis} P{touch_number} 터치 {len(touches)}/2 · 보정 {fit_status}"
                            + (" · " + " / ".join(f"P{k} {'✓' if k in ready else '대기'}" for k in passes)
                               if per_pass else "")
                            + (" · 플랜지 와이어는 URDF 공칭 18 mm 기준" if basis == "플랜지" else "")
                            + (f" · P{number} 용접 후 재스캔으로 기준 저장 가능"
                               if not fit_ready and can_scan_opening and not can_touch else "")
                            + (" · 선택한 베벨 방향으로 재스캔 필요" if result and has_bevel and not result_matches else "")
                            + (" · 보정 스캔 완료 후 패스 이동 가능" if self.state.get("rescan_seed") else "")
                            + ("\n" + " · ".join(result["passes"][number]["review"])
                               if result.get("passes", {}).get(number, {}).get("review") else "")
                            + corner_text
                            + (f"\n패스 결과 {(result.get('reference_fit') or {}).get('basis', 'EOAT')} · {result_path}"
                               if result else "")
                            + (" · 선택 보정으로 패스 생성 필요"
                               if number in result.get("passes", {}) and result_matches and not matches_fit else ""))
        selected = result.get("passes", {}).get(number)
        completed = int(result.get("completed_pass", 0))
        can_load = matches_fit and number in result.get("passes", {}) and not data.table_error
        can_move = can_load and selected and not selected.get("review")
        recent = result.get("rescan") or result.get("correction")
        can_rescan = any(k > number for k in ready) or (number == passes[-1] and fit_ready)
        enabled = dict.fromkeys(self.actions, True)
        enabled.update({
            self.fit_button: can_touch and touches == plate_weld.ENDS,
            self.saved_scan_button: per_pass and reference_doc.get("initial") and any(k > saved_completed for k in ready),
            self.reference_button: has_bevel,
            self.recent_reference_button: recent and result_matches,
            self.run_button: has_bevel and fit_ready and not (per_pass and reference_completed),
            self.load_button: can_load, self.view_button: self.view_plan, self.route_button: self.route_plan,
            self.rescan_button: has_bevel and (can_rescan or can_scan_opening),
            self.weld_button: can_move and number == completed + 1,
            self.weld_stop_button: self.weld_state is not None, self.weld_arc_check: True,
            self.length_box: position == "1G",
        })
        enabled.update(dict.fromkeys(self.endpoint_buttons, can_move))
        enabled.update(dict.fromkeys(self.touch_buttons.values(), can_touch))
        options = {str(w): ("-state", tk.NORMAL if ok else tk.DISABLED) for w, ok in enabled.items()}
        for box in (self.position_box, self.bevel_box, self.basis_box):
            options[str(box)] = ("-state", "readonly")
        for box in (self.pass_box, self.touch_pass_box):
            options[str(box)] = ("-state", "readonly", "-values", tuple(valid_passes))
        for end, button in self.touch_buttons.items():
            recorded = " ✓" if end in touches else ""
            options[str(button)] += ("-text", f"P{touch_number} 윗모서리 {plate_weld.END_LABELS[end]} 기록{recorded}")
        for button, label in zip(self.endpoint_buttons, ("시작점", "끝점"), strict=True):
            options[str(button)] += ("-text", f"P{number} {label}으로 이동")
        options[str(self.weld_button)] += ("-text", f"P{number} 실용접 실행")
        # Commit the validated control states in one Tk call.
        self.results.tk.call("apply", ("updates", "foreach row $updates {lassign $row w opts; $w configure {*}$opts}"),
                             tuple(options.items()))
        if data.table_rows != self._table_rows:
            self.results.delete(*self.results.get_children())
            for values in data.table_rows:
                self.results.insert("", tk.END, values=values)
            self._table_rows = data.table_rows
        preview = None
        if data.table_error:
            self.progress.set(data.table_error)
        elif matches_fit and selected and not selected.get("review"):
            layers = tuple(flag.get() for flag in self.preview_layers)
            preview = (position, number, bevel, result_path, selected["file"]["sha256"], layers)
        self._update_pass_preview(preview, result)

    def _release_scan_cloud(self):
        self._hold_scan_cloud = False
        self.refresh()

    def _update_pass_preview(self, key, result):
        if key is not None and not any(key[-1]):
            key = None
        node = getattr(self.host, "node", None)
        if node is None:
            return
        if getattr(self, "_hold_scan_cloud", False):
            # keep the scan's cloud; drop the stale pass layers and redraw them once the hold is released
            if self._pass_preview_key != "scan_cloud" and self._pass_viz is not None:
                self._pass_viz.clear_plate(keep_cloud=True)
            self._pass_preview_key = "scan_cloud"
            return
        if self._pass_preview_key == key:
            return
        previous = self._pass_preview_key
        self._pass_preview_key = key
        if self._pass_viz is not None and (key is None or not isinstance(previous, tuple) or key[:-1] != previous[:-1]):
            self._pass_viz.clear_plate()
        if key is None:
            return
        position, number, bevel, _, _, (sections, targets, raw, design) = key
        try:
            calib = self._sensor(position)["calib_file"]
            if self._pass_viz is None:
                self._pass_viz = PlatePassViz(node)
        except (OSError, KeyError, ValueError, RuntimeError, tk.TclError) as error:
            self._pass_preview_key = None
            self.host.error(f"평판 RViz · {error}")
            return

        viz, cached = self._pass_viz, self._pass_preview_data

        def publish(view, error=None):
            if self._pass_preview_key is not key:
                return
            if error is not None:
                self._pass_preview_key = None
                viz.clear_plate()
                self.host.error(f"평판 RViz · {error}")
                return
            preview, cache_key, geometry, cloud, has_sections = view
            viz.show_plate(position, number, preview, geometry, cloud if raw else None,
                           targets=targets, sections=sections, design=design)
            self._pass_preview_data = (cache_key, geometry, cloud, has_sections)
            if sections:
                self.host.log(f"평판 RViz · {position} P{number} · 처리 단면 {len(geometry.sections) // 2}개 선분")

        def prepare():
            if self._pass_preview_key is not key:
                return
            try:
                preview = plate_weld.pass_preview(result, calib, position, number, bevel_direction=bevel)
                transform = preview.transform
                cache_key = (preview.scan, tuple(tuple(preview.offsets[end]) for end in plate_weld.ENDS)
                             if preview.offsets is not None else (),
                             tuple(np.r_[transform.rotation.ravel(), transform.translation]) if transform is not None else ())
                available = (preview.scan / "scan.npz").is_file()
                if cached is not None and cached[0] == cache_key:
                    geometry, cloud, has_sections = cached[1:]
                else:
                    geometry, cloud, has_sections = None, None, False
                if geometry is None or (sections and not has_sections):
                    points = estimate_points(preview.scan) if sections and available else np.empty((0, 3))
                    geometry = preview_geometry(preview, points)
                    has_sections = sections
                if raw and available and cloud is None:
                    cloud = scan_cloud(preview.scan, node.get_clock().now().to_msg())
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, yaml.YAMLError) as error:
                self.host.post(publish, None, str(error))
                return
            self.host.post(publish, (preview, cache_key, geometry, cloud, has_sections))

        threading.Thread(target=prepare, daemon=True).start()

    def open_workpiece_view(self):
        if self._workpiece_rviz is not None and self._workpiece_rviz.poll() is None:
            self.progress.set("시편 좌표계 RViz가 열려 있습니다.")
            return
        config = Path(__file__).resolve().parents[3] / "construct_moveit_config/config/plate_workpiece.rviz"
        try:
            if not config.is_file():
                from ament_index_python.packages import get_package_share_directory

                config = Path(get_package_share_directory("construct_moveit_config")) / "config/plate_workpiece.rviz"
            if not config.is_file():
                raise FileNotFoundError(config)
            self._workpiece_rviz = subprocess.Popen(
                ["rviz2", "-d", str(config), "--ros-args", "-r", "__node:=plate_workpiece_rviz"],
                stdin=subprocess.DEVNULL,
            )
        except (OSError, ValueError, LookupError) as error:
            self._say(f"시편 좌표계 창 · {error}", failed=True)

    def close_workpiece_view(self):
        if self._workpiece_rviz is not None and self._workpiece_rviz.poll() is None:
            self._workpiece_rviz.terminate()

    def _say(self, text, failed=False):
        self.progress.set(text)
        (self.host.error if failed else self.host.log)(f"평판 자율용접 · {text}")

    def _set_busy(self, busy, scan=False, endpoint_move=False):
        self.busy = busy
        self.endpoint_move_active = busy and endpoint_move
        if scan or endpoint_move:
            self.sensing._set_busy(busy)
        if scan:
            self.host.scanner_connection_panel._set_busy(busy)
        self.stop_button.configure(state=tk.NORMAL if busy and scan else tk.DISABLED)
        self.weld_stop_button.configure(state=tk.NORMAL if self.weld_state is not None else tk.DISABLED)
        if busy:
            self._refresh_generation += 1
            self._lock_controls()
        else:
            self.refresh()

    def _other_work(self):
        host = self.host
        hbeam = getattr(host, "hbeam_sensing_panel", None)
        seq = getattr(host, "hbeam_sequence_panel", None)
        if getattr(hbeam, "command", None) is not None or getattr(seq, "active", False):
            return "진행 중인 H형강 작업을 먼저 종료하세요."
        for name in ("multipass_1g_steps_panel", "multipass_3g_steps_panel"):
            panel = getattr(host, name, None)
            if getattr(panel, "busy", False) or getattr(getattr(panel, "auto", None), "active", False):
                return "진행 중인 평판 멀티패스 작업을 먼저 종료하세요."
        if host.sequence_running or host.seam_auto_running or host.node.active_motion_goal is not None:
            return "진행 중인 로봇 작업을 먼저 종료하세요."
        if self.sensing.busy or self.sensing.estimating or self.sensing.capturing:
            return "진행 중인 스캔 또는 추정을 먼저 종료하세요."
        return None

    def _worker(self, work, complete, *, scan=False, endpoint_move=False):
        state_file = self._state_path(self.position.get())

        def run():
            try:
                result = work()
                # Merge completion into the latest persisted teaching state.
                state = plate_weld.read_yaml(state_file) if state_file.is_file() else {}
            except Exception as error:
                self.host.post(done, None, None, str(error))
            else:
                self.host.post(done, result, state, None)

        def done(result, state, error):
            self.active_scan = None
            self._completing = True
            try:
                self._set_busy(False, scan, endpoint_move)
                if error:
                    self._say(error, failed=True)
                else:
                    self.state = state
                    complete(result)
            except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as failure:
                self._say(str(failure), failed=True)
            finally:
                self._completing = False
                self.refresh()

        self._set_busy(True, scan, endpoint_move)
        threading.Thread(target=run, daemon=True).start()

    def _save(self, position, new_state):
        new_state = dict(new_state)
        new_state.pop("landmark", None)
        if self.position.get() == position:
            direction = self.bevel_direction.get()
            if direction in WORLD_BEVEL_DIRECTIONS:
                new_state["bevel_direction_world"] = direction
            basis = self.touch_basis.get()
            if basis in plate_weld.TOUCH_BASES:
                new_state["touch_basis"] = basis
        atomic_yaml(self._state_path(position), new_state)
        if self.position.get() == position:
            self.state = new_state
        self.refresh()

    def _sensor(self, position):
        sensor = self.sensing._sensor()
        if position == "3G":
            sensor["calib_file"] = str(kiro_calib_path_3g())
        sensor["calib_file"] = str(Path(sensor["calib_file"]).expanduser().resolve(strict=True))
        return sensor

    def plan_scan_view(self, execute=False):
        if self.busy:
            return
        reason = self._other_work() or self.sensing._motion_blocker(check_live=False)
        if reason:
            self._say(reason, failed=True)
            return
        position = self.position.get()
        node = self.host.node
        if execute and (not self.view_plan or position != self.view_plan[0]):
            return
        previous = self.view_plan
        if execute and not messagebox.askyesno(
            "추천 자세 이동", f"RViz에서 확인한 스캔 자세로 오른팔을 이동합니다.\n{previous[3]}",
            parent=self.host.root,
        ):
            return
        self.view_plan = None
        scale = max(0.01, min(1.0, float(self.host.velocity_percent.get()) / 100.0))
        try:
            calib = self._sensor(position)["calib_file"]
        except (OSError, ValueError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            names, joints, tcp, _ = node.capture_measured_teaching_snapshot(plate_weld.GROUP, "plate_scan_view")
            if execute:
                _, step, previous_q, _ = previous
                if max(abs(a - b) for a, b in zip(joints, previous_q)) > 0.01:
                    raise ValueError("계획 이후 로봇 자세가 바뀌었습니다. 추천 자세를 다시 계획하세요.")
                ok, message = node.run_sequence_named_pose(step, True)
                if not ok:
                    raise ValueError(message)
                return previous

            description = node.__dict__.get("_robot_description_xml") or fetch_robot_description(node)
            errors = []
            route = self._taught_route(position)
            if not all(path.is_file() for path in route):
                route = None
            for target in plate_weld.recommended_scan_poses(position, tcp, calib, description, route=route):
                step = dict(planning_group=plate_weld.GROUP, joint_names=names, positions=joints,
                            tcp_pose=target, pose_name="plate_scan_view", pose_label=f"{position} 추천 스캔 자세",
                            velocity_scale=scale)
                try:
                    step["positions"] = node._cleaner_corrected_joint_target(step, target)
                except RuntimeError as error:
                    errors.append(str(error))
                    continue
                ok, message = node.run_sequence_named_pose(step, False)
                if ok:
                    delta = [(getattr(target.position, axis) - getattr(tcp.position, axis)) * 1000 for axis in "xyz"]
                    travel = "현재 TCP 기준 " + " / ".join(f"{axis} {d:+.0f}" for axis, d in zip("XYZ", delta)) + " mm"
                    return (position, step, joints, travel)
                errors.append(message)
            raise ValueError(f"현재 위치 주변에서 추천 자세로 전환할 수 없습니다. {errors[0]} · "
                             "토치와 가드에 여유를 두고 스캐너 쪽 위치를 조그한 뒤 다시 계획하세요.")

        def complete(plan_):
            if not execute:
                self.view_plan = plan_
                self.refresh()
            angle = plate_weld.scan_view(position)["simulation"]["ray_angle_from_normal_deg"]
            self._say(f"{position} · {'도착 · 현재 자세로 C/D 교시' if execute else 'RViz에서 추천 자세 확인'}"
                      f" · 광축 기울기 {angle:g}° (가상 판 기준) · 실제 거리와 홈 단면은 실시간 프로파일에서 확인"
                      + (f" · {plan_[3]}" if not execute else ""))

        self._worker(work, complete)

    def plan_initial_route(self):
        if self.busy:
            return
        if reason := self._other_work() or self.sensing._motion_blocker(check_live=False):
            self._say(reason, failed=True)
            return
        position = self.position.get()
        node = self.host.node
        self.route_plan = None
        try:
            calib = self._sensor(position)["calib_file"]
            source = self._taught_route(position)
            if not all(path.is_file() for path in source):
                raise ValueError("스캔 자세 C와 D를 먼저 교시하세요.")
            scale = float(self.host.velocity_percent.get()) / 100.0
            speed = float(self.sensing.scan_speed_mm_s.get()) / 1000.0
            if not 0.0001 <= speed <= .5 or not 0.0 < scale <= 1.0:
                raise ValueError("Scan 탭 속도와 로봇 속도 비율을 확인하세요.")
        except (OSError, ValueError, tk.TclError) as error:
            self.refresh()
            self._say(str(error), failed=True)
            return

        def work():
            source_records = [plate_weld.file_record(path) for path in source]
            scan_c, scan_d = (load_scan_pose(path) for path in source)
            tilt = 90.0 if position == "3G" else MAX_1G_SEAM_TILT_DEG
            _, _, change = check_scan_line(scan_c, scan_d, max_tilt_deg=tilt)
            if change > MAX_SCAN_ORIENTATION_CHANGE_DEG:
                raise ValueError("스캔 자세 C와 D의 각도를 맞춰 다시 교시하세요.")
            c, d = scan_c.tcp, scan_d.tcp
            d.orientation = c.orientation
            names, joints, _, _ = node.capture_measured_teaching_snapshot(plate_weld.GROUP, "plate_initial_route")
            step = dict(planning_group=plate_weld.GROUP, joint_names=names, positions=joints,
                        pose_name="plate_initial_c", pose_label=f"{position} 교시 C 접근",
                        tcp_pose=c, plate_joint_path=True, use_joint_planning=True, velocity_scale=scale)
            q_c = node._closest_corrected_joint_target(dict(step, plate_ik_seed=scan_c.positions), c)
            ok, detail = node.run_sequence_named_pose(dict(step, positions=q_c), False)
            if not ok:
                raise ValueError(f"C 접근 계획 실패 · {detail}")
            q_d = node._closest_corrected_joint_target(dict(step, positions=q_c, plate_ik_seed=scan_d.positions), d)
            for start, end, seed in ((c, d, q_c), (d, c, q_d)):
                ok, detail = node.run_sequence_cartesian_motion(
                    dict(planning_group=plate_weld.GROUP, points=named_tcp_linear_waypoints(start, end),
                         interpolation_step=.002, velocity_scale=scale, tcp_speed_m_s=speed,
                         linear_motion_profile=True, start_joint_positions=seed, plate_joint_path=True), False)
                if not ok:
                    raise ValueError(f"C/D 왕복 계획 실패 · {detail}")
            return (position, names, (c, d), (q_c, q_d), plate_weld.file_record(calib), source_records)

        def complete(result):
            self.route_plan = result
            self.refresh()
            self._say(f"{position} · C 접근과 C/D 왕복 계획 통과 · RViz에서 홈 양 끝을 지나는지 확인 후 저장")

        self._worker(work, complete)

    def save_initial_route(self):
        if self.busy or self.route_plan is None:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position, names, poses, joints, calibration, source_records = self.route_plan
        if position != self.position.get() or not messagebox.askyesno(
                "초기 C/D 저장", "계획한 경로로 새 기준 스캔을 준비합니다. 기존 기준 스캔과 터치 연결을 갱신합니다.",
                parent=self.host.root):
            return
        try:
            if plate_weld.file_record(self._sensor(position)["calib_file"]) != calibration:
                raise ValueError("레이저 캘리브레이션이 변경됐습니다. 교시 C/D를 다시 계획하세요.")
            for record in source_records:
                plate_weld.check_record(record)
            folder = plate_weld.new_work_dir(plate_weld.work_dir(position), "initial_")
            paths = [folder / f"scan_{end}.yaml" for end in "CD"]
            for path, pose, seed in zip(paths, poses, joints):
                save_initial_state_yaml(path, plate_weld.GROUP, names, seed, pose,
                                        {"kind": "plate_taught_scan_route", "calibration": calibration})
            self.route_plan = None
            self._save(position, {"initial_route": [str(path) for path in paths], "initial_calibration": calibration,
                                  "initial_route_source": "taught_cd"})
            self._say(f"{position} · 초기 C/D 저장 · 기준 스캔을 실행하세요.")
        except (OSError, ValueError, KeyError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)

    def move_teaching_posture(self, number, end):
        if self.busy:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position = self.position.get()
        label = f"{position} P{number} {plate_weld.END_LABELS[end]} 용접 자세"
        if self.host._keyboard_off_then(lambda: self.move_teaching_posture(number, end), label):
            return
        if reason := self.sensing._motion_blocker(check_live=False):
            self._say(reason, failed=True)
            return
        node = self.host.node
        reference = self._record_path("reference")
        try:
            scale = max(.01, min(1., float(self.host.velocity_percent.get()) / 100.))
            calib = self._sensor(position)["calib_file"] if reference else None
        except (OSError, ValueError, KeyError, TypeError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def preview():
            posture = plate_weld.taught_postures(position, (number,))[number]
            source = plate_weld.file_record(posture["source"])
            reference_record = None
            if reference:
                reference_record = plate_weld.file_record(reference)
                doc, geometry = plate_weld.validate_reference(Path(reference), calib, position)
                section = plate_weld.plate_section_registration(geometry) if doc.get("opening_landmarks_world_m") else None
                plate_weld.retarget_orientations(position, {number: posture}, geometry,
                                                weld_direction=doc["weld_direction"], plate_section=section)
            _, joints, current, _ = node.capture_measured_teaching_snapshot(plate_weld.GROUP, f"plate_p{number}_view")
            target = copy.deepcopy(current)
            pose_name = "weld_start" if end == "start" else "weld_end"
            for axis, value in zip("xyzw", posture["states"][pose_name]["orientation_xyzw"], strict=True):
                setattr(target.orientation, axis, float(value))
            if quaternion_angular_distance(current.orientation, target.orientation) < math.radians(.1):
                return None
            step = dict(planning_group=plate_weld.GROUP, points=named_tcp_linear_waypoints(current, target),
                        interpolation_step=.002, velocity_scale=scale, path_kind=label, start_joint_positions=joints,
                        plate_p1_posture=True, touch_guard=True, reuse_approved_plan=True)
            ok, message = node.run_sequence_cartesian_motion(step, False)
            if not ok:
                raise ValueError(f"{label} 계획 실패 · {message}")
            return step, joints, source, reference_record

        def confirm(plan):
            if plan is None:
                self._say(f"{label} · 현재 토치 각도가 일치합니다.")
                return
            step, start_joints, source, reference_record = plan
            self._say(f"{label} · RViz에서 전환 경로 확인")
            if not messagebox.askyesno(
                    f"P{number} 자세로 전환",
                    f"{label}로 회전합니다. RViz 경로를 보고 토치와 가드의 실제 치구 간격을 확인하세요.",
                    parent=self.host.root):
                return
            if reason := self._other_work() or self.sensing._motion_blocker(check_live=False):
                self._say(reason, failed=True)
                return

            def execute():
                plate_weld.check_record(source)
                if reference_record is not None:
                    plate_weld.validate_reference(plate_weld.check_record(reference_record), calib, position)
                _, current_joints, _, _ = node.capture_measured_teaching_snapshot(plate_weld.GROUP, f"plate_p{number}_move")
                if max(abs(a - b) for a, b in zip(current_joints, start_joints, strict=True)) > .01:
                    raise ValueError(f"계획 이후 로봇 자세가 바뀌었습니다. P{number} 자세를 다시 계획하세요.")
                ok, message = node.run_sequence_cartesian_motion(step, True)
                if not ok:
                    raise ValueError(f"{label} 이동 실패 · {message}")

            self._worker(execute, lambda _: self._say(f"{label} 도착 · 조그로 선택한 윗모서리에 맞춘 뒤 기록하세요."))

        self._worker(preview, confirm)

    def use_recent_reference(self):
        result = self._record_path("result")
        if self.busy or result is None:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position, direction = self.position.get(), self.bevel_direction.get()
        try:
            calib = self._sensor(position)["calib_file"]
            world_bevel_axis(direction)
            if position == "1G":
                plate_length_mm(self.length_mm.get(), reference=self.active_length_mm)
        except (OSError, ValueError, KeyError, TypeError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return
        if not messagebox.askyesno("최근 스캔을 기준으로 저장",
                                   "시편이 최근 스캔 당시 위치일 때 사용하세요.\n"
                                   "현재 배치에서 윗모서리 양끝을 새로 기록합니다.", parent=self.host.root):
            return

        def work():
            folder = plate_weld.new_work_dir(plate_weld.work_dir(position), "reference_")
            return plate_weld.reference_from_recent_scan(folder, Path(result), calib, position, direction)

        def complete(path):
            state = {key: value for key, value in self.state.items() if key not in ("fit", "pass_fits", "result", "rescan_seed")}
            self.pass_number.set("1")
            self.touch_pass.set("")
            self._save(position, {**state, "reference": str(path)})
            self._say(f"{position} 최근 보정 스캔을 기준으로 저장했습니다. 같은 배치에서 수직벽 윗모서리의 양끝을 기록하세요.")

        self._worker(work, complete)

    def capture_pose(self, target):
        if self.busy:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position = self.position.get()
        node = self.host.node
        root = plate_weld.work_dir(position)
        is_touch = target in plate_weld.ENDS
        reference = self._record_path("reference")
        if is_touch and not reference:
            return
        bevel_direction = self.bevel_direction.get()
        try:
            number = int(self.touch_pass.get()) if is_touch else None
            calib = self._sensor(position)["calib_file"] if is_touch else None
        except (OSError, ValueError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            capture_label = f"p{number}_square_top_{target}" if is_touch else target
            if is_touch:
                ref = Path(reference)
                doc, geometry = plate_weld.validate_reference(ref, calib, position)
                if doc.get("bevel_direction_world") != bevel_direction:
                    raise ValueError("기준 스캔과 같은 베벨 방향을 선택하세요.")
                postures = plate_weld.taught_postures(position, (number,))
                posture = plate_weld.file_record(postures[number]["source"])
                plate_weld.retarget_orientations(position, postures, geometry, weld_direction=doc["weld_direction"],
                                                plate_section=plate_weld.plate_section_registration(geometry))
            names, joints, tcp, provenance = node.capture_measured_teaching_snapshot(
                plate_weld.GROUP, f"plate_{position}_{capture_label}")
            if not is_touch:
                save_initial_state_yaml(root / f"scan_{target}.yaml", plate_weld.GROUP, names, joints, tcp, provenance)
                return target
            flange = node._fk_pose_for_joints(plate_weld.GROUP, names, joints, tip_link=plate_weld.FLANGE_LINK)
            plate_weld.check_record(posture)
            pose_name = "weld_start" if target == "start" else "weld_end"
            expected = postures[number]["states"][pose_name]["orientation_xyzw"]
            _, actual = plate_weld.tcp_arrays(tcp)
            angle = math.degrees(2.0 * math.acos(min(1.0, abs(float(actual @ expected)))))
            return plate_weld.record_pass_touch(ref, number, target, tcp, flange, posture), angle

        def complete(value):
            state = dict(self.state)
            state.pop("fit", None)
            if is_touch:
                state["pass_fits"] = {basis: {k: fit for k, fit in fits.items() if k != number}
                                      for basis, fits in state.get("pass_fits", {}).items()}
                tip, angle = value
                point = " / ".join(f"{v * 1000:.2f}" for v in tip)
                label = (f"P{number} 수직면 윗모서리 {plate_weld.END_LABELS[target]} · {point} mm"
                         f" · 교시 자세와 {angle:.1f}° 차이")
            else:
                self.view_plan = None
                self.route_plan = None
                for key in ("reference", "initial_route", "initial_calibration", "initial_route_source",
                            "pass_fits", "result", "rescan_seed"):
                    state.pop(key, None)
                label = f"스캔 자세 {target}"
            self._save(position, state)
            self._say(f"{position} · {label} 기록 저장")

        self._worker(work, complete)

    def fit(self):
        if self.busy:
            return
        position = self.position.get()
        bevel_direction = self.bevel_direction.get()
        basis = self.touch_basis.get()
        try:
            number = int(self.touch_pass.get())
            ref = Path(self.state["reference"])
            calib = self._sensor(position)["calib_file"]
        except (OSError, ValueError, KeyError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            reference, detail = plate_weld.validate_reference(ref, calib, position)
            if reference.get("bevel_direction_world") != bevel_direction:
                raise ValueError("기준 스캔과 같은 베벨 방향에서 보정을 계산하세요.")
            return plate_weld.fit_pass_corners(ref, reference, detail, number, basis)

        def complete(fit):
            state = dict(self.state)
            state.pop("fit", None)
            fits = dict(state.get("pass_fits", {}))
            fits[basis] = {**fits.get(basis, {}), number: fit}
            self._save(position, {**state, "pass_fits": fits})
            self._say(f"{position} P{number} {basis} 보정 저장 · RMS {fit['rms_mm']:.2f} mm")

        self._worker(work, complete)

    def generate_from_reference(self):
        if self.busy:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position, bevel = self.position.get(), self.bevel_direction.get()
        try:
            ref = Path(self.state["reference"])
            if position == "1G":
                plate_length_mm(self.length_mm.get(), reference=self.active_length_mm)
            calib = self._sensor(position)["calib_file"]
            fit = self._selected_fit()
            if not plate_weld.is_pass_corner_fit(fit):
                raise ValueError("선택한 기준의 패스별 2점 보정을 계산하세요.")
            conditions = self._conditions(position)
            seed = self.state.get("result") or self.state.get("rescan_seed")
            previous = Path(seed) if seed else None
        except (OSError, ValueError, KeyError, TypeError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            reference, _ = plate_weld.validate_reference(ref, calib, position)
            options = dict(check_cancel=lambda: None, reference_fit=fit, bevel_direction=bevel)
            prior = plate_weld.read_yaml(previous) if previous is not None and previous.is_file() else {}
            completed = int(reference.get("completed_pass", 0))
            last_scan = None
            if prior.get("reference") == plate_weld.file_record(ref):
                last = int(prior.get("completed_pass", 0))
                if last >= completed:
                    completed, last_scan = last, previous
            if completed >= scan_cycle_params.passes_for(position)[-1]:
                raise ValueError("저장된 스캔에서 남은 용접 패스를 확인하세요.")
            folder = plate_weld.new_work_dir(plate_weld.work_dir(position), "run_")
            if completed:
                return plate_weld.run_rescan(folder, last_scan, calib, position, completed, None, reference_path=ref,
                                             conditions=conditions, **options)
            return plate_weld.run_production(folder, ref, calib, position, conditions, None,
                                             saved_result=last_scan, **options)

        def complete(path):
            result = plate_weld.read_yaml(path)
            self.pass_number.set(str(min(result["passes"])))
            self._save(position, {**self.state, "result": str(path)})
            self._say(f"{position} {fit['basis']} · 저장된 보정 스캔으로 패스 생성 · {path}")

        self._worker(work, complete)

    def _conditions(self, position):
        host = self.host
        panel = host.scan_cycle_params_3g_panel if position == "3G" else host.scan_cycle_params_panel
        params = panel.params()
        if host.welding_position == position:
            recipe = host.welding_tasks.values()
        elif saved := host.welding_tasks.states.get(position):
            recipe = saved["values"]
        else:
            settings = task_config_directory(position) / "task_settings.yaml"
            recipe = plate_weld.read_yaml(settings)["values"]
        common = {name: value for name, value in recipe.items()
                  if name.startswith(("weld_", "weave_")) and name in host.welding_tasks.variables
                  and name != "weld_3g_enabled"}
        return {k: {**common, **scan_cycle_params.welding_tab_values(params, k, position)}
                for k in scan_cycle_params.passes_for(position)}

    def _check_cancel(self):
        if self.cancelled.is_set():
            raise RuntimeError("운전자가 평판 작업을 중단했습니다.")

    def start_scan(self, reference=False, *, after_pass=False):
        if self.busy:
            return
        position = self.position.get()
        blocker = self._other_work() or self.sensing._motion_blocker(check_live=True)
        if blocker:
            self._say(blocker, failed=True)
            return
        try:
            bevel_direction = self.bevel_direction.get()
            world_bevel_axis(bevel_direction)
            sensor = self._sensor(position)
            speed = float(self.sensing.scan_speed_mm_s.get()) / 1000.0
            scale = float(self.host.velocity_percent.get()) / 100.0
            if not 0.0001 <= speed <= .5 or not 0.0 < scale <= 1.0:
                raise ValueError("Scan 탭 속도와 로봇 속도 비율을 확인하세요.")
            tilt = 90.0 if position == "3G" else MAX_1G_SEAM_TILT_DEG
            passes = scan_cycle_params.passes_for(position)
            last_pass = passes[-1]
            completed = int(self.pass_number.get()) if after_pass else None
            if after_pass and completed not in passes:
                raise ValueError("용접이 완료된 패스를 선택하세요.")
            prior_record = None
            resume_from_teaching = False
            save_reference = reference
            baseline = Path(self.state["reference"]) if self.state.get("reference") else None
            reference_fit = self._selected_fit()
            if not reference:
                try:
                    if baseline is None:
                        raise ValueError("기준 스캔을 먼저 저장하세요.")
                    if plate_weld.is_pass_corner_fit(reference_fit):
                        if not after_pass and plate_weld.read_yaml(baseline).get("completed_pass"):
                            raise ValueError("이 기준은 용접 후 스캔입니다. 완료 패스를 선택해 재스캔하세요.")
                        remaining = tuple(k for k in passes if not after_pass or k > completed)
                        ready = tuple(k for k in remaining if k in reference_fit["passes"])
                        if remaining and not ready:
                            raise ValueError(f"P{remaining[0]}부터 필요한 패스의 수직벽 2점 보정을 계산하세요.")
                        for k in ready:
                            plate_weld.fitted_pass_transform(baseline, reference_fit, position, k)
                    else:
                        plate_weld.fitted_upper_corner_transform(baseline, reference_fit)
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
                    if not after_pass or completed >= last_pass - 1 or any(self.state.get("pass_fits", {}).values()):
                        raise
                    save_reference = True
            length = plate_length_mm(self.length_mm.get()) if position == "1G" else None
            if save_reference:
                route = self._route(position)
                if len(route) != 2 or not all(path.is_file() for path in route):
                    raise ValueError("스캔 자세 C와 D를 먼저 교시하세요.")
                if self.state.get("initial_route_source") == "taught_cd":
                    if plate_weld.file_record(sensor["calib_file"]) != self.state["initial_calibration"]:
                        raise ValueError("레이저 캘리브레이션이 변경됐습니다. 교시 C/D를 다시 계획하세요.")
                check_scan_line(*(load_scan_pose(path) for path in route), max_tilt_deg=tilt)
                direction = self.sensing.weld_direction.get()
            elif after_pass:
                baseline_doc, baseline_geometry = plate_weld.validate_reference(baseline, sensor["calib_file"], position)
                seed = self.state.get("result") or self.state.get("rescan_seed")
                previous = Path(seed) if seed else None
                previous_result = plate_weld.read_yaml(previous) if previous and previous.is_file() else {}
                if not previous_result:
                    previous = None
                prior_record, _ = plate_weld.resume_scan_seed(baseline_doc, baseline, position, previous_result)
                direction = baseline_doc["weld_direction"]
                remaining = tuple(k for k in passes if k > completed)
                resume_from_teaching = not plate_weld.has_rescan_history(previous_result, baseline, position,
                                                                        completed, remaining)
                if resume_from_teaching:
                    conditions = self._conditions(position) if remaining else None
            else:
                conditions = self._conditions(position)
                baseline_doc, baseline_geometry = plate_weld.validate_reference(baseline, sensor["calib_file"], position)
                direction = baseline_doc["weld_direction"]
            if length is not None and not save_reference:
                plate_length_mm(length, reference=baseline_geometry.get("specimen", {}).get("weld_length_mm"))
        except (OSError, ValueError, KeyError, TypeError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)
            return
        title = (f"P{completed} 용접 후 1차·보정 스캔" if after_pass else
                 "기준 1차·보정 스캔" if reference else "1차 스캔 → 보정 스캔")
        prompt = ""
        if after_pass:
            if save_reference:
                prompt = f"P{completed} 용접 후 홈 입구로 기준을 저장합니다. 스캔 뒤 수직벽 윗모서리의 양끝을 기록합니다.\n"
            else:
                prompt = ("마지막 패스까지 용접한 시편의 스캔 결과를 저장합니다.\n" if completed == last_pass else
                          f"P{completed}까지 용접이 완료된 시편에서 P{completed + 1}을 준비합니다.\n")
        if length is not None:
            prompt += f"시편 설계 길이 {length:g} mm\n"
        if not messagebox.askyesno(title, prompt + f"{position} {title} · 베벨 World {bevel_direction}\n"
                                  "로봇이 움직입니다.\n"
                                  "토치를 시편에서 충분히 떨어뜨린 뒤 진행하세요.", parent=self.host.root):
            return
        self.cancelled.clear()
        root = plate_weld.work_dir(position)
        direct = self.sensing._ensure_direct()
        show_raw = self.preview_layers[2].get()
        if show_raw:
            self._hold_scan_cloud = True
            self._update_pass_preview(None, {})
        self.active_scan = direct
        initial_workspace = first_raw = None
        first_after_pass_scan = None

        def capture(stage, paths, aligned):
            nonlocal first_after_pass_scan, first_raw
            self._check_cancel()
            prior_scan = first_after_pass_scan
            if prior_scan is None and prior_record is not None:
                prior_scan = plate_weld.verify_scan(prior_record)
            scan_label = "보정 스캔" if stage.endswith("correction") else "1차 스캔"
            recordings = (folder if save_reference else baseline.parent) / "recordings"
            transient = position == "1G" and stage.endswith("initial")
            reply = direct.run(start_path=paths[0], end_path=paths[1], clearance_m=0., tcp_speed_m_s=speed,
                               velocity_scale=scale, sensor=dict(sensor, out_root=str(initial_workspace if transient else recordings)),
                               on_progress=lambda msg: self.progress.set(f"{title} · {scan_label} · {msg}"),
                               on_finished=None, return_pass=True, max_tilt_deg=tilt, resolve_start_ik=aligned,
                               cancel_requested=self.cancelled.is_set, plate_joint_path=True,
                               extra_meta={"task": position, "purpose": f"plate_{stage}", "show_raw_preview": show_raw,
                                           **({"weld_length_mm": length} if length is not None else {})})
            self._check_cancel()
            scan = reply.get("folder")
            if reply["status"] != "OK" or not scan:
                raise RuntimeError(f"{stage} · {reply['message']}")
            retained_initial = None
            if first_raw is not None and stage.endswith("correction"):
                retained_initial = plate_weld.retain_initial_inference(first_raw, Path(scan) / "initial_inference")
                if after_pass:
                    prior_scan = retained_initial
            if times := reply.get("postprocess_s"):
                self.host.post(self.host.log, f"{position} {stage} · 센서 복구 {times['sensor_restore']:.2f}s · "
                               f"TF 및 RViz {times['tf_and_preview']:.2f}s · 저장 {times['archive']:.2f}s")
            travel = uphill_direction(scan) if position == "3G" else direction
            if position == "3G" and not save_reference and travel != direction:
                raise ValueError(f"{stage} · 기준과 스캔 방향이 다릅니다.")
            started = perf_counter()
            self.host.post(self.progress.set, f"{title} · {scan_label} · 스캔 범위 검사 및 끝점 계산")
            cap_pass = last_pass if after_pass and completed >= last_pass - 1 else None
            result = run_estimate("kiro", scan, calib_file=sensor["calib_file"], weld_direction=travel,
                                  check_coverage=True, post_weld_reference=prior_scan, cap_pass=cap_pass,
                                  bevel_direction=bevel_direction, post_weld_opening=after_pass and prior_scan is None,
                                  on_line=lambda line: self.host.post(self.progress.set, f"{scan_label} · {line}"))
            if result.get("status") != "OK":
                raise ValueError(f"{stage} · 스캔 분석 실패 · {result.get('message')} · {scan}")
            if result["groove"].get("bevel_side_conflict"):
                self.host.post(self.host.log, f"{position} {stage} · 관측한 홈 벽이 고정한 베벨 방향과 다릅니다.")
            if times := result.get("timings_s"):
                self.host.post(self.host.log, f"{position} {stage} · 분석 {perf_counter() - started:.2f}s · "
                               f"로딩 {times['load']:.2f}s · 범위 검사 {times['coverage']:.2f}s · 끝점 계산 {times['fit']:.2f}s")
            self._check_cancel()
            if stage.endswith("correction"):
                next_step = "기준스캔 정합 및 저장" if save_reference else "교시 기준 정합 및 패스 생성"
                self.host.post(self.progress.set, f"{title} · 스캔 분석 완료 · {next_step}")
            if transient:
                first_raw = Path(scan)
            elif retained_initial is not None and after_pass:
                plate_weld.save_initial_end_features(first_raw, retained_initial, Path(scan))
            if after_pass and first_after_pass_scan is None:
                first_after_pass_scan = scan
            return scan

        def work():
            nonlocal initial_workspace
            with (TemporaryDirectory(prefix="plate-initial-", dir="/dev/shm") if position == "1G"
                  else nullcontext()) as initial_workspace:
                try:
                    return run_pair()
                except Exception:
                    kept = plate_weld.keep_failed_initial_scans(initial_workspace, root)
                    if kept is not None:
                        self.host.post(self.host.log, f"평판 자율용접 · 실패한 1차 스캔 보관 · {kept}")
                    raise

        def run_pair():
            nonlocal folder
            folder = plate_weld.new_work_dir(root, "reference_" if save_reference else "run_")
            if save_reference:
                saved = []
                for name, path in zip("CD", route):
                    copy = folder / f"scan_{name}.yaml"
                    copy.write_bytes(path.read_bytes())
                    saved.append(copy)
                return plate_weld.run_reference(folder, saved, sensor["calib_file"], position, direction, capture,
                                                check_cancel=self._check_cancel, bevel_direction=bevel_direction,
                                                completed_pass=completed)
            if after_pass:
                resume_args = {"reference_path": baseline, "conditions": conditions} if resume_from_teaching else {}
                return plate_weld.run_rescan(folder, previous, sensor["calib_file"], position, completed, capture,
                                             check_cancel=self._check_cancel, reference_fit=reference_fit,
                                             bevel_direction=bevel_direction, **resume_args)
            return plate_weld.run_production(folder, baseline, sensor["calib_file"], position, conditions, capture,
                                             check_cancel=self._check_cancel, reference_fit=reference_fit,
                                             bevel_direction=bevel_direction)

        def complete(path):
            self._hold_scan_cloud = False      # the new pass result shows its own scan cloud and sections
            state = {key: value for key, value in self.state.items() if key != "rescan_seed"}
            if save_reference:
                self.pass_number.set(str(completed or 1))
                self.touch_pass.set("")
                state.pop("fit", None)
                state.pop("pass_fits", None)
                state.pop("result", None)
                self._save(position, {**state, "reference": str(path)})
                label = f"P{completed} 후 기준" if after_pass else "기준"
                self._say(f"{position} {label} 보정 스캔 저장 · 같은 배치에서 패스 자세별 수직벽 윗모서리 양끝을 기록하세요.")
            elif after_pass:
                if completed < last_pass:
                    self.pass_number.set(str(completed + 1))
                self._save(position, {**state, "result": str(path)})
                detail = "남은 패스 갱신" if completed < last_pass else "용접 후 결과 저장"
                self._say(f"{position} P{completed} 후 보정 스캔 완료 · {detail} · {path}")
            else:
                self.pass_number.set("1")
                self._save(position, {**state, "result": str(path)})
                self._say(f"{position} 양 끝 패스 자세 생성 완료 · {path.parent / 'passes'}")

        folder = None
        if self.state.get("result") or ((save_reference or not after_pass) and self.state.get("rescan_seed")):
            state = {key: val for key, val in self.state.items() if key not in ("result", "rescan_seed")}
            # A rescan can move the specimen frame. Only its completed result may enable pass motion.
            if after_pass and not save_reference and previous is not None:
                state["rescan_seed"] = str(previous)
            self._save(position, state)
        self._worker(work, complete, scan=True)

    def cancel(self):
        if self.weld_state is not None:
            self.cancelled.set()
        elif self.endpoint_move_active:
            self.cancelled.set()
            self.host.node.cancel_active_motion()
            self._say("패스 끝점 이동 중단 요청")
        elif self.active_scan is not None:
            self.cancelled.set()
            if self.active_scan.busy:
                self.active_scan.cancel()
            self._say("평판 스캔 중단 요청")

    def move_pass_endpoint(self, end):
        result_path = self._record_path("result")
        if self.busy or not result_path:
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        position = self.position.get()
        number = int(self.pass_number.get())
        bevel_direction = self.bevel_direction.get()
        basis = self.touch_basis.get()
        point = {"start": "시작점", "goal": "끝점"}[end]
        wait = {"start": "START WAIT", "goal": "GOAL WAIT"}[end]
        label = f"{position} P{number} {point}"
        host = self.host

        def retry():
            if (self.position.get() == position and self.pass_number.get() == str(number)
                    and self._record_path("result") == result_path and self.bevel_direction.get() == bevel_direction
                    and self.touch_basis.get() == basis):
                self.move_pass_endpoint(end)

        if host._keyboard_off_then(retry, label):
            return
        if reason := self.sensing._motion_blocker(check_live=False):
            self._say(reason, failed=True)
            return
        try:
            calib = self._sensor(position)["calib_file"]
            scale = max(.01, min(1., float(host.velocity_percent.get()) / 100.))
        except (OSError, KeyError, TypeError, ValueError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return
        if not messagebox.askyesno("선택 패스 양끝 확인",
                                   f"{label} · {wait}에서 목표점으로 접근합니다. 로봇이 움직입니다.\n"
                                   "용접 출력은 켜지지 않습니다.", parent=host.root):
            return
        if reason := self._other_work() or self.sensing._motion_blocker(check_live=False):
            self._say(reason, failed=True)
            return
        self.cancelled.clear()
        self._say(f"{label} · 생성된 패스 확인 중")

        def work():
            result = plate_weld.read_yaml(Path(result_path))
            if not self._result_fit_matches(result, number):
                raise ValueError(f"P{number}의 선택한 보정 기준으로 패스를 다시 생성하세요.")
            path = plate_weld.checked_pass_file(result, calib, position, number, bevel_direction=bevel_direction)
            geometry = plate_weld.pass_scan_geometry(path)
            self._check_cancel()
            return plate_weld.move_pass_endpoint(
                host.node, path, number, end, scale, geometry, position=position, check_cancel=self._check_cancel,
                on_progress=lambda message: host.post(self._say, f"{label} · {message}"),
            )

        self._worker(work, lambda status: self._say(f"{label} · {status}"), endpoint_move=True)

    def _checked_selected_pass(self):
        position, number = self.position.get(), int(self.pass_number.get())
        result_path = Path(self._record_path("result"))
        record = plate_weld.file_record(result_path)
        result = plate_weld.read_yaml(result_path)
        if not self._result_fit_matches(result, number):
            raise ValueError(f"P{number}의 선택한 보정 기준으로 패스를 다시 생성하세요.")
        calib = self._sensor(position)["calib_file"]
        bevel = self.bevel_direction.get()
        path = plate_weld.checked_pass_file(result, calib, position, number, bevel_direction=bevel)
        return position, number, record, result, calib, bevel, path

    def _apply_pass(self, position, number, path, recipe):
        host = self.host
        host.welding_tasks.switch(position)
        if not host.load_scan_pass(path.parent, number, position):
            return False
        for name, value in recipe.items():
            getattr(host, name).set(value)
        return True

    def load_pass(self):
        if self.busy or not self._record_path("result"):
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        host = self.host
        try:
            position, number, _, result, _, _, path = self._checked_selected_pass()
            if not self._apply_pass(position, number, path, result["passes"][number]["recipe"]):
                return
            host.task_notebook.select(next(tab for tab, value in host._welding_task_tabs.items() if value == position))
            self._say(f"{position} P{number}와 용접 조건을 Welding 탭으로 불러왔습니다.")
        except (OSError, KeyError, TypeError, ValueError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)

    def _weld_blocker(self):
        if reason := self._other_work() or self.sensing._motion_blocker(check_live=False):
            return reason
        host = self.host
        if host.fake_arc_enabled.get():
            return "실용접하려면 이 탭에서 FAKE ARC를 해제하세요."
        if not host.hicomm_connected or host.hicomm_client is None:
            return "Connection 탭에서 Hi-COMM 용접기를 연결하세요."
        if not host.fastech_connected:
            return "실용접 전에 Fastech 접촉 센서를 연결하세요."
        if host.active_weld_feedback_session is not None or host.hicomm_inching_direction is not None:
            return "진행 중인 용접 또는 와이어 송급을 먼저 종료하세요."
        return None

    def weld_pass(self):
        if self.busy or not self._record_path("result"):
            return
        if reason := self._weld_blocker():
            self._say(reason, failed=True)
            return
        host = self.host
        try:
            position, number, record, result, calib, bevel, path = self._checked_selected_pass()
            if number != int(result.get("completed_pass", 0)) + 1:
                raise ValueError("용접 후 재스캔 결과에서 준비된 다음 패스를 선택하세요.")
            recipe = result["passes"][number]["recipe"]
            geometry = plate_weld.read_yaml(path)["weave_geometry"]
            section = plate_weld.pass_scan_geometry(path)["plate_section"]
            for axis in ("normal_world", "transverse_vector_world"):
                vector = np.asarray(geometry[axis], float)
                if vector.shape != (3,) or not np.isfinite(vector).all() or np.linalg.norm(vector) < 1e-6:
                    raise ValueError("이 패스의 시편 법선과 위빙 방향을 확인하세요.")
            if not self._apply_pass(position, number, path, recipe):
                return
        except (OSError, KeyError, TypeError, ValueError, RuntimeError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)
            return

        label = f"{position} P{number}"
        self.cancelled.clear()
        self.weld_state = "preparing"
        self._set_busy(True)
        self._say(f"{label} · 용접 자세 관절 계산 중")
        deadline = perf_counter() + 120.0
        batch = getattr(host, "_tcp_ik_batch", None)

        def finish(success, message):
            self.weld_state = None
            self._set_busy(False)
            self._say(f"{label} · {message}", failed=not success)

        def completed(success, message):
            if host.sequence_stop_requested:
                finish(False, "실용접 중단")
            elif success:
                finish(True, "실용접 완료 · 이 패스를 선택한 채 용접 후 재스캔을 수행할 수 있습니다.")
            else:
                finish(False, f"실용접 실패 · {message}")

        def check_ready():
            if reason := self._weld_blocker():
                raise ValueError(reason)
            if host.welding_position != position or host.four_pass_loaded_folder != path.parent:
                raise ValueError("불러온 용접 자세가 바뀌었습니다. 패스를 다시 선택하세요.")
            if any(getattr(host, name).get() != value for name, value in recipe.items()):
                raise ValueError("불러온 용접 조건이 바뀌었습니다. 패스를 다시 선택하세요.")
            active = plate_weld.read_yaml(self._state_path(position)).get("result")
            if not active or Path(active).resolve() != Path(record["path"]):
                raise ValueError("활성 패스 결과가 바뀌었습니다. 다시 확인하세요.")
            plate_weld.check_record(record)
            plate_weld.checked_pass_file(result, calib, position, number, bevel_direction=bevel)

        def prepare():
            if self.cancelled.is_set():
                finish(True, "실용접 준비 취소")
                return
            try:
                if getattr(host, "_tcp_ik_batch", None) is not batch:
                    raise ValueError("용접 자세가 바뀌었습니다. 패스를 다시 선택하세요.")
                if not tcp_ik_ready(host):
                    if perf_counter() >= deadline:
                        raise RuntimeError("용접 자세 관절 계산 시간 초과")
                    host.root.after(100, prepare)
                    return
                check_ready()
                steps = host.build_sensed_weld_sequence(append=False, plate_geometry=geometry)
                if not steps:
                    raise ValueError("용접 시퀀스를 만들 수 없습니다. 상세 로그를 확인하세요.")
                if not any(step.get("weld_scenario_stage") == "weld_motion" for step in steps):
                    raise ValueError("시퀀스에 용접 경로가 없습니다.")
                preview = plate_weld.configure_plate_weld_approach(steps, section, position, number)
                steps[0]["keep_moveit_collision_checking"] = True
                if reason := host.sequence_execution_preflight_error(steps):
                    raise ValueError(reason)
                host.node.publish_points(preview, host.show_path.get())
                conditions = (f"{recipe['weld_current_raw']} A / {recipe['weld_voltage_raw'] / 10:g} V / "
                              f"{recipe['weld_tcp_speed_mm_s']:g} mm/s")
                if not messagebox.askyesno(
                        f"{label} 실용접",
                        f"{label} · {conditions}\n용접 경로와 공구 여유를 확인하세요.\n"
                        "개구부 위 대기 위치에서 시작점에 접근한 뒤 아크를 켜고 선택한 패스를 용접합니다.",
                        parent=host.root) or self.cancelled.is_set():
                    finish(True, "실용접 준비 취소")
                    return
                check_ready()
                if not host.run_sequence(True, True, steps_override=steps, confirmed=True, on_finished=completed):
                    raise RuntimeError("실용접 실행 조건을 확인하세요. 상세 로그를 확인할 수 있습니다.")
                self.weld_state = "executing"
                self._say(f"{label} · 실용접 시퀀스 실행 중")
            except (OSError, KeyError, TypeError, ValueError, RuntimeError, tk.TclError, yaml.YAMLError) as error:
                finish(False, str(error))

        prepare()

    def stop_pass_weld(self):
        if self.weld_state == "executing":
            self.host.stop_sequence()
        elif self.weld_state is not None:
            self.cancel()
