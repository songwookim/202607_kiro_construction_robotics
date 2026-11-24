"""Separate flat-plate preparation and pass export in weld_action_gui."""

from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import yaml

from construct_robot.application import plate_weld, scan_cycle_params
from construct_robot.application.direct_scan import check_scan_coverage, load_scan_pose, run_estimate
from construct_robot.application.kiro_estimate import uphill_direction
from construct_robot.application.welding_tasks import task_config_directory
from construct_robot.core.precision_sensing_inspection import MAX_1G_SEAM_TILT_DEG
from construct_robot.core.scan_motion import check_scan_line
from construct_robot.gui.precision_sensing_test_panel import SCAN_KINDS
from construct_robot.io.scan_calib import kiro_calib_path_3g
from construct_robot.io.teaching_yaml import atomic_yaml, save_initial_state_yaml


class PlateWeldPanel:
    def __init__(self, host, parent):
        self.host = host
        self.busy = False
        self.cancelled = threading.Event()
        self.active_scan = None
        self.view_plan = None
        self.position = tk.StringVar(value="1G")
        self.pass_number = tk.StringVar(value="1")
        self.progress = tk.StringVar()
        self.state_text = tk.StringVar()
        self.actions = []
        self.position_box = ttk.Combobox(parent, textvariable=self.position, values=("1G", "3G"),
                                         state="readonly", width=6)
        self.position_box.pack(anchor=tk.W)
        self.position_box.bind("<<ComboboxSelected>>", self._select_position)
        view = self._section(parent, "스캔 추천 자세")
        self._button(view, "추천 자세 계획", self.plan_scan_view)
        self.view_button = self._button(view, "추천 자세로 이동", lambda: self.plan_scan_view(execute=True))
        setup = self._section(parent, "기준 스캔 및 P1 터치 보정")
        self._button(setup, "스캔 자세 C 기록", lambda: self.capture_pose("C"))
        self._button(setup, "스캔 자세 D 기록", lambda: self.capture_pose("D"))
        self._button(setup, "기준 스캔", lambda: self.start_scan(reference=True))
        self.touch_buttons = [self._button(setup, text, lambda end=end: self.capture_pose(end))
                              for end, text in zip(plate_weld.ENDS, ("P1 시작 터치 기록", "P1 끝 터치 기록"))]
        self.fit_button = self._button(setup, "기준 터치 보정 계산", self.fit)
        run = self._section(parent, "실수행 스캔 및 패스 생성")
        self.run_button = self._button(run, "1차 스캔 → 보정 스캔 → 패스 생성", self.start_scan)
        self.stop_button = ttk.Button(run, text="스캔 중단", command=self.cancel, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=3)
        self.pass_box = ttk.Combobox(run, textvariable=self.pass_number, state="readonly", width=4)
        self.pass_box.pack(side=tk.LEFT, padx=(12, 3))
        self.load_button = self._button(run, "선택 패스 용접 탭으로 불러오기", self.load_pass)
        self.rescan_button = self._button(run, "선택 패스 용접 후 재스캔", lambda: self.start_scan(after_pass=True))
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
        self.progress.set("")
        self.refresh()

    def refresh(self):
        position = self.position.get()
        location = self._state_path(position)
        try:
            self.state = plate_weld.read_yaml(location) if location.is_file() else {}
            reference = Path(self.state["reference"]) if self.state.get("reference") else None
            touches = [label for label, end in zip(("시작", "끝"), plate_weld.ENDS)
                       if reference and reference.with_name(f"touch_{end}.yaml").is_file()]
            result_path = self._record_path("result")
            result = plate_weld.read_yaml(Path(result_path)) if result_path else {}
        except (OSError, ValueError, KeyError, TypeError, tk.TclError, yaml.YAMLError) as error:
            self.state, reference, touches, result = {}, None, [], {}
            self.progress.set(str(error))
        self.state_text.set(f"{position} · C/D {'준비됨' if all(p.is_file() for p in self._route(position)) else '교시 필요'}"
                            f" · 기준 스캔 {'저장됨' if reference else '필요'}"
                            f" · 접촉 {', '.join(touches) or '대기'}"
                            f" · 기준 보정 {'계산됨' if self.state.get('fit') else '대기'}"
                            + (f"\n패스 결과 {result_path}" if result else ""))
        valid_passes = [str(k) for k in scan_cycle_params.passes_for(position)]
        self.pass_box.configure(values=valid_passes)
        if self.pass_number.get() not in valid_passes:
            self.pass_number.set(valid_passes[0])
        for button in self.actions:
            button.configure(state=tk.DISABLED if self.busy else tk.NORMAL)
        self.position_box.configure(state=tk.DISABLED if self.busy else "readonly")
        if not self.busy:
            for button in self.touch_buttons:
                button.configure(state=tk.NORMAL if reference else tk.DISABLED)
            self.fit_button.configure(state=tk.NORMAL if len(touches) == 2 else tk.DISABLED)
            self.run_button.configure(state=tk.NORMAL if self.state.get("fit") else tk.DISABLED)
            self.load_button.configure(state=tk.NORMAL if result else tk.DISABLED)
            self.view_button.configure(state=tk.NORMAL if self.view_plan else tk.DISABLED)
            self.rescan_button.configure(state=tk.NORMAL if result.get("scan_route") else tk.DISABLED)
        self.results.delete(*self.results.get_children())
        try:
            for k, row in result.get("passes", {}).items():
                doc = plate_weld.read_yaml(plate_weld.check_record(row["file"]))
                recipe = row["recipe"]
                conditions = (f'{recipe["weld_current_raw"]} A / {recipe["weld_voltage_raw"] / 10:g} V / '
                              f'{recipe["weld_tcp_speed_mm_s"]:g} mm/s')
                if row.get("review"):
                    conditions += " · 검토 필요"
                elif int(k) > 1 and result.get("completed_pass", 0) < int(k) - 1:
                    conditions += " · 용접 전 계획점"
                for name, label in (("weld_start", "시작"), ("weld_end", "끝")):
                    pose = doc["poses"][name]["tcp_pose_world"]
                    xyz = " / ".join(f"{1000 * pose['position_m'][a]:.2f}" for a in "xyz")
                    quat = " / ".join(f"{pose['orientation_xyzw'][a]:.4f}" for a in "xyzw")
                    self.results.insert("", tk.END, values=(f"P{k}", label, xyz, quat, conditions))
        except (OSError, KeyError, TypeError, ValueError) as error:
            self.load_button.configure(state=tk.DISABLED)
            self.progress.set(str(error))

    def _say(self, text, failed=False):
        self.progress.set(text)
        (self.host.error if failed else self.host.log)(f"평판 자율용접 · {text}")

    def _set_busy(self, busy, scan=False):
        self.busy = busy
        if scan:
            self.sensing._set_busy(busy)
            self.host.scanner_connection_panel._set_busy(busy)
        self.stop_button.configure(state=tk.NORMAL if busy and scan else tk.DISABLED)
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

    def _worker(self, work, complete, *, scan=False):
        def run():
            try:
                result = work()
            except Exception as error:
                self.host.post(done, None, str(error))
            else:
                self.host.post(done, result, None)

        def done(result, error):
            self.active_scan = None
            self._set_busy(False, scan)
            if error:
                self._say(error, failed=True)
            else:
                try:
                    complete(result)
                except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as failure:
                    self._say(str(failure), failed=True)

        self._set_busy(True, scan)
        threading.Thread(target=run, daemon=True).start()

    def _save(self, position, new_state):
        atomic_yaml(self._state_path(position), new_state)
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
        if execute and not messagebox.askyesno("추천 자세 이동", "RViz에서 확인한 스캔 자세로 오른팔을 이동합니다.",
                                               parent=self.host.root):
            return
        previous = self.view_plan
        self.view_plan = None
        scale = max(0.01, min(1.0, float(self.host.velocity_percent.get()) / 100.0))

        def work():
            names, joints, tcp, _ = node.capture_measured_teaching_snapshot(plate_weld.GROUP, "plate_scan_view")
            if execute:
                _, step, previous_q = previous
                if max(abs(a - b) for a, b in zip(joints, previous_q)) > 0.01:
                    raise ValueError("계획 이후 로봇 자세가 바뀌었습니다. 추천 자세를 다시 계획하세요.")
            else:
                target = plate_weld.recommended_scan_pose(position, tcp)
                step = dict(planning_group=plate_weld.GROUP, joint_names=names, positions=joints,
                            tcp_pose=target, pose_name="plate_scan_view", pose_label=f"{position} 추천 스캔 자세",
                            use_joint_planning=True, plate_joint_path=True, velocity_scale=scale)
                step["positions"] = node._closest_corrected_joint_target(step, target)
            ok, message = node.run_sequence_named_pose(step, execute)
            if not ok:
                raise ValueError(message)
            return (position, step, joints)

        def complete(plan_):
            if not execute:
                self.view_plan = plan_
                self.refresh()
            standoff = plate_weld.SCAN_VIEWS[position]["standoff_mm"]
            self._say(f"{position} · {'도착 · 현재 자세로 C/D 교시' if execute else 'RViz에서 추천 자세 확인'}"
                      f" · 홈까지 권장 스캔 거리 {standoff} mm")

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
        ref = self._record_path("reference")
        if target in plate_weld.ENDS and ref is None:
            return
        try:
            calib = self._sensor(position)["calib_file"] if ref and target in plate_weld.ENDS else None
        except (OSError, ValueError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            names, joints, tcp, provenance = node.capture_measured_teaching_snapshot(
                plate_weld.GROUP, f"plate_{position}_{target}")
            if target in ("C", "D"):
                save_initial_state_yaml(root / f"scan_{target}.yaml", plate_weld.GROUP, names, joints, tcp, provenance)
                return target
            plate_weld.validate_reference(Path(ref), calib, position)
            point = plate_weld.record_touch(Path(ref), target, tcp)
            return " / ".join(f"{v * 1000:.2f}" for v in point) + " mm"

        def complete(value):
            # Any new teaching or touch invalidates the prepared pass set.
            state = {key: val for key, val in self.state.items() if key != "result"}
            state.pop("fit", None)
            if target in ("C", "D"):
                state.pop("reference", None)
            self._save(position, state)
            self._say(f"{position} · {target} 기록 저장 · {value}")

        self._worker(work, complete)

    def fit(self):
        if self.busy:
            return
        position = self.position.get()
        try:
            ref = Path(self.state["reference"])
            calib = self._sensor(position)["calib_file"]
        except (OSError, ValueError, KeyError, tk.TclError) as error:
            self._say(str(error), failed=True)
            return

        def work():
            reference, detail = plate_weld.validate_reference(ref, calib, position)
            return plate_weld.touch_offsets(ref, reference, detail), plate_weld.touch_records(ref)

        def complete(result):
            offsets, touches = result
            offset_mm = {end: [round(value * 1000, 2) for value in vector] for end, vector in offsets.items()}
            self._save(position, {"reference": str(ref), "fit": {"offsets_seam_m": offsets, "touches": touches}})
            self._say(f"{position} · 이음매 좌표 P1 시작 보정 {offset_mm['start']} / 끝 보정 {offset_mm['goal']} mm")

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
            raise RuntimeError("운전자가 평판 스캔을 중단했습니다.")

    def start_scan(self, reference=False, *, after_pass=False):
        if self.busy:
            return
        position = self.position.get()
        blocker = self._other_work() or self.sensing._motion_blocker(check_live=True)
        if blocker:
            self._say(blocker, failed=True)
            return
        try:
            sensor = self._sensor(position)
            speed = float(self.sensing.scan_speed_mm_s.get()) / 1000.0
            scale = float(self.host.velocity_percent.get()) / 100.0
            if not 0.0001 <= speed <= .5 or not 0.0 < scale <= 1.0:
                raise ValueError("Scan 탭 속도와 로봇 속도 비율을 확인하세요.")
            tilt = 90.0 if position == "3G" else MAX_1G_SEAM_TILT_DEG
            completed = None
            if after_pass:
                previous = Path(self.state["result"])
                previous_result = plate_weld.read_yaml(previous)
                completed = int(self.pass_number.get())
                last = previous_result.get("completed_pass", 0)
                if not max(1, last) <= completed <= last + 1 or completed >= scan_cycle_params.passes_for(position)[-1]:
                    raise ValueError("다음 패스가 남아 있는 용접 완료 패스를 순서대로 선택하세요.")
                baseline = plate_weld.check_record(previous_result["reference"])
                direction = plate_weld.read_yaml(baseline)["weld_direction"]
            elif reference:
                route = self._route(position)
                check_scan_line(*(load_scan_pose(path) for path in route), max_tilt_deg=tilt)
                plate_weld.taught_postures(position, (1,))
                direction = self.sensing.weld_direction.get()
            else:
                baseline = Path(self.state["reference"])
                conditions = self._conditions(position)
                fitted_touches = self.state["fit"]["touches"]
                direction = plate_weld.read_yaml(baseline)["weld_direction"]
        except (OSError, ValueError, KeyError, TypeError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)
            return
        title = (f"P{completed} 용접 후 왕복 스캔" if after_pass else
                 "기준 왕복 스캔" if reference else "1차 왕복 스캔 → 보정 왕복 스캔")
        if not messagebox.askyesno(title, f"{position} {title}을 시작합니다. 로봇이 움직입니다.\n"
                                  "토치를 시편에서 충분히 떨어뜨린 뒤 진행하세요.", parent=self.host.root):
            return
        self.cancelled.clear()
        root = plate_weld.work_dir(position)
        direct = self.sensing._ensure_direct()
        self.active_scan = direct

        def capture(stage, paths, aligned):
            self._check_cancel()
            recordings = (folder if reference else baseline.parent) / "recordings"
            reply = direct.run(start_path=paths[0], end_path=paths[1], clearance_m=0., tcp_speed_m_s=speed,
                               velocity_scale=scale, sensor=dict(sensor, out_root=str(recordings)),
                               on_progress=lambda msg: self.progress.set(f"{title} · {stage} · {msg}"),
                               on_finished=None, return_pass=True, max_tilt_deg=tilt, resolve_start_ik=aligned,
                               cancel_requested=self.cancelled.is_set, plate_joint_path=True,
                               extra_meta={"task": position, "purpose": f"plate_{stage}"})
            self._check_cancel()
            scan = reply.get("folder")
            if reply["status"] != "OK" or not scan:
                raise RuntimeError(f"{stage} · {reply['message']}")
            covered, hint = check_scan_coverage(scan)
            if not covered:
                raise ValueError(f"{stage} · 스캔 범위 부족 · {hint}")
            travel = uphill_direction(scan) if position == "3G" else direction
            if position == "3G" and not reference and travel != direction:
                raise ValueError(f"{stage} · 기준과 스캔 방향이 다릅니다.")
            result = run_estimate("kiro", scan, calib_file=sensor["calib_file"], weld_direction=travel,
                                  allow_surface_band=position == "3G" and completed == 2,
                                  on_line=lambda line: self.host.post(self.progress.set, f"{stage} · {line}"))
            if result.get("status") != "OK":
                raise ValueError(f"{stage} · 끝점 계산 실패 · {result.get('message')} · {scan}")
            self._check_cancel()
            return scan

        def work():
            nonlocal folder
            folder = plate_weld.new_work_dir(root, "reference_" if reference else "run_")
            if reference:
                saved = []
                for name, path in zip("CD", route):
                    copy = folder / f"scan_{name}.yaml"
                    copy.write_bytes(path.read_bytes())
                    saved.append(copy)
                scan = capture("reference", saved, False)
                travel = uphill_direction(scan) if position == "3G" else direction
                return plate_weld.create_reference(folder, scan, saved, sensor["calib_file"], position, travel)
            if after_pass:
                return plate_weld.run_rescan(folder, previous, sensor["calib_file"], position, completed, capture,
                                             check_cancel=self._check_cancel)
            return plate_weld.run_production(folder, baseline, sensor["calib_file"], position, conditions, capture,
                                             check_cancel=self._check_cancel, fitted_touches=fitted_touches)

        def complete(path):
            if reference:
                self._save(position, {"reference": str(path)})
                self._say(f"{position} 기준 스캔 저장 · P1 용접 자세에서 시작점과 끝점을 터치하세요.")
            elif after_pass:
                self.pass_number.set(str(completed + 1))
                self._save(position, {**self.state, "result": str(path)})
                self._say(f"{position} P{completed} 후 재스캔 완료 · 남은 패스 갱신 · {path}")
            else:
                self._save(position, {**self.state, "result": str(path)})
                self._say(f"{position} 양 끝 패스 자세 생성 완료 · {path.parent / 'passes'}")

        folder = None
        if reference:
            self._save(position, {})
        elif not after_pass:
            self._save(position, {key: val for key, val in self.state.items() if key != "result"})
        self._worker(work, complete, scan=True)

    def cancel(self):
        if self.active_scan is not None:
            self.cancelled.set()
            if self.active_scan.busy:
                self.active_scan.cancel()
            self._say("평판 스캔 중단 요청")

    def load_pass(self):
        if self.busy or not self._record_path("result"):
            return
        if reason := self._other_work():
            self._say(reason, failed=True)
            return
        host = self.host
        position, number = self.position.get(), int(self.pass_number.get())
        try:
            result = plate_weld.read_yaml(Path(self._record_path("result")))
            row = result["passes"][number]
            if row.get("review"):
                raise ValueError(f"P{number} 관측을 확인하세요 · {', '.join(row['review'])}")
            reference = plate_weld.check_record(result["reference"])
            plate_weld.validate_reference(reference, self._sensor(position)["calib_file"], position)
            for record in result["touches"]:
                plate_weld.check_record(record)
            path = plate_weld.check_record(row["file"])
            host.welding_tasks.switch(position)
            if not host.load_scan_pass(path.parent, number, position):
                return
            for name, value in row["recipe"].items():
                getattr(host, name).set(value)
            host.task_notebook.select(next(tab for tab, value in host._welding_task_tabs.items() if value == position))
            self._say(f"{position} P{number}와 용접 조건을 Welding 탭으로 불러왔습니다.")
        except (OSError, KeyError, TypeError, ValueError, tk.TclError, yaml.YAMLError) as error:
            self._say(str(error), failed=True)
