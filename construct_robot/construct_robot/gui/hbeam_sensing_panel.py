"""Tk controls for teaching, measuring and checking one H-beam joint."""

from datetime import datetime
from hashlib import sha256
import math
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import SetBool
from visualization_msgs.msg import MarkerArray
import yaml

from construct_robot.application.hbeam_p2_rescan import load_p2, touch_baseline
from construct_robot.application.hbeam_sensing import (
    CONFIRM_SERVICE, LIVE_STEPS, MOTION_STEPS, TOUCH_LABELS, HBeamCommand, HBeamFiles,
    confirm_channel, latest_touch_correction, pending_arrival, read_report, scan_view_args,
)
from construct_robot.core.hbeam_placement import LANDMARKS
from construct_robot.nodes.hbeam_scan_result_viz import weld_contact_markers
from construct_robot.nodes.scan_estimate_markers import MARKER_TOPIC


JOINTS = {"상부 플랜지 (1G)": "top_flange", "웨브 (3G)": "web"}
APPROACH_TARGETS = {"P1 루트": 1, "P2": 2, "베벨 상단 확인": None}
TEACH_KEYS = {"기준 자세": "i", "레이저 시작점": "s", "레이저 끝점": "e", "교시 저장": "q"}
SCAN_APPROVAL_STAGES = {
    "bf_approach": "첫 접근",
    "bf_descend": "스캔 시작점 접근",
    "leg1_S_to_E": "1차 스캔 S→E",
    "leg1_E_to_S": "1차 스캔 E→S",
    "bf_turn": "복귀 스캔 자세 전환",
    "leg2_S_to_E": "2차 스캔 S→E",
    "leg2_E_to_S": "2차 스캔 E→S",
    "bf_retreat": "스캔 종료 후 후퇴",
}
LANDMARK_LABELS = {
    "A": "높은 기둥 바깥 상단 · 앞",
    "B": "높은 기둥 바깥 상단 · 뒤",
    "C": "낮은 기둥 바깥 상단 · 앞",
    "D": "낮은 기둥 안쪽 상단 · 뒤",
}


class HBeamSensingPanel:
    def __init__(self, gui, parent):
        self.gui = gui
        self.tool = Path(os.environ.get("CONSTRUCT_HBEAM_TOOL", Path(__file__).resolve().parents[3] / "tools/hbeam"))
        self.folder = tk.StringVar(value=str(Path.home() / "scan_data/hbeam_session"))
        self.joint = tk.StringVar(value=next(iter(JOINTS)))
        self.run_name = tk.StringVar()
        self.node_name = tk.StringVar(value="start")
        self.approach_target = tk.StringVar(value=next(iter(APPROACH_TARGETS)))
        self.stop_short = tk.StringVar(value="20")
        placement_path = os.environ.get("CONSTRUCT_HBEAM_PLACEMENT")
        self.site_placement = Path(placement_path) if placement_path else None
        self.landmark_entries = {name: tk.StringVar(value=self._xyz_text(point)) for name, point in LANDMARKS.items()}
        self.landmark_states = {name: tk.StringVar(value="미기록") for name in LANDMARKS}
        self.point_sigma = tk.StringVar(value="2.0")
        self.residual_limit = tk.StringVar(value="3.0")
        self.landmark_status = tk.StringVar()
        self.landmark_points = {}
        self.fit = {}
        self.fit_applied = False
        self._landmark_session = None
        self.status = tk.StringVar()
        self.summary = tk.StringVar()
        self.scan_hint = tk.StringVar()
        self.scan_message = ""
        self.scan_detail = ""
        self.scan_preview_message = ""
        self.scan_title = ""
        self.command = None
        self.step = None
        self.teach_ready = False
        self.confirmation = None
        self.full_scan_confirmation = False
        self.stopping = False
        self.confirm_service = None
        self._connection_state = None
        self.captures = {}
        self.placed = False
        self.arrival = None
        self.estimated = False
        self.touch_ready = False
        self.touch_labels = set()
        self.correction = False
        self.p1_baseline = False
        self.p1_rescan = False
        self.p2_report = None
        self._weld_marker_publisher = None
        self.posture_busy = False
        self._posture_motion_owner = None
        self._command_finished = None
        self._build(parent)
        self.reload_results()

    def _build(self, parent):
        pages = ttk.Notebook(parent)
        pages.pack(fill=tk.X, pady=(0, 5))
        self.development_parent = ttk.Frame(pages)
        setup = ttk.Frame(pages)
        pages.add(self.development_parent, text="14번 시퀀스 기반 개발")
        pages.add(setup, text="설치·기존 센싱")

        selectors = ttk.Frame(setup)
        selectors.pack(fill=tk.X, pady=(0, 6))
        joint_box = ttk.Combobox(selectors, textvariable=self.joint, values=tuple(JOINTS), state="readonly", width=18)
        joint_box.pack(side=tk.LEFT)
        joint_box.bind("<<ComboboxSelected>>", self._change_scan_selection)
        ttk.Entry(selectors, textvariable=self.folder, state="readonly", width=46).pack(side=tk.LEFT, padx=5)
        folder_button = ttk.Button(selectors, text="작업 폴더…", command=self._choose_folder)
        folder_button.pack(side=tk.LEFT)
        reload_button = ttk.Button(selectors, text="결과 새로고침", command=self.reload_results)
        reload_button.pack(side=tk.LEFT, padx=4)
        self.selectors = (joint_box, folder_button, reload_button)

        operator = ttk.Frame(setup)
        operator.pack(fill=tk.X, pady=5)
        self.confirm_button = self._button(operator, "현재 이동 승인 (RUN)", self._confirm)
        self.cancel_button = self._button(operator, "현재 단계 중지", self.cancel)
        ttk.Label(operator, textvariable=self.status, wraplength=720).pack(side=tk.LEFT, padx=5)
        self._build_landmarks(setup)
        teaching = self._section(setup, "레이저 교시 및 시험체 배치")
        self.teach_start = self._button(teaching, "교시 세션 열기", self._teach)
        self.teach_keys = [self._button(teaching, name, lambda k=key: self._teach_key(k))
                           for name, key in TEACH_KEYS.items()]
        self.place_button = self._button(teaching, "배치 계산", self._place)

        scan = self._section(setup, "수동 왕복 스캔 및 결과")
        scan_actions = ttk.Frame(scan)
        scan_actions.pack(fill=tk.X)
        self.scan_plan = self._button(scan_actions, "스캔 계획", lambda: self._scan(False))
        self.scan_move = self._button(scan_actions, "스캔 수집", lambda: self._scan(True))
        self.scan_confirm_button = self._button(scan_actions, "현재 이동 승인 (RUN)", self._confirm)
        self.run_box = ttk.Combobox(scan_actions, textvariable=self.run_name, state="readonly", width=27)
        self.run_box.pack(side=tk.LEFT, padx=4)
        self.run_box.bind("<<ComboboxSelected>>", lambda _event: self.reload_results())
        self.estimate_button = self._button(scan_actions, "끝점 계산", self._estimate)
        ttk.Label(scan, textvariable=self.scan_hint, wraplength=1030).pack(anchor=tk.W, padx=3, pady=(3, 0))
        ttk.Label(scan, textvariable=self.summary, justify=tk.LEFT, wraplength=1080).pack(fill=tk.X, pady=(0, 5))

        touch = self._section(setup, "기존 접근용 두 끝점 터치 보정")
        self.touch_buttons = [self._button(touch, f"끝점 {letter} 접촉 기록", lambda key=label: self._record_touch(key))
                              for letter, label in zip("AB", TOUCH_LABELS)]
        self.touch_fit = self._button(touch, "보정 계산", self._touch)

        self.p2_section = self._section(setup, "3G · P1 Root 이후 P2 Cap 보정 검토")
        self.p2_plan = self._button(self.p2_section, "P1 후 재스캔 계획", lambda: self._scan(False, post_p1=True))
        self.p2_capture = self._button(self.p2_section, "P1 후 재스캔 수집", lambda: self._scan(True, post_p1=True))
        self.p2_apply = self._button(self.p2_section, "P2 보정 적용", self._apply_p2)

        approach = self._section(setup, "보정 위치 접근 및 복귀")
        self.approach_box = approach
        self.approach_target_box = ttk.Combobox(approach, textvariable=self.approach_target,
                                                values=tuple(APPROACH_TARGETS), state="readonly", width=15)
        self.approach_target_box.pack(side=tk.LEFT, padx=4)
        self.approach_target_box.bind("<<ComboboxSelected>>", lambda _event: self._controls())
        self.approach_node = ttk.Combobox(approach, textvariable=self.node_name, values=("start", "goal"), state="readonly", width=7)
        self.approach_node.pack(side=tk.LEFT, padx=4)
        ttk.Label(approach, text="목표 앞 정지 (mm)").pack(side=tk.LEFT)
        self.short_entry = ttk.Entry(approach, textvariable=self.stop_short, width=5)
        self.short_entry.pack(side=tk.LEFT, padx=4)
        self.arrive_plan = self._button(approach, "접근 계획", lambda: self._arrive(False))
        self.arrive_move = self._button(approach, "접근 실행", lambda: self._arrive(True))
        self.leave_plan = self._button(approach, "복귀 계획", lambda: self._leave(False))
        self.leave_move = self._button(approach, "복귀 실행", lambda: self._leave(True))

        log = ttk.Frame(setup)
        log.pack(fill=tk.BOTH, expand=True)
        self.log = tk.Text(log, height=10, state=tk.DISABLED, wrap=tk.WORD)
        self.log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll = ttk.Scrollbar(log, orient=tk.VERTICAL, command=self.log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log.configure(yscrollcommand=scroll.set)

    def _build_landmarks(self, parent):
        box = self._section(parent, "H형강 위치·자세 캘리브레이션 · 1G/3G 공통")
        self.landmark_box = box
        ttk.Label(box, text="앞은 로봇 쪽(MODEL −Y), 바깥은 두 기둥 사이의 반대쪽입니다.").grid(
            row=0, column=0, columnspan=5, sticky=tk.W)
        ttk.Label(box, text="MODEL XYZ (mm)").grid(row=1, column=1, sticky=tk.W)
        self.landmark_buttons = []
        self.landmark_inputs = []
        for row, name in enumerate(LANDMARKS, start=2):
            ttk.Label(box, text=f"{name}  {LANDMARK_LABELS[name]}").grid(row=row, column=0, sticky=tk.W, padx=3)
            entry = ttk.Entry(box, textvariable=self.landmark_entries[name], width=24)
            entry.grid(row=row, column=1, sticky=tk.W, padx=4)
            self.landmark_inputs.append(entry)
            button = ttk.Button(box, text=f"{name} 접촉 기록", command=lambda key=name: self._record_landmark(key))
            button.grid(row=row, column=2, padx=4)
            self.landmark_buttons.append(button)
            ttk.Label(box, textvariable=self.landmark_states[name]).grid(row=row, column=3, columnspan=2, sticky=tk.W)
        actions = ttk.Frame(box)
        actions.grid(row=6, column=0, columnspan=5, sticky=tk.W, pady=3)
        for text, value in (("접촉점 1σ (mm)", self.point_sigma), ("최대 잔차 (mm)", self.residual_limit)):
            ttk.Label(actions, text=text).pack(side=tk.LEFT, padx=(6, 3))
            entry = ttk.Entry(actions, textvariable=value, width=6)
            entry.pack(side=tk.LEFT, padx=3)
            self.landmark_inputs.append(entry)
        self.landmark_fit = self._button(actions, "위치·자세 계산", self._fit_landmarks)
        self.landmark_apply = self._button(actions, "실측 배치 적용", self._apply_landmarks)
        ttk.Label(box, textvariable=self.landmark_status, wraplength=1030).grid(row=7, column=0, columnspan=5, sticky=tk.W)

    @staticmethod
    def _xyz_text(point):
        return " ".join(f"{value:.9f}".rstrip("0").rstrip(".") for value in point)

    def _landmark_xyz(self, name):
        try:
            values = tuple(round(float(token), 9) for token in self.landmark_entries[name].get().replace(",", " ").split())
            if len(values) == 3 and all(math.isfinite(value) for value in values):
                return values
        except ValueError:
            pass
        return None

    @property
    def landmark_records(self):
        return self.files.session / "hbeam_landmarks.yaml"

    @property
    def landmark_fit_file(self):
        return self.files.session / "hbeam_landmark_fit.yaml"

    def _load_landmarks(self):
        self.landmark_points = {}
        self.fit = {}
        self.fit_applied = False
        records = self.landmark_records
        try:
            contents = records.read_bytes()
            data = yaml.safe_load(contents) or {}
            self.landmark_points = {row["label"]: row for row in data.get("records", []) if "model_xyz_mm" in row}
            if self.landmark_fit_file.is_file():
                fit = yaml.safe_load(self.landmark_fit_file.read_text(encoding="utf-8")) or {}
                if fit.get("landmark_fit", {}).get("records_sha256") == sha256(contents).hexdigest():
                    self.fit = fit
                    if self.site_placement is not None and self.site_placement.is_file():
                        current = yaml.safe_load(self.site_placement.read_text(encoding="utf-8"))
                        self.fit_applied = current == fit
        except (OSError, TypeError, KeyError, AttributeError, yaml.YAMLError):
            pass
        if self._landmark_session != self.files.session:
            self._landmark_session = self.files.session
            for name, point in LANDMARKS.items():
                self.landmark_entries[name].set(self._xyz_text(self.landmark_points.get(name, {}).get("model_xyz_mm", point)))
            if self.fit:
                self.point_sigma.set(str(self.fit["landmark_fit"]["point_sigma_mm"]))
                self.residual_limit.set(str(self.fit["landmark_fit"]["max_residual_mm"]))

    def _landmark_controls(self, idle, live):
        matched = []
        for name, button in zip(LANDMARKS, self.landmark_buttons):
            point = self._landmark_xyz(name)
            saved = self.landmark_points.get(name, {})
            same = point is not None and point == tuple(saved.get("model_xyz_mm", ()))
            matched.append(same)
            self._enable(button, live and point is not None)
            if same:
                coords = ", ".join(f"{value * 1000:.2f}" for value in saved["wire_tip_base_m"])
                self.landmark_states[name].set(f"기록됨 · BASE ({coords}) mm")
            else:
                self.landmark_states[name].set("재기록 필요" if saved else "미기록")
        for entry in self.landmark_inputs:
            self._enable(entry, idle)
        settings = self.fit.get("landmark_fit", {})
        try:
            fit_ready = (all(matched) and float(self.point_sigma.get()) == settings.get("point_sigma_mm")
                         and float(self.residual_limit.get()) == settings.get("max_residual_mm"))
        except ValueError:
            fit_ready = False
        self._enable(self.landmark_fit, idle and all(matched))
        self._enable(self.landmark_apply, live and fit_ready and not self.fit_applied and self.gui.hbeam_mode == "real"
                     and self.fit["landmark_fit"]["mode"] == "real")
        if fit_ready:
            origin = self.fit["model_in_base"]["matrix"]
            xyz = ", ".join(f"{origin[i][3] * 1000:.2f}" for i in range(3))
            rpy = ", ".join(f"{value:.2f}" for value in settings["rpy_deg"])
            residuals = "  ·  ".join(f"{key} {value:.2f}" for key, value in settings["residual_mm"].items())
            state = "현장 파일에 저장됨" if self.fit_applied else "계산 결과"
            self.landmark_status.set(f"{state} · BASE XYZ ({xyz}) mm · RPY ({rpy})° · 잔차 (mm) {residuals}")
        else:
            self.landmark_status.set("와이어 끝을 CAD와 대응하는 모서리에 댄 뒤 기록합니다.")

    @staticmethod
    def _section(parent, title):
        frame = ttk.LabelFrame(parent, text=title, padding=4)
        frame.pack(fill=tk.X, pady=3)
        return frame

    @staticmethod
    def _button(parent, title, command):
        button = ttk.Button(parent, text=title, command=command)
        button.pack(side=tk.LEFT, padx=3)
        return button

    @property
    def motion_busy(self):
        return self.step in MOTION_STEPS or getattr(self, "posture_busy", False) or self.scan_sequence_running

    @property
    def scan_sequence_running(self):
        if getattr(getattr(self, "development", None), "active", False):
            return True
        sequence = getattr(self.gui, "hbeam_sequence_panel", None)
        return bool(getattr(sequence, "active", False) and getattr(sequence, "motion_owner", None) is not None)

    @property
    def jog_blocked(self):
        return self.blocks_motion()

    def blocks_motion(self, owner=None):
        if self.step in MOTION_STEPS or self.step in {"record-touch", "weld-record", "record-landmark", "apply-placement"}:
            return True
        if self.posture_busy:
            active_owner = self._posture_motion_owner
        elif getattr(getattr(self, "development", None), "active", False):
            return self.development.stopped.is_set() or owner is not self.development.motion_owner
        elif self.scan_sequence_running:
            active_owner = self.gui.hbeam_sequence_panel.motion_owner
        else:
            return owner is not None
        return owner is None or owner is not active_owner

    @property
    def files(self):
        return HBeamFiles(Path(self.folder.get()), JOINTS[self.joint.get()])

    @property
    def result(self):
        return self.captures.get(self.run_name.get())

    def install_development(self):
        from construct_robot.gui.hongik_hbeam_development_panel import HongikHBeamDevelopmentPanel

        self.development = HongikHBeamDevelopmentPanel(self, self.development_parent)

    def attach(self):
        if self.gui.hbeam_mode != "off":
            self.confirm_service = self.gui.node.create_client(SetBool, CONFIRM_SERVICE)
            qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self._weld_marker_publisher = self.gui.node.create_publisher(MarkerArray, MARKER_TOPIC, qos)
            self.development.attach()
            self._poll_connection()

    def _poll_connection(self):
        if not self.gui._closing:
            state = (self._connected(), self.gui.execution_allowed, self.scan_sequence_running,
                     self._live_blocker("run"), self._motion_blocker())
            if state != self._connection_state:
                self._connection_state = state
                self._controls()
            self.gui.root.after(400, self._poll_connection)

    def _choose_folder(self):
        folder = filedialog.askdirectory(parent=self.gui.root, initialdir=Path.home())
        if folder:
            self.folder.set(folder)
            self._change_scan_selection()

    def _change_scan_selection(self, _event=None):
        self.scan_message = ""
        self.reload_results(reset=True)

    def reload_results(self, reset=False, *, refresh_captures=True):
        if self.command is not None:
            return
        if refresh_captures:
            self.captures = self.files.captures()
            self.placed = self.files.placement_matches_teach(self.site_placement)
            self._load_landmarks()
            self.run_box.configure(values=tuple(self.captures))
            if reset or self.run_name.get() not in self.captures:
                self.run_name.set(next(iter(self.captures), ""))
        result = self.result
        self.estimated = False
        self.touch_ready = False
        self.correction = False
        self.touch_labels = set()
        self.p1_baseline = False
        self.p2_report = None
        record = read_report(result) if result else {}
        self.p1_rescan = bool(record.get("p1_rescan"))
        self.arrival = pending_arrival(result)
        self.approach_target_box.configure(values=("P2",) if self.p1_rescan else tuple(APPROACH_TARGETS))
        if self.p1_rescan:
            self.approach_target.set("P2")
        self.estimate_button.configure(text="P2 보정 계산" if self.p1_rescan else "끝점 계산")
        if self.files.joint == "web":
            self.p2_section.pack(fill=tk.X, pady=(0, 5), before=self.approach_box)
        else:
            self.p2_section.pack_forget()
        summary = ["교시 저장됨" if self.files.teach.is_file() else "교시 기록 대기",
                   "배치 완료" if self.placed else "배치 계산 대기"]
        if self.p1_rescan:
            try:
                _path, self.p2_report = load_p2(result, verify_sources=False)
            except (OSError, ValueError, KeyError, TypeError):
                detail = record.get("p2_error")
                summary.append(f"P2 보정 계산 실패 · {detail}" if detail else "P1 후 재스캔 · P2 보정 계산 필요")
            else:
                ends = self.p2_report["ends"]
                shifts = " / ".join(f"{name.upper()} {ends[name]['height_change_m'] * 1000:+.2f} mm"
                                    for name in ("start", "goal"))
                summary.append(f"P2 보정 검토 대기 · 비드 높이 보정 {shifts}")
        elif result:
            estimate = read_report(result.parent / "ends/end_estimate.json")
            self.estimated = estimate.get("status") == "ENDS_ESTIMATED" and bool(estimate.get("endpoints_ready"))
            candidate = (estimate.get("touch_candidate") or {}) if estimate.get("touch_ready") is True else {}
            self.touch_ready = self.estimated or bool(candidate)
            if candidate:
                summary.append(f"주의 · {candidate['observed_end']} 관측 / {candidate['inferred_end']} 설계 추정 · 양끝 터치 필요")
            elif not self.estimated:
                detail = estimate.get("error")
                summary.append(f"끝점 계산 실패 · {detail}" if detail else "스캔 수집됨 · 끝점 계산 대기")
            for name in ("S", "E"):
                point = estimate.get("task_ends", {}).get(name, {}).get("point_base_mm")
                if point:
                    summary.append(f"{name} ({', '.join(f'{value:.2f}' for value in point)}) mm")
            try:
                records = yaml.safe_load((result.parent / "gui_touches.yaml").read_text(encoding="utf-8")) or {}
                self.touch_labels = {row["label"] for row in records.get("records", [])}
            except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError):
                pass
            summary.append("접촉 기록 " + "/".join("✓" if label in self.touch_labels else "-" for label in TOUCH_LABELS))
            correction_path, correction = latest_touch_correction(result)
            offset = correction.get("fit", {}).get("translation_at_midpoint_mm")
            self.correction = offset is not None
            if self.correction:
                summary.append(f"적용 보정 {correction_path.parent.name} · XYZ ({', '.join(f'{value:+.2f}' for value in offset)}) mm")
                if self.files.joint == "web":
                    try:
                        touch_baseline(result, selected=(correction_path, correction))
                    except (OSError, ValueError, KeyError, TypeError) as error:
                        summary.append(f"재스캔 기준 확인 필요 · {error}")
                    else:
                        self.p1_baseline = True
                        summary.append("P1 후 재스캔 기준 준비")
        if self.arrival:
            summary.append("접근 기록 있음 · 복귀 가능")
        self.summary.set("  ·  ".join(summary))
        self._controls()

    def publish_weld_markers(self, position, number, touches, target, *, same_capture=False):
        if self._weld_marker_publisher is None:
            return
        self._weld_marker_publisher.publish(weld_contact_markers(
            self.gui.node.get_clock().now().to_msg(), position, number, touches, target, same_capture=same_capture,
        ))

    @staticmethod
    def _enable(button, enabled, *, readonly=False):
        state = ("readonly" if readonly else "normal") if enabled else "disabled"
        if str(button.cget("state")) != state:
            button.configure(state=state)

    def _connected(self):
        return (self.confirm_service is not None and self.confirm_service.service_is_ready()
                and self.gui.robot_connected["right"])

    def _live_blocker(self, step):
        gui = self.gui
        if getattr(getattr(self, "development", None), "active", False):
            return "홍익 H형강 개발 작업을 끝낸 뒤 기존 센싱을 사용하세요."
        if not self._connected():
            return "H형강 서버와 오른팔 피드백을 기다리는 중입니다."
        if (gui.sequence_running or gui.node.motion_requests_active() or gui.robot_power_busy
                or gui.seam_auto_running or gui.node.precision_sensing_test.busy
                or getattr(getattr(gui, "plate_weld_panel", None), "busy", False)):
            return "진행 중인 로봇 작업이 끝난 뒤 다시 시도하세요."
        if step in {"teach", "run"}:
            scanner = gui.scanner_connection_panel
            if scanner.busy or scanner.live.active:
                return "연결 탭에서 스캐너 실시간 시각화를 끈 뒤 다시 시도하세요."
        return ""

    def _motion_blocker(self):
        gui = self.gui
        if gui.keyboard_jog_enabled.get():
            return "Keyboard Teaching을 끈 뒤 경로를 요청하세요."
        if gui.keyboard_velocity_arm is not None or gui.keyboard_velocity_switching:
            return "Keyboard Teaching 종료 후 컨트롤러 전환을 기다리는 중입니다."
        return ""

    def _scan_blocker(self, inputs):
        if self.gui.hbeam_mode == "off":
            return "스캔 계획에는 hongik_v5와 홍익 센싱 설정이 필요합니다."
        if not inputs.teach.is_file() or not inputs.reference.is_file():
            return "기준 자세와 레이저 시작점·끝점을 교시하고 저장하세요."
        if not self.placed:
            return "현재 교시 기록으로 배치를 계산하세요."
        return self._live_blocker("run") or self._motion_blocker()

    def _controls(self):
        idle = self.command is None and not self.posture_busy and not self.scan_sequence_running
        connected = self._connected()
        live = idle and connected
        self._landmark_controls(idle, live)
        execute = live and self.gui.execution_allowed
        can_confirm = self.confirmation is not None and self.gui.execution_allowed and not self.stopping
        inputs = self.files
        scan_blocked = self._scan_blocker(inputs) if idle else "다른 H형강 단계가 진행 중입니다."
        scan = idle and not scan_blocked
        if self.step == "run":
            self.scan_hint.set(self.status.get())
        else:
            self.scan_hint.set(scan_blocked or self.scan_message or "스캔 계획을 요청할 수 있습니다.")
        if self.p1_rescan:
            target_ready = self.p2_report is not None
        else:
            number = APPROACH_TARGETS[self.approach_target.get()]
            target_ready = self.correction and (self.touch_ready if number else self.estimated)
        arrive = live and target_ready and inputs.reference.is_file() and self.arrival is None
        leave = live and self.arrival is not None and inputs.reference.is_file()
        if idle and (not self.status.get() or self.status.get().startswith("H형강 서버 연결 대기")):
            if self.gui.hbeam_mode == "off":
                self.status.set("H형강 연결에는 hongik_v5와 홍익 센싱 설정이 필요합니다.")
            elif connected:
                self.status.set(f"H형강 센싱 연결됨 · {self.gui.hbeam_mode}")
            else:
                self.status.set("H형강 서버 연결 대기 · 오른팔 피드백 확인 중")
        for widget in self.selectors:
            self._enable(widget, idle and (self.arrival is None or widget is self.selectors[-1]),
                         readonly=widget is self.selectors[0])
        for button, enabled in (
            (self.teach_start, live), (self.place_button, idle and inputs.teach.is_file()),
            (self.scan_plan, scan), (self.scan_move, scan and execute),
            (self.scan_confirm_button, self.step == "run" and can_confirm),
            (self.p2_plan, scan and self.p1_baseline and self.arrival is None),
            (self.p2_capture, scan and self.p1_baseline and self.arrival is None and execute),
            (self.p2_apply, live and self.p2_report is not None),
            (self.estimate_button, idle and self.result is not None and inputs.reference.is_file() and self.arrival is None),
            (self.touch_fit, idle and self.touch_ready and self.arrival is None and set(TOUCH_LABELS) <= self.touch_labels),
            (self.arrive_plan, arrive), (self.arrive_move, arrive and execute),
            (self.leave_plan, leave), (self.leave_move, leave and execute),
            (self.short_entry, idle), (self.cancel_button, self.command is not None or self.posture_busy),
            (self.confirm_button, can_confirm),
        ):
            self._enable(button, enabled)
        self._enable(self.run_box, idle and self.arrival is None and bool(self.captures), readonly=True)
        self._enable(self.approach_target_box, idle and self.arrival is None, readonly=True)
        self._enable(self.approach_node, idle and self.arrival is None, readonly=True)
        for button in self.teach_keys:
            self._enable(button, self.teach_ready)
        for button in self.touch_buttons:
            self._enable(button, live and self.touch_ready and not self.arrival)

    def _teach(self):
        self._start("teach", "--joint", self.files.joint, "--dir", self.files.work)

    def _teach_key(self, key):
        if self.teach_ready and (key == "q" or self._arm_still()):
            if not self.command.send(key):
                self.status.set("교시 입력을 보내지 못했습니다.")

    def _place(self):
        inputs = self.files
        args = ["--joint", inputs.joint, "--teach", inputs.teach, "--out", inputs.work]
        self._start("place", *args)

    def _record_landmark(self, name):
        point = self._landmark_xyz(name)
        if point is not None and self._arm_still():
            self._start("record-landmark", "--records", self.landmark_records, "--label", name,
                        "--expected-mode", self.gui.hbeam_mode, "--model-mm", *(f"{v:.9f}" for v in point))

    def _fit_landmarks(self):
        self._start("fit-placement", "--records", self.landmark_records, "--out", self.landmark_fit_file,
                    "--point-sigma-mm", self.point_sigma.get(), "--max-residual-mm", self.residual_limit.get())

    def _apply_landmarks(self):
        if any(pending_arrival(result) for joint in JOINTS.values()
               for result in HBeamFiles(self.files.session, joint).captures().values()):
            self.status.set("기록된 접근에서 복귀한 뒤 실측 배치를 적용하세요.")
            return
        if messagebox.askyesno("실측 배치 적용", "실측 배치를 저장합니다. GUI를 다시 시작한 뒤 각 조인트의 배치를 다시 계산하세요.",
                               parent=self.gui.root):
            self._start("apply-placement", "--records", self.landmark_records, "--fit", self.landmark_fit_file)

    def _scan(self, execute, *, post_p1=False, on_finished=None):
        inputs = self.files
        if not inputs.placement_matches_teach(self.site_placement):
            self.reload_results()
            self.status.set("현재 교시 기록으로 배치를 계산하세요.")
            return
        flags = ("--capture-only", "--confirm", "once") if execute or post_p1 else ()
        if post_p1:
            if not self.p1_baseline or self.arrival is not None:
                return
            if execute and not messagebox.askokcancel(
                    "P1 Root 완료 확인", "선택한 용접 전 스캔의 시험체에서 P1 Root 용접을 완료했습니까?\n"
                    "RViz에서 경로를 확인한 뒤 RUN으로 재스캔을 시작합니다."):
                return
            flags += ("--p1-baseline", self.result)
        # The P1 rescan keeps the baseline's view. A normal 3G scan gets its view from the saved teaching.
        view = () if post_p1 else scan_view_args(inputs.joint)
        callback = {"on_finished": on_finished} if on_finished is not None else {}
        self._start("run", "--joint", inputs.joint, "--global-input", inputs.placement, "--out-root", inputs.work / "runs",
                    "--cell-reference", inputs.reference, *flags, *view, execute=execute, **callback)

    def _estimate(self):
        self._start("estimate", "--result", self.result, "--cell-reference", self.files.reference)

    def _apply_p2(self):
        if self.command is not None:
            return
        gui = self.gui
        if gui.welding_position != "3G":
            self.status.set("Welding에서 3G 작업을 선택한 뒤 P2를 적용하세요.")
            return
        if reason := self._live_blocker("apply-p2") or self._motion_blocker():
            self.status.set(reason)
            return
        result = self.result
        if not result or not self.p2_report:
            return
        try:
            path, report = load_p2(result, verify_sources=False)
            details = "\n".join(
                f"{end.upper()} · 비드 높이 보정 {1000 * s['height_change_m']:+.2f} mm · {s['n_profiles']}개 프로파일\n"
                + "   기존 교시 대비 XYZ " + ", ".join(f"{d:+.2f}" for d in s["taught_tcp_shift_world_mm"]) + " mm"
                for end, s in report["ends"].items())
            if not messagebox.askokcancel("P2 Cap 보정 검토", f"기준 스캔 {Path(report['baseline']).parent.name}\n"
                                          f"재스캔 {result.parent.name}\n{details}\n\n3G의 P2 자세와 용접 조건을 적용합니다."):
                return
            checked_path, checked = load_p2(result)
            if checked_path != path or checked != report:
                raise ValueError("검토 중 결과가 바뀌었습니다. 새 결과를 확인하세요.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.status.set(f"P2 보정 적용 실패 · {error}")
            return
        if reason := self._live_blocker("apply-p2") or self._motion_blocker():
            self.status.set(reason)
            return
        if gui.hbeam_params_panels["3G"].apply_pass(2, corrected_poses={"source": path, "states": report["states"]}):
            self.status.set("P2 보정 조건을 불러왔습니다 · MoveIt IK와 새 교시 결과는 로그에서 확인하세요.")
        else:
            self.status.set("P2 적용 실패 · GUI 로그를 확인하세요.")

    def _record_touch(self, label):
        if self._arm_still():
            self._start("record-touch", "--records", self.result.parent / "gui_touches.yaml", "--label", label)

    def _touch(self):
        work = self.result.parent
        self._start("touch", "--joint", self.files.joint, "--result", self.result, "--records", work / "gui_touches.yaml",
                    "--labels", *TOUCH_LABELS, "--out", work / "gui_correction.json")

    def _arrive(self, execute):
        if self.command is not None or self.result is None or self.arrival is not None:
            return
        if not self.p1_rescan:
            correction_path, _correction = latest_touch_correction(self.result)
            if correction_path is None:
                self.reload_results()
                self.status.set("이 조인트의 A/B 접촉을 기록하고 보정을 계산하세요.")
                return
        number = APPROACH_TARGETS[self.approach_target.get()]
        if self.p1_rescan and (number != 2 or self.p2_report is None):
            self.status.set("P1 후 재스캔의 P2 보정을 먼저 계산하세요.")
            return
        try:
            clearance = float(self.stop_short.get())
            if not math.isfinite(clearance) or clearance < 0:
                raise ValueError
        except ValueError:
            self.status.set("정지 거리는 0 이상인 mm 값으로 입력하세요.")
            return
        work = self.result.parent
        node = self.node_name.get()
        out = work / "arrivals" / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{'p' + str(number) if number else 'top'}_{node}"
        target = ("--weld-pass", number) if number else ("--point", "groove_top", "--correction", correction_path)
        self._start("arrive", "--result", self.result, "--node", node, *target, "--cell-reference", self.files.reference,
                    "--stop-short-mm", clearance, "--out", out, execute=execute)

    def _leave(self, execute):
        self._start("leave", "--arrive", self.arrival, "--cell-reference", self.files.reference, execute=execute)

    def _arm_still(self):
        self.gui._sync_keyboard_fast_jog()
        if self.gui.keyboard_velocity_active_key is not None or self.gui.keyboard_velocity_switching:
            self.status.set("팔을 정지한 뒤 기록하세요.")
            return False
        return True

    def _start(self, step, *args, execute=False, on_finished=None):
        if (self.command is not None or getattr(self, "posture_busy", False)
                or getattr(getattr(self, "development", None), "active", False)):
            return
        gui = self.gui
        if step in LIVE_STEPS:
            if reason := self._live_blocker(step):
                self.status.set(reason)
                self._controls()
                return
        if step in MOTION_STEPS:
            if reason := self._motion_blocker():
                self.status.set(reason)
                self._controls()
                return
            args += ("--expected-mode", gui.hbeam_mode)
            if execute:
                if not gui.execution_allowed:
                    return
                args += ("--execute",)
        self.step = step
        self.stopping = False
        self._command_finished = on_finished
        self.command = command = HBeamCommand(self.tool)
        if step in LIVE_STEPS:
            gui.lock_hbeam_navigation(True)
        if self.jog_blocked:
            gui._refresh_keyboard_fast_context()
        if step == "run":
            prefix = "P1 후 재스캔" if "--p1-baseline" in args else "스캔"
            self.scan_title = f"{prefix} {'수집' if execute else '계획'}"
            self.scan_message = self.scan_detail = self.scan_preview_message = ""
        self.status.set(f"{self.scan_title if step == 'run' else step} 진행 중")
        self._controls()
        threading.Thread(target=self._worker, args=(command, (step, *args), execute), daemon=True).start()

    def _terminal(self, step, line):
        """The step's output also in the GUI's terminal / ROS log (worker thread; rclpy loggers are thread safe)."""
        node = getattr(self.gui, "node", None)
        if node is not None:
            node.get_logger().info(f"[H-beam {step}] {line}")

    def _worker(self, command, args, execute):
        step = args[0]
        started = time.monotonic()
        self._terminal(step, "$ hbeam " + " ".join(map(str, args)))

        def on_line(line):
            self._terminal(step, line)
            self.gui.post(self._line, command, line, execute)
        try:
            if args[0] in {"record-touch", "weld-record", "record-landmark", "apply-placement"} and not self.gui.node.wait_until_arm_stopped("right", timeout=1.5):
                self._terminal(step, "오른팔의 정지 상태를 확인하지 못했습니다.")
                self.gui.post(self._line, command, "오른팔의 정지 상태를 확인하지 못했습니다.", False)
                rc = 1
            else:
                rc = command.run(args, on_line)
        except OSError as error:
            self._terminal(step, str(error))
            self.gui.post(self._line, command, str(error), False)
            rc = 1
        self._terminal(step, f"exit code {rc} · total {time.monotonic() - started:.2f} s")
        self.gui.post(self._finished, command, rc)

    def _line(self, command, line, execute):
        if self.command is not command:
            return
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, line + "\n")
        if int(self.log.index("end-1c").split(".")[0]) > 400:
            self.log.delete("1.0", "2.0")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)
        if self.step == "run" and line.strip():
            self.scan_detail = line.strip()
            if line.startswith("RVIZ PREVIEW READY:"):
                self.scan_preview_message = "RViz에 이동 미리보기 표시"
            elif line.startswith("RVIZ RESULT READY:"):
                self.scan_preview_message = "RViz에 스캔 결과 표시"
            elif line.startswith("RVIZ PREVIEW UNAVAILABLE:"):
                self.scan_preview_message = "RViz 미리보기 생성 실패 · 로그 확인"
            if line.startswith("[plan] end visibility ") and not self.scan_title.startswith("P1 후"):
                missed = "·".join(end for end in ("S", "E") if f"{end} NOT observed" in line)
                self.scan_message = f"{missed} 끝점이 한 방향 이상에서 보이지 않을 것으로 계산됐습니다." if missed else ""
        if self.stopping:
            return
        if self.step == "teach" and line.startswith("Move the arm with KIRO's system"):
            self.teach_ready = True
            self.status.set("팔을 움직여 자세를 잡고 각 기록 버튼을 누르세요.")
            self._controls()
        if execute and (channel := confirm_channel(self.step, line)):
            self.confirmation = channel
            self.full_scan_confirmation = False
            if self.step == "run":
                move = line.removeprefix("CONFIRM ").partition(":")[0]
                self.full_scan_confirmation = move == "bf_scan"
                if self.full_scan_confirmation:
                    self.status.set("전체 스캔 승인 대기 · RViz에서 접근부터 후퇴까지 확인한 뒤 RUN을 한 번 누르세요.")
                else:
                    stage = SCAN_APPROVAL_STAGES.get(move, move)
                    self.status.set(f"{stage} 승인 대기 · 경로를 확인한 뒤 현재 이동 승인 (RUN)을 누르세요.")
            else:
                self.status.set(line)
            self._controls()

    def _confirm(self):
        channel = self.confirmation
        if self.command is None or self.stopping or channel is None or not self.gui.execution_allowed:
            return
        if channel == "service" and not self.confirm_service.service_is_ready():
            self.status.set("스캔 서버에 연결되면 현재 이동 승인을 다시 누르세요.")
            self._controls()
            return
        self.confirmation = None
        full_scan = self.full_scan_confirmation
        if channel == "stdin":
            if not self.command.send("RUN"):
                self.status.set("이동 승인을 보내지 못했습니다.")
            self._controls()
            return
        self.status.set("이동 승인 응답 대기 중")
        self._controls()
        future = self.confirm_service.call_async(SetBool.Request(data=True))
        command = self.command
        future.add_done_callback(lambda reply: self.gui.post(self._confirm_reply, command, reply, full_scan))

    def _confirm_reply(self, command, future, full_scan=False):
        if self.command is command and not self.stopping and self.confirmation is None:
            try:
                reply = future.result()
                approved = "전체 스캔 실행 중 · 중지 버튼으로 멈출 수 있습니다." if full_scan else "이동 승인됨 · 다음 구간 안내를 기다리세요."
                self.status.set(approved if reply.success else reply.message)
            except Exception as error:
                self.status.set(f"이동 승인 실패 · {error}")
            self._controls()

    def cancel(self):
        development = getattr(self, "development", None)
        if development is not None:
            development.stop()
        if getattr(self, "posture_busy", False):
            self.gui.sequence_stop_requested = True
            self.gui.node.cancel_active_motion()
        if self.command is not None:
            self.stopping = True
            self.confirmation = None
            self.teach_ready = False
            self.status.set("중지 요청 중")
            self.command.cancel()
            self._controls()

    def _finished(self, command, rc):
        if self.command is not command:
            return
        step = self.step
        completion = getattr(self, "_command_finished", None)
        self._command_finished = None
        # read by the H-beam sequence (operator 2026-11-23): which step ended, how, and whether it was stopped
        self.last_finished = {"step": step, "rc": rc, "stopped": bool(self.stopping), "command": command}
        self.command = self.step = self.confirmation = None
        if step in LIVE_STEPS:
            self.gui.lock_hbeam_navigation(False)
        self.teach_ready = False
        self.status.set(f"{step} 완료" if rc == 0 else f"{step} 종료 · 로그 확인 (코드 {rc})")
        if step == "apply-placement" and rc == 0:
            self.status.set("실측 배치 저장됨 · GUI를 다시 시작한 뒤 조인트 배치를 계산하세요.")
        if step == "teach" and rc == 0 and not self.stopping:
            # operator 2026-11-23: every saved teach (i / s / e) becomes the H-BEAM PARAMS scan postures right away
            sense = getattr(self.gui, "hbeam_sense_pose_panel", None)
            position = {"top_flange": "1G", "web": "3G"}.get(self.files.joint)
            if sense is not None and position is not None and self.files.teach.is_file():
                sense.save_teach(position)
        if step == "run":
            if self.stopping:
                self.scan_message = f"{self.scan_title} 중지됨"
            elif rc == 0:
                self.scan_message = " · ".join(filter(None, (
                    f"{self.scan_title} 완료", self.scan_preview_message, self.scan_message,
                )))
            else:
                detail = self.scan_detail[:230] or f"아래 로그 확인 (코드 {rc})"
                self.scan_message = f"{self.scan_title} 실패 · {detail}"
            self.status.set(self.scan_message)
        captured = step == "run" and rc == 0 and self.scan_title.endswith("수집")
        if step == "run" and not captured:
            self._controls()
        else:
            reload_index = captured or step in {"teach", "place", "record-landmark", "fit-placement", "apply-placement"}
            self.reload_results(reset=captured, refresh_captures=reload_index)
        if completion is not None and rc == 0 and not self.stopping:
            completion()
