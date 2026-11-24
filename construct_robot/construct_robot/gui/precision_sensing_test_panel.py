"""TASK › Scan: 1G / 3G sub-tabs: local scan (C -> D -> C) + KIRO groove estimate; 1G also four-pass torch orientations and TCP calibration.

The Hongik server scan / result inspection, the Hongik post-weld scan, the original KIRO pass motion, the estimated
pose move and the P1-P4 truth correction were removed (operator 2026-11-05): the hand-eye calib carries the
position fix, and the four-pass targets always use the design bead layout without a correction.
"""

import copy
import math
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np
import yaml

from construct_robot.core.precision_sensing_inspection import MAX_1G_SEAM_TILT_DEG, finite_values
from construct_robot.core.tcp_calibration import random_pivot_plan
from construct_robot.application.direct_scan import (
    DirectScanController, check_scan_coverage, estimate_summary, latest_scan_dir, load_scan_pose, run_estimate,
    scan_setup_check,
)
from construct_robot.application import scan_correction, scan_four_pass, tcp_calibration, wire_tip_pivot
from construct_robot.application.scan_weld_cycle import export_post_weld_ply
from construct_robot.core.scan_motion import check_scan_line
from construct_robot.io.scan_calib import kiro_calib_path_3g
from construct_robot.io.scan_paths import post_weld_scan_root, scan_results_root_3g
from construct_robot.io.scan_cycle_log import record_cycle_event
from construct_robot.io.teaching_yaml import save_initial_state_yaml, teaching_config_dir

ESTIMATOR = "kiro"
# the bead layout of passes 2-4 relative to the root (pass_design_layout.yaml)
RELATIVE_MODEL = "design_layout"
# Scan tab keyboard shortcuts (right-arm Keyboard Teaching), by key mode.
SCAN_KEY_POINTS = {"o": "local_start", "k": "local_end"}
SCAN_3G_KEY_POINTS = {"o": "3g_start", "k": "3g_end"}
SCAN_POINT_LABELS = {"local_start": "C", "local_end": "D", "3g_start": "3G C", "3g_end": "3G D"}
SCAN_KINDS = {"1G": ("local_start", "local_end"), "3G": ("3g_start", "3g_end")}
ORIENTATION_KEYS = {"i": (1, 3), "o": (2,), "p": (4,)}
TCP_CAL_KEYS = {"i": "sample"}
# Calibration landmarks (operator 2026-11-09 / 11-12): the wire tip on the groove features at both plate ends.
# Saved apart from the welding path (scan_teaching/landmarks_<1g|3g>.yaml), never into the Welding I..L states.
LANDMARK_KEYS = {"i": "wall_root_start", "o": "bevel_root_start", "p": "bevel_top_start",
                 "j": "wall_root_goal", "k": "bevel_root_goal", "l": "bevel_top_goal"}
LANDMARK_LABELS = {"wall_root_start": "시작 끝 직각면-루트 모서리", "bevel_root_start": "시작 끝 베벨-루트 모서리",
                   "bevel_top_start": "시작 끝 베벨 윗꼭짓점", "wall_root_goal": "끝 쪽 직각면-루트 모서리",
                   "bevel_root_goal": "끝 쪽 베벨-루트 모서리", "bevel_top_goal": "끝 쪽 베벨 윗꼭짓점"}
SCAN_KEY_MODES = {"scan_poses": "O / K = 1G 스캔 C / D",
                  "scan_poses_3g": "O / K = 3G 스캔 C / D",
                  "orientation": "I = P1 + P3 · O = P2 · P = P4 토치 자세",
                  "tcp_cal": "I = TCP 캘리브레이션 샘플 (와이어 끝 한 점 고정)"}



def _latest_estimated(root):
    """The newest scan folder under root with a groove estimate (None when there is none)."""
    folders = sorted((p for p in Path(root).glob("*_scan") if (p / "hongik_estimate" / "estimate.json").is_file()),
                     key=lambda p: p.name)
    return folders[-1] if folders else None

def tcp_calibration_angle(a, b):
    """Rotation [deg] between two xyzw quaternions."""
    dot = abs(float(np.dot(np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


class PrecisionSensingTestPanel:
    def __init__(self, host, parent):
        self.host = host
        self.busy = False
        self.capturing = False
        self.estimating = False
        self.direct = None
        self.viz = None
        self.touch_run = None
        self._tab_states = {}
        self.scan_folder = Path(teaching_config_dir()) / "scan_teaching"
        self.estimate_scan_dir = None
        self.scan_key_mode = tk.StringVar(value="scan_poses")
        # Keyboard Teaching keys on this tab: "scan" (C / D, torch orientations, TCP samples) or "landmark" (I / O / P /
        # J / K / L = calibration landmarks, LANDMARK_KEYS; the Welding path states are not touched)
        self.key_target = tk.StringVar(value="scan")
        self.key_target_text = tk.StringVar(value="")
        self.scan_speed_mm_s = tk.StringVar(value="30")
        self.weld_direction = tk.StringVar(value="E->S")
        self.scan_poses_text = tk.StringVar(value="")
        self.direct_status = tk.StringVar(value="")
        self.estimate_text = tk.StringVar(value="")
        self.four_pass_text = tk.StringVar(value="")
        self.tcp_cal_text = tk.StringVar(value="")
        self.result_start = tk.StringVar(value="-")
        self.result_end = tk.StringVar(value="-")
        self.result_groove = tk.StringVar(value="스캔 결과 없음")
        self.result_setup = tk.StringVar(value="")
        self.result_kind = tk.StringVar(value="스캔 결과")
        self.result_waits = tk.StringVar(value="")
        self.estimate_buttons, self.scan_buttons = {}, {}
        self.cancel_buttons = []
        self._build_result(parent)
        switch = ttk.Frame(parent)
        switch.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(switch, text="키보드 티칭 키:").pack(side=tk.LEFT)
        for value, text in (("scan", "스캔 자세 (C/D · 토치 자세 · TCP 샘플)"),
                            ("landmark", "랜드마크 IOPJKL (캘리브레이션)")):
            ttk.Radiobutton(switch, text=text, value=value, variable=self.key_target,
                            command=self._key_target_changed).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(switch, textvariable=self.key_target_text).pack(side=tk.LEFT, padx=(10, 0))
        # 1G / 3G sub-tabs; the tab picks the O / K scan-pose keys (1G C / D or 3G C / D)
        self.kind_notebook = ttk.Notebook(parent)
        self.kind_notebook.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.kind_pages = {}
        for kind in SCAN_KINDS:
            self.kind_pages[kind] = ttk.Frame(self.kind_notebook, padding=4)
            self.kind_notebook.add(self.kind_pages[kind], text=f"  {kind} 스캔  ")
        self._build_scan(self.kind_pages["1G"], "1G")
        self._build_four_pass(self.kind_pages["1G"])
        self._build_tcp_calibration(self.kind_pages["1G"])
        self._build_scan(self.kind_pages["3G"], "3G")
        self._build_pivot_3g(self.kind_pages["3G"])
        self.kind_notebook.bind("<<NotebookTabChanged>>", self._kind_tab_changed)
        self.refresh_scan_poses()
        try:
            self.estimate_scan_dir = latest_scan_dir()
        except ValueError:
            self.estimate_scan_dir = None
        self.show_four_pass()
        self.show_tcp_calibration()
        self.show_saved_result(self.estimate_scan_dir)

    @property
    def bridge(self):
        return self.host.node.precision_sensing_test

    # ---- layout ----------------------------------------------------------------------------------------------

    def _build_result(self, parent):
        box = ttk.LabelFrame(parent, text="스캔 결과 · 용접 시작 / 끝 지점 (P1 루트, World mm)", padding=8)
        box.pack(fill=tk.X, pady=5)
        ttk.Label(box, textvariable=self.result_kind, font=("TkDefaultFont", 11, "bold")).grid(
            row=4, column=0, columnspan=2, sticky=tk.W)
        for row, (label, var) in enumerate((("시작", self.result_start), ("끝", self.result_end))):
            ttk.Label(box, text=label, font=("TkDefaultFont", 13, "bold")).grid(row=row, column=0, sticky=tk.W, padx=(0, 10))
            ttk.Label(box, textvariable=var, font=("TkFixedFont", 13, "bold")).grid(row=row, column=1, sticky=tk.W)
        ttk.Label(box, textvariable=self.result_groove).grid(row=2, column=0, columnspan=2, sticky=tk.W, pady=(4, 0))
        self.result_setup_label = ttk.Label(box, textvariable=self.result_setup, wraplength=1060, justify=tk.LEFT)
        self.result_setup_label.grid(row=3, column=0, columnspan=2, sticky=tk.W)
        ttk.Label(box, textvariable=self.result_waits, wraplength=1060, justify=tk.LEFT).grid(
            row=5, column=0, columnspan=2, sticky=tk.W)

    def _set_result(self, ends_mm, weld_direction, groove, scan_dir, kind="1G"):
        """ends_mm: {"S": xyz, "E": xyz} root corner ends (mm). 1G: start = E for E->S (the default), else S;
        3G: welding up, start = the lower end."""
        if kind == "3G":
            start, goal = ("S", "E") if ends_mm["S"][2] < ends_mm["E"][2] else ("E", "S")
        else:
            start, goal = ("E", "S") if weld_direction != "S->E" else ("S", "E")
        self.result_kind.set(f"{kind} 스캔" + (" · 아래 → 위 용접" if kind == "3G" else ""))
        fmt = lambda p: "(" + ", ".join(f"{float(v):8.1f}" for v in p) + ")"
        self.result_start.set(fmt(ends_mm[start]))
        self.result_end.set(fmt(ends_mm[goal]))
        g = groove or {}
        self.result_groove.set(
            f"길이 {g.get('length_mm', float('nan')):.1f} · 깊이 {g.get('depth_mm', float('nan')):.2f} · "
            f"베벨 {g.get('bevel_deg_from_vertical', float('nan')):.1f}° · 루트갭 {g.get('root_gap_mm', float('nan')):.2f} mm · "
            f"{Path(scan_dir).name if scan_dir else ''}")
        try:
            check = scan_setup_check(scan_dir, calibrated=(kind == "1G"))
            if kind == "3G" and kiro_calib_path_3g().name != "eoat_kiro_handeye_3g.yaml":
                check["warnings"].append("3G 캘리브레이션 없음 (1G 값 사용 중): 3G 자세에서 I/J 기준점 보정 필요")
            v = check["values"]
            head = (f"스캔 자세: 거리 {v['standoff_mm']:.0f} mm · 홈 {v['groove_x_mm']:+.0f} mm · "
                    f"끝 여유 {v['margin_start_mm']:.0f}/{v['margin_end_mm']:.0f} mm · 자세 차 {v['orientation_change_deg']:.1f}°")
            self.result_setup.set(head + (" · OK" if not check["warnings"] else "\n⚠ " + "\n⚠ ".join(check["warnings"])))
            self.result_setup_label.configure(foreground="#137333" if not check["warnings"] else "#b3261e")
        except Exception as error:
            self.result_setup.set(f"스캔 자세 점검 불가: {error}")

    def show_saved_result(self, scan_dir, kind="1G"):
        """Start / end of a scan's saved KIRO estimate (estimate.json), if any."""
        try:
            import json
            est = json.loads((Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text())
            ends = {k: [v * 1000.0 for v in est["ends"][k]["point_m"]] for k in ("S", "E")}
            self._set_result(ends, est.get("weld_direction", "E->S"), est.get("groove"), scan_dir, kind)
        except (OSError, KeyError, TypeError, ValueError):
            pass

    def _build_scan(self, parent, kind):
        title = ("1G 스캔 · C → D → C + 홈 추정 (ROBOT MOVES)" if kind == "1G" else
                 "3G 스캔 · 세로 이음선, 홈이 로봇을 향함 · C → D → C + 홈 추정 (ROBOT MOVES)")
        box = ttk.LabelFrame(parent, text=title, padding=8)
        box.pack(fill=tk.X, pady=5)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        for which in SCAN_KINDS[kind]:
            ttk.Button(row, text=f"현재 자세 → {SCAN_POINT_LABELS[which]} 저장",
                       command=lambda w=which: self.capture_scan_point(w)).pack(side=tk.LEFT, padx=(0, 6))
        button = ttk.Button(row, text="스캔 C → D → C (ROBOT MOVES)", command=lambda: self.start_local_scan(kind))
        button.pack(side=tk.LEFT, padx=(6, 6))
        self.scan_buttons[kind] = button
        estimate = ttk.Button(row, text="최근 스캔 다시 추정", command=lambda: self.start_estimate(None, kind))
        estimate.pack(side=tk.LEFT)
        self.estimate_buttons[kind] = estimate
        cancel = ttk.Button(row, text="취소", command=self.cancel_direct_scan, state=tk.DISABLED)
        cancel.pack(side=tk.LEFT, padx=(6, 0))
        self.cancel_buttons.append(cancel)
        ttk.Label(row, text="속도 mm/s").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Entry(row, textvariable=self.scan_speed_mm_s, width=5).pack(side=tk.LEFT, padx=(3, 0))
        if kind == "1G":
            self.local_button, self.estimate_button = button, estimate
            self.direct_cancel_button = cancel
            ttk.Label(row, text="용접 방향").pack(side=tk.LEFT, padx=(12, 0))
            ttk.Combobox(row, textvariable=self.weld_direction, values=("E->S", "S->E", "alternate"),
                         state="readonly", width=6).pack(side=tk.LEFT, padx=(3, 0))
        ttk.Button(row, text="RViz", command=lambda k=kind: self.show_estimate(None, kind=k)).pack(side=tk.LEFT, padx=6)
        if kind == "3G":
            touch = ttk.Frame(box)
            touch.pack(fill=tk.X, pady=(4, 0))
            ttk.Button(touch, text="터치 보정 P1 빌드 (시퀀스)", command=self.host.build_groove_touch_3g).pack(side=tk.LEFT)
            ttk.Label(touch, text="스캔 후: goal → start 순서로 대기 → 바닥(-Y) → 바닥 2.5 mm 위에서 벽(옆) 터치 0.5 mm/s → P1 = 바닥 "
                                  "높이, 와이어 중심 벽에서 2.5 mm (공칭 갭/2) · Sequence에서 Execute (아크 없음) · 끝나면 "
                                  "Load Selected Pass",
                      wraplength=900, justify=tk.LEFT).pack(side=tk.LEFT, padx=8)
        ttk.Label(box, textvariable=self.scan_poses_text, wraplength=1060).pack(anchor=tk.W, pady=(4, 0))
        ttk.Label(box, textvariable=self.estimate_text, wraplength=1060, justify=tk.LEFT).pack(anchor=tk.W)
        ttk.Label(box, textvariable=self.direct_status, wraplength=1060).pack(anchor=tk.W)
        keys = ttk.Frame(box)
        keys.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(keys, text="키:").pack(side=tk.LEFT)
        own = "scan_poses" if kind == "1G" else "scan_poses_3g"
        for mode, text in SCAN_KEY_MODES.items():
            if mode in ("scan_poses", "scan_poses_3g") and mode != own:
                continue
            if kind == "3G" and mode == "tcp_cal":
                continue
            ttk.Radiobutton(keys, text=text, value=mode, variable=self.scan_key_mode).pack(side=tk.LEFT, padx=(6, 0))

    def _build_pivot_3g(self, parent):
        box = self.host._create_toggle_section(parent, "scan_pivot_3g", "3G 토치 자세 (회전) 캘리브레이션", expanded=True)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Button(row, text="회전 캘리브레이션 3G · 종료점 베벨 꼭짓점 (ROBOT MOVES)",
                   command=lambda: self.start_pivot_calibration("3G")).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="정지", command=self.stop_touch_calibration).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(box, text="최근 3G 스캔의 종료점(위쪽 끝) 베벨 윗꼭짓점에서 +Y(로봇 쪽) 50 mm로 이동 → 키보드 ON → 터치하면 "
                            "자동 OFF → +Y 50 mm 물러나 자세 회전 → 반복 (7자세: 3G I 자세 + 용접 자세(I/J, 루트/필/캡) 주변 랜덤 기울기 "
                            "10~20° · 트위스트 ±20° · 토치축-판 법선 40° 이내, 한 자세 건너뛰어도 추정되게 선택) → 와이어 끝 + 3G 핸드아이 "
                            "자동 적용 (I/J 정답으로 확인) → 3G 다시 추정", wraplength=1060, justify=tk.LEFT).pack(anchor=tk.W)
        ttk.Label(box, textvariable=self.tcp_cal_text, wraplength=1060, justify=tk.LEFT).pack(anchor=tk.W)

    def current_kind(self):
        return "3G" if self.kind_notebook.index(self.kind_notebook.select()) == 1 else "1G"

    def _key_target_changed(self):
        if self.key_target.get() != "landmark":
            self.key_target_text.set("")
            return
        kind = self.current_kind()
        self.key_target_text.set(
            f"{kind} 랜드마크 → {self.landmark_path(kind).name} · I/O/P = 시작 끝 직각면-루트 / 베벨-루트 / 베벨 윗꼭짓점, "
            "J/K/L = 끝 쪽 같은 점 (용접 경로 I..L은 안 바뀜)")

    def _kind_tab_changed(self, _event=None):
        """The 3G tab uses O / K for the 3G scan poses; back on 1G they are the 1G ones again."""
        kind = self.current_kind()
        self.scan_key_mode.set("scan_poses_3g" if kind == "3G" else (
            "scan_poses" if self.scan_key_mode.get() == "scan_poses_3g" else self.scan_key_mode.get()))
        self._key_target_changed()

    def _build_four_pass(self, parent):
        box = self.host._create_toggle_section(
            parent, "scan_four_pass", "4패스 토치 자세",
            expanded=False)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        for passes in ORIENTATION_KEYS.values():
            name = " + ".join(f"P{k}" for k in passes)
            ttk.Button(row, text=f"현재 토치 → {name} 자세 저장",
                       command=lambda p=passes: self.capture_orientation(p)).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="4패스 티칭 쓰기 → Welding 4-PASS에 불러오기",
                   command=self.write_four_pass).pack(side=tk.LEFT, padx=(10, 6))
        ttk.Label(box, textvariable=self.four_pass_text, wraplength=1060, justify=tk.LEFT,
                  font=("TkFixedFont", 9)).pack(anchor=tk.W)

    def _build_tcp_calibration(self, parent):
        box = self.host._create_toggle_section(
            parent, "scan_tcp_calibration", "TCP / 터치 캘리브레이션",
            expanded=False)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Button(row, text="샘플 추가 (현재 TCP)", command=self.capture_tcp_sample).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="계산 + 와이어 끝 저장", command=self.compute_tcp_calibration).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="샘플 지우기", command=self.clear_tcp_samples).pack(side=tk.LEFT, padx=(0, 6))
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="자동 터치 · 최대 기울기 °").pack(side=tk.LEFT)
        self.touch_tilt_deg = tk.StringVar(value="35")
        ttk.Spinbox(row, from_=10, to=35, increment=5, width=4, textvariable=self.touch_tilt_deg).pack(side=tk.LEFT, padx=(2, 6))
        ttk.Button(row, text="터치 캘리브레이션 시작 (ROBOT MOVES)", command=self.start_touch_calibration).pack(side=tk.LEFT, padx=(4, 6))
        ttk.Button(row, text="정지", command=self.stop_touch_calibration).pack(side=tk.LEFT, padx=(0, 6))
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(row, text="회전 캘리브레이션 · 꼭짓점 (ROBOT MOVES)",
                   command=self.start_pivot_calibration).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="정지", command=self.stop_touch_calibration).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(row, text="최근 1G 스캔의 베벨 꼭짓점(시작 쪽 끝단) 50 mm 위로 이동 → 키보드 ON → 터치하면 자동 OFF → "
                            "50 mm 위에서 자세 회전 → 반복 (7자세) → 자동 적용").pack(side=tk.LEFT)
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(row, text="와이어 돌출 mm").pack(side=tk.LEFT)
        doc = tcp_calibration.load_offset_doc() or {}
        self.wire_stickout_mm = tk.StringVar(value=f"{float(doc.get('stickout_mm', 18.0)):g}")
        ttk.Spinbox(row, from_=5, to=40, increment=0.5, width=6, textvariable=self.wire_stickout_mm).pack(
            side=tk.LEFT, padx=(4, 6))
        ttk.Button(row, text="적용", command=self.apply_wire_stickout).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(row, text="와이어를 자르거나 길이를 바꾸면 입력 → 와이어 끝이 토치 축 방향으로 이동 (RViz: right_wire_tip)"
                  ).pack(side=tk.LEFT)
        ttk.Label(box, textvariable=self.tcp_cal_text, wraplength=1060, justify=tk.LEFT).pack(anchor=tk.W)

    # ---- scan poses ------------------------------------------------------------------------------------------

    def scan_point_path(self, which):
        return self.scan_folder / f"scan_{which}.yaml"

    def refresh_scan_poses(self):
        """Show the taught local scan TCP positions C / D (World mm)."""
        positions = {}
        for which in SCAN_POINT_LABELS:
            try:
                with self.scan_point_path(which).open(encoding="utf-8") as stream:
                    tcp = (yaml.safe_load(stream) or {})["tcp_pose_world"]["position_m"]
                positions[which] = finite_values((tcp["x"], tcp["y"], tcp["z"]), 3)
            except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
                positions[which] = None
        lines = []
        for kind, (first, second) in SCAN_KINDS.items():
            parts = [f"{SCAN_POINT_LABELS[w]} " + ("티칭 안 됨" if positions[w] is None else
                     "(" + ", ".join(f"{v * 1000.0:.1f}" for v in positions[w]) + ")") for w in (first, second)]
            if positions[first] is not None and positions[second] is not None:
                parts.append(f"선 {math.dist(positions[first], positions[second]) * 1000.0:.1f} mm")
            lines.append(f"{kind}: " + " · ".join(parts))
        self.scan_poses_text.set("스캔 자세 TCP (World mm) · " + "  |  ".join(lines))

    def show_error(self, text):
        self.direct_status.set(f"ERROR · {text}")
        self.host.error(text)

    def landmark_path(self, kind):
        return self.scan_folder / f"landmarks_{kind.lower()}.yaml"

    def capture_landmark(self, key):
        """Save the current wire tip (measured joints FK + the calibrated wire tip) as a calibration landmark of the
        selected 1G / 3G tab. The latest point per landmark is kept under "points"; every capture is also appended to
        "history". No motion; the Welding teaching is not touched."""
        name = LANDMARK_KEYS[key]
        kind = self.current_kind()
        if self.busy or self.capturing:
            self.show_error("Wait for the active scan / capture to finish")
            return
        node, path = self.host.node, self.landmark_path(kind)
        self.capturing = True
        self.direct_status.set(f"{kind} 랜드마크 {key.upper()} ({LANDMARK_LABELS[name]}) 저장 중 (측정 관절)...")

        def run():
            try:
                from construct_robot.core.scan_reference import quat_matrix
                from construct_robot.io.teaching_yaml import atomic_text_writer
                names, positions, tcp, provenance = node.capture_measured_teaching_snapshot(
                    "right_manipulator", f"landmark_{name}")
                p = np.array([tcp.position.x, tcp.position.y, tcp.position.z], float)
                q = [tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w]
                tip = tcp_calibration.load_offset()
                wire = None if tip is None else p + quat_matrix(q) @ np.asarray(tip, float)
                entry = {"key": key.upper(), "label": LANDMARK_LABELS[name],
                         "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
                         "wire_tip_world_m": None if wire is None else [float(v) for v in wire],
                         "wire_tip_tcp_m": None if tip is None else [float(v) for v in tip],
                         "tcp_pose_world": {"position_m": [float(v) for v in p], "orientation_xyzw": [float(v) for v in q]},
                         "joint_state": {"names": list(names), "positions_rad": [float(v) for v in positions]},
                         "capture_provenance": dict(provenance or {})}
                doc = (yaml.safe_load(path.read_text()) or {}) if path.is_file() else {}
                doc.update(format_version=1, weld_position=kind,
                           note="calibration landmarks (wire tip on the groove features); the Welding path is separate")
                doc.setdefault("points", {})[name] = entry
                # a deep copy: shared nested dicts would be written as YAML anchors / aliases (&id001 / *id001)
                doc.setdefault("history", []).append(dict(copy.deepcopy(entry), name=name))
                with atomic_text_writer(path) as stream:
                    stream.write(yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))
            except Exception as error:
                self.host.post(failed, str(error))
            else:
                self.host.post(done, wire if wire is not None else p, wire is not None)

        def done(point, is_wire):
            self.capturing = False
            text = (f"{kind} 랜드마크 {key.upper()} ({LANDMARK_LABELS[name]}) 저장 · "
                    f"{'와이어 끝' if is_wire else 'TCP (와이어 끝 보정 없음)'} "
                    f"({', '.join(f'{v * 1e3:.2f}' for v in point)}) mm → {path.name}")
            self.direct_status.set(text)
            self.host.keyboard_jog_status.set(f"{key.upper()} · SAVED landmark {name}")
            self.host.log(f"LANDMARK CAPTURE · {kind} · {key.upper()} {name} · " + text)

        def failed(message):
            self.capturing = False
            self.show_error(f"{kind} 랜드마크 {key.upper()} 저장 실패: {message}")
        threading.Thread(target=run, daemon=True).start()

    def capture_scan_point(self, which):
        """Save the current right-arm pose (measured joints FK) as a scan start C / end D (1G or 3G)."""
        if which not in SCAN_POINT_LABELS:
            raise ValueError(f"unknown scan point {which!r}")
        if self.busy or self.capturing:
            self.show_error("Wait for the active scan / capture to finish")
            return
        node, path = self.host.node, self.scan_point_path(which)
        label = SCAN_POINT_LABELS[which]
        self.capturing = True
        self.direct_status.set(f"{label} 저장 중 (측정 관절)...")

        def run():
            try:
                names, positions, tcp, provenance = node.capture_measured_teaching_snapshot(
                    "right_manipulator", f"scan_{which}")
                provenance = dict(provenance or {}, scan_point=which, teaching_kind="sensor_scan_pose")
                save_initial_state_yaml(path, "right_manipulator", names, positions, tcp, provenance)
            except Exception as error:
                self.host.post(failed, str(error))
            else:
                self.host.post(done)

        def done():
            self.capturing = False
            self.direct_status.set(f"{label} 저장 완료 → {path}")
            self.host.log(f"Scan teaching · {which} saved → {path}")
            self.refresh_scan_poses()

        def failed(text):
            self.capturing = False
            self.show_error(f"Scan {which} capture failed: {text}")
        threading.Thread(target=run, daemon=True).start()

    # ---- local scan ------------------------------------------------------------------------------------------

    def _sensor(self, out_root=None):
        connection = self.host.scanner_connection_panel
        sensor = dict(ip=connection.ip.get().strip(), port=int(connection.port.get()),
                      calib_file=connection.calib.get().strip(), gain=int(connection.gain.get()),
                      backup_dir="~/scan_data/sensor_backup")
        if out_root is not None:
            sensor["out_root"] = str(out_root)
        if not sensor["calib_file"]:
            raise ValueError("Set the calib YAML in 1. CONNECTION (sensor pose on the tool)")
        return sensor

    def _post_weld_sensor(self):
        return self._sensor(post_weld_scan_root())

    def _ensure_direct(self):
        if self.direct is None:
            from construct_robot.nodes.scan_record_process import RecordSession
            self.direct = DirectScanController(self.host, RecordSession)
        return self.direct

    def start_local_scan(self, kind="1G"):
        """C -> D -> C recording (no lift), then the KIRO estimate. 3G: its own C / D, folder and calib file."""
        if (self.busy or self.capturing or self.estimating or
                any(getattr(getattr(self.host, name, None), "busy", False)
                    for name in ("multipass_1g_steps_panel", "multipass_3g_steps_panel"))):
            return False
        host = self.host
        blocker = self._motion_blocker(check_live=False)
        if blocker:
            self.direct_status.set(f"ERROR · {blocker}")
            return
        connection = host.scanner_connection_panel
        try:
            tcp_speed_m_s = finite_values((self.scan_speed_mm_s.get(),), 1)[0] / 1000.0
            velocity_scale = finite_values((host.velocity_percent.get(),), 1)[0] / 100.0
            sensor = dict(self._sensor(), on_status=connection.sensor_status.set, on_stopped=connection._stopped)
            if kind == "3G":
                sensor.update(calib_file=str(kiro_calib_path_3g()), out_root=str(scan_results_root_3g()))
            paths = [self.scan_point_path(which) for which in SCAN_KINDS[kind]]
            missing = [str(path) for path in paths if not path.is_file()]
            if missing:
                raise ValueError(f"스캔 자세를 먼저 티칭하세요 (O / K): {', '.join(missing)} 없음")
        except (ValueError, tk.TclError) as error:
            self.direct_status.set(f"ERROR · {error}")
            return
        direct = self._ensure_direct()
        self.local_scan_result = None
        self.local_estimate_result = None
        self._set_busy(True)
        connection._set_busy(True)
        self.direct_status.set(f"{kind} 스캔 시작 (ROBOT MOVES)...")

        def finished(result):
            self.local_scan_result = dict(result)
            self._set_busy(False)
            connection._set_busy(False)
            folder = f" · saved {result['folder']}" if result.get("folder") else ""
            self.direct_status.set(f"{result['status']} · {result['message']}{folder}")
            (host.log if result["status"] == "OK" else host.error)(f"{kind} scan · {result['message']}{folder}")
            if result["status"] == "OK" and result.get("folder"):
                self.start_estimate(result["folder"], kind)
        threading.Thread(target=direct.run, daemon=True, kwargs=dict(
            start_path=paths[0], end_path=paths[1], clearance_m=0.0, tcp_speed_m_s=tcp_speed_m_s,
            velocity_scale=velocity_scale, sensor=sensor, on_progress=self.direct_status.set,
            on_finished=finished, return_pass=True, extra_meta={"task": kind},
            max_tilt_deg=90.0 if kind == "3G" else MAX_1G_SEAM_TILT_DEG)).start()
        return True

    def cancel_direct_scan(self):
        if self.direct is not None:
            self.direct.cancel()
            self.direct_status.set("Cancel requested · stopping the robot")

    def run_post_weld_scan(self, step, execute_requested):
        """Sequence worker thread: Plan = check the poses; Execute = C -> D -> C recording, files only."""
        try:
            start, end = load_scan_pose(step["start_path"]), load_scan_pose(step["end_path"])
            length, _tilt, _change = check_scan_line(start, end)
        except (OSError, ValueError) as error:
            return False, f"post-weld scan: {error}"
        if not execute_requested:
            return True, f"post-weld scan planned · C → D → C over {length * 1000.0:.0f} mm (no motion)"
        if self.busy or self.estimating:
            return False, "post-weld scan: the Scan tab is busy (scan / estimate running)"
        try:
            sensor = self._post_weld_sensor()
        except (ValueError, tk.TclError) as error:
            return False, f"post-weld scan: {error}"
        done, outcome = threading.Event(), {}

        def finished(result):
            outcome.update(result)
            done.set()

        def progress(text):
            self.direct_status.set(f"Post-weld scan · {text}")
        self._ensure_direct().run(start_path=step["start_path"], end_path=step["end_path"], clearance_m=0.0,
                                  tcp_speed_m_s=float(step["tcp_speed_m_s"]), velocity_scale=float(step["velocity_scale"]),
                                  sensor=sensor, on_progress=progress, on_finished=finished, return_pass=True,
                                  extra_meta={"purpose": "post_weld_scan", "estimate": "none (files only)"})
        done.wait()
        folder = outcome.get("folder")
        ok = outcome.get("status") == "OK"
        self.last_post_weld_folder = folder if ok else None
        if folder and not record_cycle_event(self.host, "artifact", kind="post_weld_scan",
                                             pass_number=step.get("after_pass", 0), path=str(folder),
                                             status=outcome.get("status"), message=outcome.get("message")):
            return False, self.host._scan_cycle_log_error
        if ok and folder:
            try:
                ply = export_post_weld_ply(self.host, folder, step.get("after_pass", 0))
            except (OSError, ValueError, RuntimeError, ImportError, KeyError) as error:
                return False, f"post-weld scan saved {folder}, PLY export failed: {error}"
            self.host.post(self.host.log, f"Post-weld PLY saved · {ply}")
        message = f"post-weld scan {outcome.get('status')} · {outcome.get('message')}" + (f" · saved {folder}" if folder else "")
        self.host.post(self.direct_status.set, message)
        return ok, message

    # ---- Scan + 4 Passes ----------------------------------------------------------------------------------

    def local_cycle_scan_config(self):
        """Freeze the local scan settings for Scan + 4 Passes (design bead layout, no truth correction)."""
        host = self.host
        paths = [self.scan_point_path(which) for which in ("local_start", "local_end")]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise ValueError(f"teach the local scan poses C / D first (O / K, scan pose mode): missing {', '.join(missing)}")
        check_scan_line(load_scan_pose(paths[0]), load_scan_pose(paths[1]))
        speed = finite_values((self.scan_speed_mm_s.get(),), 1)[0] / 1000.0
        scale = max(0.01, min(1.0, finite_values((host.velocity_percent.get(),), 1)[0] / 100.0))
        common = dict(source="local_1g", start_path=str(paths[0]), end_path=str(paths[1]),
                      tcp_speed_m_s=speed, velocity_scale=scale)
        scan = dict(common, relative=RELATIVE_MODEL, apply_correction=False,
                    weld_direction=self.weld_direction.get(), estimator=ESTIMATOR)
        return scan, dict(common)

    def run_cycle_scan(self, cfg, cancel_requested=lambda: False):
        """Sequence worker: local 1G scan C -> D -> C, KIRO estimate, four-pass targets (written to
        weld_feedback/scan_four_pass_<scan> too). Returns {"scan_dir", "targets"}; raises on any failure (no weld)."""
        try:
            sensor = self._sensor()
        except (ValueError, tk.TclError) as error:
            raise RuntimeError(f"local scan: {error}") from error
        done, outcome = threading.Event(), {}

        def finished(result):
            outcome.update(result)
            done.set()
        self._ensure_direct().run(start_path=cfg["start_path"], end_path=cfg["end_path"], clearance_m=0.0,
                                  tcp_speed_m_s=float(cfg["tcp_speed_m_s"]), velocity_scale=float(cfg["velocity_scale"]),
                                  sensor=sensor, on_progress=lambda text: self.host.post(self.direct_status.set, f"Cycle scan · {text}"),
                                  on_finished=finished, return_pass=True, extra_meta={"purpose": "scan_four_pass_cycle"})
        done.wait()
        if outcome.get("folder") and not record_cycle_event(self.host, "artifact", kind="initial_scan", pass_number=0,
                                                            path=str(outcome["folder"]), status=outcome.get("status"),
                                                            message=outcome.get("message")):
            raise RuntimeError(self.host._scan_cycle_log_error)
        if outcome.get("status") != "OK" or not outcome.get("folder"):
            raise RuntimeError(f"local scan failed: {outcome.get('message')}")
        scan_dir = outcome["folder"]
        if cancel_requested():
            raise RuntimeError("stopped by operator after the local scan")
        covered, detail = check_scan_coverage(scan_dir)
        if not covered:
            raise RuntimeError(f"scan coverage: {detail}")
        self.host.post(self.host.log, f"Scan + 4 Passes · scan saved {scan_dir} · KIRO estimate...")
        result = run_estimate(ESTIMATOR, scan_dir, calib_file=sensor["calib_file"] or None,
                              weld_direction=cfg.get("weld_direction"),
                              on_line=lambda line: self.host.post(self.estimate_text.set, f"Cycle estimate · {line}"))
        if not record_cycle_event(self.host, "estimate_result", status=result.get("status"),
                                  message=result.get("message"), ends=result.get("ends"),
                                  end_diagnostics=result.get("end_diagnostics"),
                                  scan_dir=str(scan_dir), out_dir=result.get("out_dir"),
                                  log=result.get("log", [])):
            raise RuntimeError(self.host._scan_cycle_log_error)
        if result.get("status") != "OK":
            missing = [name for name, end in (result.get("ends") or {}).items()
                       if end is None or end.get("two_sided") is False or end.get("sigma_m") is None]
            hint = (f" · unidentified seam end(s): {', '.join(missing)}; check precision edge fitting and sensor visibility"
                    if missing else "")
            coarse_only = [name for name in missing if ((result.get("end_diagnostics") or {}).get(name) or {}).get("coarse_boundary_identified")]
            if coarse_only:
                hint += f" · coarse boundary detected at {', '.join(coarse_only)}; precision edge unavailable"
            raise RuntimeError(f"estimate failed: {result.get('message')}{hint}")
        try:
            scan_correction.archive_to_history(scan_dir, note="Scan + 4 Passes estimate")
        except Exception as error:
            self.host.post(self.host.error, f"Scan estimate archive: {error}")
        folder, targets = scan_four_pass.write_four_pass_teaching(scan_dir, None, relative=RELATIVE_MODEL)
        if not record_cycle_event(self.host, "artifact", kind="four_pass_teaching", pass_number=0,
                                  path=str(folder), source_scan=str(scan_dir),
                                  weave_geometry=targets[4].get("weave_geometry")):
            raise RuntimeError(self.host._scan_cycle_log_error)
        self.host.post(self.host.log, f"Scan + 4 Passes · four-pass targets from {scan_dir} (design layout) → {folder}")
        self.host.post(self.show_estimate, scan_dir)
        return {"scan_dir": scan_dir, "targets": targets}

    # ---- estimate --------------------------------------------------------------------------------------------

    def start_estimate(self, scan_dir, kind="1G"):
        """KIRO groove estimate (ends S / E, pass start / goal) of a scan; 1G then writes the four-pass teaching.
        No motion."""
        if self.estimating or any(getattr(getattr(self.host, name, None), "busy", False)
                    for name in ("multipass_1g_steps_panel", "multipass_3g_steps_panel")):
            return
        try:
            scan_dir = scan_dir or latest_scan_dir(scan_results_root_3g() if kind == "3G" else None)
        except ValueError as error:
            self.estimate_text.set(f"홈 추정: ERROR · {error}")
            return
        connection = getattr(self.host, "scanner_connection_panel", None)
        calib = connection.calib.get().strip() if connection is not None else ""
        if kind == "3G":
            calib = str(kiro_calib_path_3g())
        button = self.estimate_buttons.get(kind, self.estimate_button)
        direction = self.weld_direction.get()
        if kind == "3G":
            # 3G welds uphill: the start is the lower plate end whatever the 1G direction selector says
            from construct_robot.application.kiro_estimate import uphill_direction
            try:
                direction = uphill_direction(scan_dir)
            except (OSError, KeyError, ValueError) as error:
                self.estimate_text.set(f"3G 홈 추정: ERROR · {error}")
                return
            self.host.log(f"3G estimate · weld direction {direction} (uphill: start = the lower plate end)")
        pass_panel = getattr(self.host, "multipass_3g_steps_panel", None)
        allow_surface_band = kind == "3G" and pass_panel is not None and int(pass_panel.pass_number.get()) == 3
        self.estimating = True
        button.configure(state=tk.DISABLED)
        self.estimate_text.set(f"{kind} 홈 추정 중...")
        self.host.log(f"KIRO estimate · CALCULATING · {scan_dir}")

        def done(result):
            self.local_estimate_result = dict(result, scan_dir=str(scan_dir))
            self.estimating = False
            button.configure(state=tk.NORMAL)
            text = estimate_summary(result)
            ok = result.get("status") == "OK"
            self.estimate_text.set("" if ok else text)
            if ok:
                ends = {k: (v.get("point_mm") or [x * 1000.0 for x in v["point_m"]]) for k, v in result["ends"].items()}
                self._set_result(ends, result.get("weld_direction", direction), result.get("groove"), scan_dir, kind)
            if ok:
                try:
                    dest = scan_correction.archive_to_history(scan_dir, note="KIRO estimate")
                    self.host.log(f"Scan estimate archived → {dest}")
                except Exception as error:
                    self.host.error(f"Scan estimate archive: {error}")
            (self.host.log if ok else self.host.error)(text.splitlines()[0])
            self.show_estimate(scan_dir)
            if ok and kind == "1G":
                # every successful estimate gets its own weld_feedback/scan_four_pass_<scan> folder, loaded in 4-PASS
                self.estimate_scan_dir = scan_dir
                self.write_four_pass()
            elif ok and kind == "3G":
                self.result_waits.set("3G 홈 추정 완료 · 3 P# 불러오기에서 선택 패스만 생성·적용")
                self.host.log("3G estimate ready · select P# → 3 P# 불러오기 (자동 4패스 생성 없음)")

        def progress(line):
            self.estimate_text.set(f"홈 추정 중 · {line}"[:120])
            self.host.log(f"KIRO estimate · {line}")

        def run():
            try:
                covered, detail = check_scan_coverage(scan_dir)
                if not covered:
                    result = {"status": "REFUSED", "estimator": ESTIMATOR, "message": detail}
                else:
                    result = run_estimate(ESTIMATOR, scan_dir, calib_file=calib or None, weld_direction=direction,
                                          allow_surface_band=allow_surface_band,
                                          on_line=lambda line: self.host.post(progress, line))
            except Exception as error:
                result = {"status": "ERROR", "message": str(error)}
            self.host.post(done, result)
        threading.Thread(target=run, daemon=True).start()

    def show_estimate(self, scan_dir, kind=None, loaded=None):
        """RViz display loading runs off Tk; a newer request supersedes an older preview. 3G shows its P1-P3 only;
        `loaded` (the P# load's targets, see nodes.scan_estimate_markers) is kept for later views of the same scan."""
        try:
            root_3g = scan_results_root_3g().expanduser().resolve()
            scan_dir = scan_dir or latest_scan_dir(root_3g if kind == "3G" else None)
            is_3g = Path(scan_dir).expanduser().resolve().parent == root_3g
            if loaded is not None:
                self._viz_loaded = (str(scan_dir), loaded)
            elif getattr(self, "_viz_loaded", None) and self._viz_loaded[0] == str(scan_dir):
                loaded = self._viz_loaded[1]
            if self.viz is None:
                from construct_robot.nodes.scan_estimate_markers import EstimateViz
                self.viz = EstimateViz(self.host.node)
        except Exception as error:
            self.host.error(f"RViz estimate view: {error}")
            return
        request = object()
        self._estimate_view_request = request
        viz = self.viz

        def publish(prepared, error=None):
            if self._estimate_view_request is not request:
                return
            if error is not None:
                self.host.error(f"RViz estimate view: {error}")
                return
            ends, passes = viz.publish_prepared(prepared)
            shown = f" + P{loaded['k']} loaded targets" if loaded else ""
            self.host.log(f"RViz · {scan_dir}: {ends} end(s), {passes} pass(es){shown} on "
                          "/hongik_scanner/estimate_markers, scan on /hongik_scanner/scan_cloud")

        def prepare():
            try:
                prepared = viz.prepare(scan_dir, [], [], max_pass=3 if is_3g else None, loaded=loaded)
            except Exception as error:
                self.host.post(publish, None, str(error))
                return
            self.host.post(publish, prepared)
        threading.Thread(target=prepare, daemon=True).start()

    # ---- four-pass teaching ----------------------------------------------------------------------------------

    def show_four_pass(self):
        """Taught orientations (torch angles in this estimate's seam frame) and the four-pass targets."""
        orientations = scan_four_pass.load_pass_orientations()
        lines = []
        try:
            scan_dir = self.estimate_scan_dir or latest_scan_dir()
            angles = scan_four_pass.orientation_angles(scan_dir, orientations) if orientations else {}
        except Exception as error:
            scan_dir, angles = None, {}
            lines.append(f"자세 각도: {error}")
        lines.append("토치 자세: " + " · ".join(
            (f"P{k} travel {angles[k][0]:+.1f} / work {angles[k][1]:+.1f} deg ({orientations[k]['saved']})"
             if k in angles else f"P{k} " + ("티칭됨" if k in orientations else "티칭 안 됨"))
            for k in scan_four_pass.PASSES))
        if scan_dir is not None and len(orientations) == len(scan_four_pass.PASSES):
            try:
                targets = scan_four_pass.four_pass_targets(scan_dir, None, orientations, RELATIVE_MODEL)
                for k, row in targets.items():
                    lines.append(f"P{k} " + " | ".join(
                        f"{endpoint} ({', '.join(f'{v * 1e3:.1f}' for v in row[endpoint][0])})"
                        for endpoint, _name in scan_four_pass.ENDPOINT_POSES))
            except Exception as error:
                lines.append(f"목표점: {error}")
        self.four_pass_text.set("\n".join(lines))

    def capture_orientation(self, passes):
        """Store the current torch orientation (measured joints FK) for passes; position is not used."""
        if self.busy or self.capturing:
            return
        node = self.host.node
        passes = tuple(passes)
        name = "+".join(f"P{k}" for k in passes)
        # the 3G tab teaches the 3G orientations (standing plate, own file); taught on the latest 3G estimate
        weld_position = "3G" if self.kind_notebook.index(self.kind_notebook.select()) == 1 else "1G"
        seam_scan = self.estimate_scan_dir if weld_position == "1G" else _latest_estimated(scan_results_root_3g())
        name = f"{weld_position} {name}"
        self.capturing = True
        self.four_pass_text.set(f"{name} 토치 자세 저장 중 (측정 관절)...")

        def run():
            try:
                names, positions, tcp, _prov = node.capture_measured_teaching_snapshot(
                    "right_manipulator", f"pass{'_'.join(map(str, passes))}_orientation")
                # taught on the specimen of the current estimate: the orientation then follows the specimen
                try:
                    seam = scan_four_pass.seam_frame_doc(seam_scan) if seam_scan else None
                except (OSError, ValueError, KeyError):
                    seam = None
                if weld_position == "3G" and seam is None:
                    raise ValueError("no 3G estimate to teach on: scan and estimate the standing specimen first")
                path = scan_four_pass.save_pass_orientation(
                    passes, (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w),
                    (names, positions), (tcp.position.x, tcp.position.y, tcp.position.z),
                    "GUI capture (measured joints FK)", seam_frame=seam, weld_position=weld_position)
                message = f"{name} torch orientation saved → {path}"
            except Exception as error:
                message = f"ERROR · {name} orientation capture failed: {error}"
            self.host.post(done, message)

        def done(message):
            self.capturing = False
            self.show_four_pass()
            self.four_pass_text.set(message + "\n" + self.four_pass_text.get())
            (self.host.error if message.startswith("ERROR") else self.host.log)(f"Four-pass · {message}")
        threading.Thread(target=run, daemon=True).start()

    def write_four_pass(self):
        """pass_1..4.yaml from the estimate + taught orientations (design layout), then load them in Welding › 4-PASS."""
        host = self.host
        try:
            folder, _targets = scan_four_pass.write_four_pass_teaching(
                self.estimate_scan_dir or latest_scan_dir(), None, relative=RELATIVE_MODEL)
        except Exception as error:
            self.four_pass_text.set(f"ERROR · four-pass teaching: {error}")
            host.error(f"Four-pass teaching: {error}")
            return
        host.log(f"Four-pass · wrote pass_1..4.yaml → {folder}")
        p1 = _targets[1]
        self.result_waits.set(
            f"생성: P1-P4 시작·끝 + 시작/끝 대기 (+{scan_four_pass.WAIT_LIFT_M * 1e3:.0f} mm) + 용접 대기/종료 "
            f"(+{scan_four_pass.WELD_WAIT_LIFT_M * 1e3:.0f} mm, P2는 홈 중앙) · P1 TCP z: 대기 "
            f"{p1['weld_wait'][0][2] * 1e3:.1f} / 시작대기 {p1['start_wait'][0][2] * 1e3:.1f} / 시작 {p1['start'][0][2] * 1e3:.1f} mm"
            f" → {folder}")
        loaded = self._load_four_pass_into("1G", folder)
        self.show_four_pass()
        self.four_pass_text.set(f"Wrote {folder}/pass_1..4.yaml" + (" · Welding › 4-PASS에 불러옴" if loaded else "")
                                + "\n" + self.four_pass_text.get())

    def _load_four_pass_into(self, position, folder):
        """Load a fresh four-pass result in Welding › 4-PASS only when that position's Welding tab is the active one
        (1G and 3G results kept apart); otherwise it becomes that tab's folder, loaded with Load 4 references."""
        host = self.host
        if getattr(host, "four_pass_folder", None) is None or not hasattr(host, "load_four_pass_references"):
            return False
        if getattr(host, "welding_position", "1G") == position:
            host.four_pass_folder.set(str(folder))
            return bool(host.load_four_pass_references())
        state = getattr(getattr(host, "welding_tasks", None), "states", {}).get(position)
        if state is not None:
            state["values"]["four_pass_folder"] = str(folder)
        host.log(f"Four-pass {position} · {folder} is ready for Welding · {position} (Load 4 references there)")
        return False

    # ---- TCP calibration -------------------------------------------------------------------------------------

    def show_tcp_calibration(self, message=""):
        samples = tcp_calibration.load_samples()
        doc = tcp_calibration.load_offset_doc()
        offset = None if doc is None else tcp_calibration.effective_tip(doc)
        lines = [message] if message else []
        model = scan_correction.wire_tip_model(0.0212)
        stickout = "" if doc is None or doc.get("stickout_mm") is None else (
            f" · 돌출 {float(doc['stickout_mm']):g} mm (캘리브레이션 {float(doc['stickout_mm_at_calibration']):g} mm)")
        lines.append(f"샘플 {len(samples)}개 · 사용 중인 와이어 끝: " + (
            f"캘리브레이션 {np.round(offset * 1e3, 2).tolist()} mm (TCP 좌표){stickout}" if offset is not None else
            f"토치 축 방향 {float(model) * 1e3:.1f} mm"))
        self.tcp_cal_text.set("\n".join(lines))
        self.publish_wire_tip()

    def publish_wire_tip(self):
        """RViz: frame right_wire_tip + the wire model (1.2 mm cylinder) at the current stick-out on the torch axis -
        the keyboard rotation centre (operator 2026-11-24). The calibrated tip of the scan targets is not shown."""
        node = getattr(self.host, "node", None)
        publish = getattr(node, "publish_wire_tip_tf", None)
        if publish is None:
            return
        try:
            tip = tcp_calibration.stickout_tip_tcp_m()
            publish(tip)
            model = getattr(node, "publish_wire_model", None)
            if model is not None:
                model(float(np.linalg.norm(tip)))
        except Exception as error:
            self.host.log(f"wire tip TF not published: {error}")

    def apply_wire_stickout(self):
        try:
            tip = tcp_calibration.set_stickout(float(self.wire_stickout_mm.get()))
        except (ValueError, tk.TclError) as error:
            self.show_tcp_calibration(f"ERROR · {error}")
            return
        message = (f"와이어 돌출 {float(self.wire_stickout_mm.get()):g} mm 적용 · RViz 와이어 모델 + 키보드 회전 중심 = "
                   f"토치 축 {float(self.wire_stickout_mm.get()):g} mm (회전 중심은 다음 키보드 ON부터) · "
                   f"스캔 타깃용 보정 끝점 {np.round(tip * 1e3, 2).tolist()} mm · 4패스는 다시 생성")
        self.host.log(f"TCP calibration · {message}")
        self.publish_wire_tip()
        self.show_tcp_calibration(message)
        self.show_four_pass()

    def capture_tcp_sample(self):
        """One calibration capture (measured joints FK); no motion. During the guided pivot calibration it is the
        operator's "touched" signal instead."""
        run = self.touch_run
        if isinstance(run, wire_tip_pivot.PivotRotationRun):
            if not run.sample():
                self.show_tcp_calibration("회전 캘리브레이션: 로봇이 움직이는 중 · 키보드 ON 후 터치")
            return
        if self.busy or self.capturing:
            return
        node = self.host.node
        self.capturing = True

        def run():
            try:
                _names, _positions, tcp, _prov = node.capture_measured_teaching_snapshot("right_manipulator", "tcp_calibration")
                n = tcp_calibration.add_sample((tcp.position.x, tcp.position.y, tcp.position.z),
                                               (tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w),
                                               "GUI capture (measured joints FK)")
                message = f"TCP calibration sample {n} saved"
            except Exception as error:
                message = f"ERROR · TCP calibration capture failed: {error}"
            self.host.post(done, message)

        def done(message):
            self.capturing = False
            self.show_tcp_calibration(message)
            (self.host.error if message.startswith("ERROR") else self.host.log)(f"TCP calibration · {message}")
        threading.Thread(target=run, daemon=True).start()

    def start_touch_calibration(self):
        """Automatic plane-touch wire-tip calibration on a worker thread (ROBOT MOVES, touch guarded)."""
        host = self.host
        if self.busy or self.capturing or self.touch_run is not None:
            return
        blocker = self._motion_blocker(moves_robot=True, check_live=False)
        if blocker:
            self.show_tcp_calibration(f"ERROR · {blocker}")
            return
        try:
            tilt = float(self.touch_tilt_deg.get())
            if not 5.0 <= tilt <= 35.0:
                raise ValueError
        except (ValueError, tk.TclError):
            self.show_tcp_calibration("ERROR · max tilt must be 5..35 deg")
            return
        run = tcp_calibration.TouchCalibrationRun(host)
        self.touch_run = run
        scale = min(0.15, float(host.velocity_percent.get()) / 100.0)
        model = scan_correction.wire_tip_model(0.0212)
        host.log("TCP calibration · automatic touch calibration started · ROBOT MOVES")

        def worker():
            try:
                result = run.run(model, scale, lambda text: host.post(self.show_tcp_calibration, f"Touch calibration · {text}"),
                                 max_tilt_deg=tilt)
                message = (f"touch calibration done · wire tip {np.round(result['tip_tcp_m'] * 1e3, 2).tolist()} mm "
                           f"(TCP frame) ± {np.round(result['tip_sigma_m'] * 1e3, 2).tolist()} mm (1σ), rms "
                           f"{result['rms_m'] * 1e3:.2f} mm, tilt spread {result['spread_deg']:.0f} deg")
            except Exception as error:
                message = f"ERROR · touch calibration: {error}"
            host.post(done, message)

        def done(message):
            self.touch_run = None
            self.show_tcp_calibration(message)
            (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration · {message}")
            self.show_four_pass()
        threading.Thread(target=worker, daemon=True).start()

    def _keyboard_teaching_sync(self, enable, timeout=15.0):
        """Worker thread: switch right-arm Keyboard Teaching on / off on the Tk thread and wait for the controller
        exchange (off = trajectory controller back for the robot's own moves)."""
        host = self.host

        def settled():
            return not host.keyboard_velocity_switching and (host.keyboard_velocity_arm == "right") == enable

        def request():
            if settled():
                return
            # planning_group's trace (arm_changed) runs on every write, even of the same value: it clears the path and
            # re-loads + re-checks every taught pose (2026-11-22: a stale 1G robot_start then logged an ERROR at each
            # touch). Write it only when the arm really changes.
            if enable and host.planning_group.get() != "right_manipulator":
                host.planning_group.set("right_manipulator")
            host.keyboard_jog_enabled.set(enable)
            host.keyboard_jog_enable_changed()
        host.post(request)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            time.sleep(0.1)
            if settled() and (enable or not host.keyboard_jog_enabled.get()):
                return
            if self.touch_run is not None and self.touch_run.cancelled:
                raise RuntimeError("pivot calibration stopped")
        raise RuntimeError(f"Keyboard Teaching {'enable' if enable else 'disable'} did not finish")

    def start_pivot_calibration(self, kind="1G"):
        """Guided pivot calibration on the touched corner on a worker thread (ROBOT MOVES). Keyboard Teaching may be
        on (the operator just touched the corner); the run switches it off for its moves and on for the touches.
        3G: the goal-end bevel top corner of the latest 3G scan, lifting along World +Y, from the 3G I posture."""
        host = self.host
        if self.busy or self.capturing or self.touch_run is not None:
            return
        if host.sequence_running or host.seam_auto_running or host.node.active_motion_goal is not None:
            self.show_tcp_calibration("ERROR · 실행 중인 동작 / 시퀀스를 먼저 정지하세요")
            return
        if host.keyboard_velocity_arm not in (None, "right"):
            self.show_tcp_calibration("ERROR · 왼팔 키보드 티칭을 먼저 끄세요")
            return
        if not host.execution_allowed or not host.robot_connected.get("right", False):
            self.show_tcp_calibration("ERROR · 오른팔 연결 + 실행 허용이 필요합니다")
            return
        if kind == "3G":
            self._start_pivot_calibration_3g()
            return
        try:
            scan_dir = latest_scan_dir()
        except ValueError as error:
            self.show_tcp_calibration(f"ERROR · 1G 스캔 없음: {error}")
            return
        run = wire_tip_pivot.PivotRotationRun(host)
        self.touch_run = run
        scale = min(0.15, float(host.velocity_percent.get()) / 100.0)
        model = scan_correction.wire_tip_model(0.0212)
        start_quat = scan_four_pass.load_pass_orientations()[1]["quat"]
        direction = self.weld_direction.get() if self.weld_direction.get() in ("E->S", "S->E") else "E->S"
        self.scan_key_mode.set("tcp_cal")                 # I = fallback "touched" during the run
        self.key_target.set("scan")
        self._key_target_changed()
        host.log(f"TCP calibration · automatic pivot calibration on the bevel corner of {Path(scan_dir).name} · ROBOT MOVES")

        def progress(text):
            host.post(self.show_tcp_calibration, f"회전 캘리브레이션 · {text}")

        def worker():
            applied = False
            try:
                progress(f"{Path(scan_dir).name}에서 베벨 꼭짓점 찾는 중...")
                corner, R_wl, _calib = wire_tip_pivot.scan_bevel_corner(scan_dir, direction)
                result = run.run(corner, start_quat, model, scale, progress, keyboard=self._keyboard_teaching_sync)
                report = wire_tip_pivot.evaluate_and_apply(result, R_wl)
                applied = report["applied"]
                message = (f"회전 캘리브레이션 {'적용됨' if applied else '적용 안 함'} · 와이어 끝 "
                           f"{np.round(report['tip_mm'], 2).tolist()} mm (길이 {report['length_mm']:.1f}) · rms "
                           f"{report['rms_mm']:.2f} mm · 샘플 {report['samples']} · 핸드아이 이동 "
                           f"{np.round(report['shift_laser_mm'], 2).tolist()} mm · 꼭짓점 확인 "
                           f"{np.round(report['corner_check_mm'], 2).tolist()} mm")
                if report["reasons"]:
                    message = "ERROR · " + message + " · " + " / ".join(report["reasons"])
                if report["skipped"]:
                    message += " · 건너뛴 자세: " + "; ".join(report["skipped"])
            except Exception as error:
                message = f"ERROR · 회전 캘리브레이션: {error}"
            host.post(done, message, applied)

        def done(message, applied):
            self.touch_run = None
            self.show_tcp_calibration(message)
            (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration · {message}")
            if applied:                                   # the new hand-eye + tip: re-estimate and rewrite the 4 passes
                self.start_estimate(scan_dir, "1G")
        threading.Thread(target=worker, daemon=True).start()

    def _start_pivot_calibration_3g(self):
        """Worker: corner + truths from the latest 3G scan (3G hand-eye), the run along +Y, evaluate_and_apply_3g,
        then the 3G re-estimate (new hand-eye and tip -> the 4 passes are rewritten and loaded)."""
        import json
        from construct_robot.io.scan_calib import load_calib_pose
        host = self.host
        scan_dir = _latest_estimated(scan_results_root_3g())
        if scan_dir is None:
            self.show_tcp_calibration("ERROR · 3G 추정된 스캔 없음: 3G 스캔부터")
            return
        try:
            scan_1g = latest_scan_dir()
        except ValueError as error:
            self.show_tcp_calibration(f"ERROR · 1G 스캔 없음 (1G 핸드아이 이동에 필요): {error}")
            return
        taught_i = scan_four_pass.taught_3g_pose("weld_start")
        start_quat = taught_i["quat"] if taught_i else scan_four_pass.load_pass_orientations(weld_position="3G")[1]["quat"]
        est = json.loads((Path(scan_dir) / "hongik_estimate" / "estimate.json").read_text())
        direction = est.get("weld_direction", "S->E")
        run = wire_tip_pivot.PivotRotationRun(host)
        self.touch_run = run
        scale = min(0.15, float(host.velocity_percent.get()) / 100.0)
        model = scan_correction.wire_tip_model(0.0212)
        self.scan_key_mode.set("tcp_cal")                 # I = fallback "touched" during the run
        self.key_target.set("scan")
        self._key_target_changed()
        host.log(f"TCP calibration 3G · pivot on the goal-end bevel corner of {Path(scan_dir).name} (+Y) · ROBOT MOVES "
                 f"· start attitude {'3G I ' + taught_i['stamp'] if taught_i else 'saved 3G pass orientation'}")

        def progress(text):
            host.post(self.show_tcp_calibration, f"3G 회전 캘리브레이션 · {text}")

        def worker():
            applied = False
            try:
                progress(f"{Path(scan_dir).name}에서 종료점 베벨 꼭짓점 찾는 중...")
                base = load_calib_pose(kiro_calib_path_3g())
                corner, R_3g, _calib, groove = wire_tip_pivot.scan_bevel_corner(
                    scan_dir, direction, calib_path=base["file"], at="goal", with_groove=True)
                R_1g = wire_tip_pivot._rebased_scan(scan_1g)[4]       # the 1G scan attitude (1G hand-eye shift)
                # random orientations around the torch attitudes the 3G welds used (operator 2026-11-12)
                centres = wire_tip_pivot.weld_attitudes_3g(start_quat)
                design = random_pivot_plan(corner, start_quat, model, weld_quats=[q for _l, q in centres],
                                           up=wire_tip_pivot.WORLD_UP_3G)
                host.post(host.log, f"TCP calibration 3G · random orientations seed {design['seed']} around I + "
                          f"{', '.join(l for l, _q in centres) or '-'} · predicted tip/point sigma "
                          f"{design['sigma_tip']:.2f} x touch noise (one skipped: {design['score']:.2f}) · "
                          + " | ".join(f"{t['label']} (axis {t['from_up_deg']:.0f} deg from the plate normal)"
                                       for t in design["plan"]))
                result = run.run(corner, start_quat, model, scale, progress, keyboard=self._keyboard_teaching_sync,
                                 up=wire_tip_pivot.WORLD_UP_3G, plan=design["plan"])
                result["plan_info"] = {"seed": design["seed"], "sigma_tip_per_noise": round(design["sigma_tip"], 3),
                                       "score_one_skipped": round(design["score"], 3),
                                       "centres": [l for l, _q in centres],
                                       "orientations": [t["label"] for t in design["plan"]]}
                tip = np.asarray(result["tip_tcp_m"], float)
                ends = wire_tip_pivot.groove_centre_ends(groove)     # I / J are taught on the groove centre
                lower = "S" if ends["S"][2] < ends["E"][2] else "E"
                truths = {}
                for name, end in (("weld_start", lower), ("weld_end", "E" if lower == "S" else "S")):
                    taught = scan_four_pass.taught_3g_pose(name)
                    if taught is not None:
                        from construct_robot.core.scan_reference import quat_matrix
                        truths[end] = np.asarray(taught["position"]) + quat_matrix(taught["quat"]) @ tip
                report = wire_tip_pivot.evaluate_and_apply_3g(
                    result, R_1g, R_3g, base, ends_3g_m=ends,
                    frame_3g={"u": groove["u"], "w": groove["w"], "n": groove["n"]}, truths_m=truths)
                applied = report["applied"]
                message = (f"3G 회전 캘리브레이션 {'적용됨' if applied else '적용 안 함'} · 와이어 끝 "
                           f"{np.round(report['tip_mm'], 2).tolist()} mm (길이 {report['length_mm']:.1f}) · rms "
                           f"{report['rms_mm']:.2f} mm · 샘플 {report['samples']} · 3G 핸드아이 보정 World "
                           f"{np.round(report['fix_3g_world_mm'], 2).tolist()} mm · 1G 핸드아이 이동 "
                           f"{np.round(report['shift_laser_mm'], 2).tolist()} mm · I/J 확인 (이음선, 가로, 법선) "
                           f"{report.get('truth_check_mm', '-')}")
                if report["reasons"]:
                    message = "ERROR · " + message + " · " + " / ".join(report["reasons"])
                if report["skipped"]:
                    message += " · 건너뛴 자세: " + "; ".join(report["skipped"])
            except Exception as error:
                message = f"ERROR · 3G 회전 캘리브레이션: {error}"
            host.post(done, message, applied)

        def done(message, applied):
            self.touch_run = None
            self.show_tcp_calibration(message)
            (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration 3G · {message}")
            if applied:                                   # the new 3G hand-eye + tip: re-estimate, rewrite the 4 passes
                self.start_estimate(scan_dir, "3G")
        threading.Thread(target=worker, daemon=True).start()

    def start_pivot_calibration_hbeam_1g(self):
        """H-beam 1G (operator 2026-11-22): pivot on the corner the wire touches NOW (the top right corner of the
        robot-side end tab). Start attitude = the current torch; 8 random orientations around it and the H-beam 1G
        pass postures; each turn happens 150 mm toward the robot (+Y) after 5 mm up, then in to 50 mm, Keyboard
        Teaching on, the touch (DI0) ends it. Gated and reported; applying the tip is a separate button."""
        from tkinter import messagebox
        from construct_robot.application.pass_postures import HBEAM_PASSES, load_pass_posture, posture_name
        from construct_robot.core.scan_reference import quat_matrix
        host = self.host
        if self.busy or self.capturing or self.touch_run is not None:
            return
        if host.sequence_running or host.seam_auto_running or host.node.active_motion_goal is not None:
            self.show_tcp_calibration("ERROR · 실행 중인 동작 / 시퀀스를 먼저 정지하세요")
            return
        if host.keyboard_velocity_arm not in (None, "right"):
            self.show_tcp_calibration("ERROR · 왼팔 키보드 티칭을 먼저 끄세요")
            return
        if not host.execution_allowed or not host.robot_connected.get("right", False):
            self.show_tcp_calibration("ERROR · 오른팔 연결 + 실행 허용이 필요합니다")
            return
        tcp = host.node._current_tcp_pose("right_manipulator")
        if tcp is None:
            self.show_tcp_calibration("ERROR · 현재 TCP 없음")
            return
        model = scan_correction.wire_tip_model(0.0212)
        current_quat = np.array([tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w], float)
        corner = np.array([tcp.position.x, tcp.position.y, tcp.position.z]) + quat_matrix(current_quat) @ np.asarray(
            model, float)
        # operator 2026-11-22: orientation 1 is the H-beam 1G posture (newest hbeam_p1); a torch in another posture is
        # taken off the corner and turned to it 150 mm toward the robot by the run itself
        start_quat, posture_note = current_quat, "현재 토치 자세 (H형강 1G P1 자세 없음)"
        try:
            posture = load_pass_posture("1G", posture_name("1G", 1, "hbeam"))
            q = posture["orientations"].get("weld_start", next(iter(posture["orientations"].values())))
            start_quat = np.asarray(q, float)
            turn = tcp_calibration_angle(current_quat, start_quat)
            posture_note = (f"H형강 1G P1 자세 ({posture['source'].name}) · 지금 토치와 {turn:.1f}° 차이"
                            + (" → 떼고 +Y로 물러나 회전" if turn > 1.0 else ""))
        except (OSError, ValueError, StopIteration):
            pass
        if not messagebox.askyesno("H형강 1G 회전 캘리브레이션", (
                f"지금 와이어 끝 위치를 꼭짓점으로 합니다 (대충 근처면 됨).\n"
                f"꼭짓점 (모델 와이어 끝) = ({', '.join(f'{v * 1e3:.1f}' for v in corner)}) mm\n"
                f"1번 자세 = {posture_note}\n\n"
                f"로봇이 5 mm 위로, +Y(로봇 쪽)로 {wire_tip_pivot.HBEAM_1G_TURN_AWAY_M * 1e3:.0f} mm 물러나 자세를 "
                f"바꾸고 50 mm 앞까지 들어옵니다 ({wire_tip_pivot.HBEAM_1G_ORIENTATIONS}자세). 매번 키보드 티칭이 "
                f"자동으로 켜지니 꼭짓점에 터치하세요 (닿으면 자동 OFF).\n\n시작할까요? (ROBOT MOVES)"), parent=host.root):
            return
        centres = []
        for k in HBEAM_PASSES["1G"]:
            try:
                posture = load_pass_posture("1G", posture_name("1G", k, "hbeam"))
            except (OSError, ValueError):
                continue
            for state, q in posture["orientations"].items():
                if (tcp_calibration_angle(start_quat, q) <= wire_tip_pivot.MAX_WELD_ATTITUDE_FROM_I_DEG
                        and all(tcp_calibration_angle(q, c) > 1.0 for _l, c in centres)):
                    centres.append((f"H-beam 1G P{k} {state}", np.asarray(q, float)))
        # STOP NOW leaves sequence_stop_requested set; a STOP before this confirmed start must not end the new run at
        # its first wait (2026-11-22 20:48) - one during the run still does
        host.sequence_stop_requested = False
        run = wire_tip_pivot.PivotRotationRun(host)
        self.touch_run = run
        scale = min(wire_tip_pivot.HBEAM_1G_MAX_VELOCITY_SCALE, float(host.velocity_percent.get()) / 100.0)
        host.log(f"TCP calibration H-beam 1G · pivot on the touched corner {np.round(corner * 1e3, 1).tolist()} mm "
                 f"(+Y {wire_tip_pivot.HBEAM_1G_TURN_AWAY_M * 1e3:.0f} mm turns) · orientation 1: {posture_note} · "
                 f"velocity scale {scale:.2f} · ROBOT MOVES")

        def progress(text):
            host.post(self.show_tcp_calibration, f"H형강 1G 회전 캘리브레이션 · {text}")

        def worker():
            restore = None
            try:
                restore = self._hbeam_allow_cable_contacts(progress)
                design = self._hbeam_ik_checked_design(corner, start_quat, model, centres, progress,
                                                       current_quat=current_quat)
                host.post(host.log, f"TCP calibration H-beam 1G · random orientations seed {design['seed']} around the "
                          f"current torch + {', '.join(l for l, _q in centres) or '-'} · IK pre-checked "
                          f"{len(design['plan'])} orientations (dropped: {design['dropped'] or '-'}) · predicted "
                          f"tip/point sigma {design['sigma_tip']:.2f} x touch noise · "
                          + " | ".join(f"{t['label']} (axis {t['from_up_deg']:.0f} deg from -Z)" for t in design["plan"]))
                result = run.run(corner, start_quat, model, scale, progress, keyboard=self._keyboard_teaching_sync,
                                 up=wire_tip_pivot.HBEAM_1G_LIFT_DIR, plan=design["plan"],
                                 turn_away_m=wire_tip_pivot.HBEAM_1G_TURN_AWAY_M, clear=wire_tip_pivot.HBEAM_1G_CLEAR,
                                 end_quat=design["plan"][0]["quat"],
                                 touch_guard_m=wire_tip_pivot.HBEAM_1G_TOUCH_GUARD_M)
                result = wire_tip_pivot.drop_gross_outliers(result)
                result["stickout_mm"] = (tcp_calibration.load_offset_doc() or {}).get("stickout_mm")
                result["plan_info"] = {"seed": design["seed"], "sigma_tip_per_noise": round(design["sigma_tip"], 3),
                                       "centres": [l for l, _q in centres],
                                       "orientations": [t["label"] for t in design["plan"]],
                                       "ik_dropped": design["dropped"],
                                       "corner_model_m": [float(v) for v in corner]}
                report = wire_tip_pivot.evaluate_hbeam_1g(result, model)
                message = (f"H형강 1G 회전 캘리브레이션 {'완료' if not report['reasons'] else '불통과'} (적용 안 됨) · 와이어 끝 "
                           f"{np.round(report['tip_mm'], 2).tolist()} mm (길이 {report['length_mm']:.1f}, 현재 모델 대비 "
                           f"{np.round(report['tip_change_mm'], 2).tolist() if report['tip_change_mm'] else '-'} mm) · "
                           f"rms {report['rms_mm']:.2f} mm (현재 모델이면 {report['old_model_rms_mm']:.2f} mm) · 샘플 "
                           f"{report['samples']} · 회전 폭 {report['spread_deg']:.0f}°")
                if report["reasons"]:
                    message = "ERROR · " + message + " · " + " / ".join(report["reasons"])
                else:
                    if report["warnings"]:
                        message += " · 참고: " + " / ".join(report["warnings"])
                    message += " · '결과 적용'을 누르면 사용 중인 와이어 끝 모델이 바뀝니다"
                if report["skipped"]:
                    message += " · 건너뛴 자세: " + "; ".join(report["skipped"])
                if result["dropped_samples"]:
                    message += " · 다른 곳 터치로 제외한 샘플: " + ", ".join(
                        f"#{i} ({r:.0f} mm)" for i, r in result["dropped_samples"])
            except Exception as error:
                message = f"ERROR · H형강 1G 회전 캘리브레이션: {error}"
            finally:
                if restore is not None:                  # the cable allowance lasts for this run only
                    try:
                        host.node.apply_allowed_collision_matrix(restore)
                        host.post(host.log, "TCP calibration H-beam 1G · MoveIt allowed collision matrix restored")
                    except Exception as error:
                        host.post(host.error, f"TCP calibration H-beam 1G · ACM restore failed: {error} "
                                              "(restart move_group to reset it)")
            host.post(done, message)

        def done(message):
            self.touch_run = None
            self.show_tcp_calibration(message)
            (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration H-beam 1G · {message}")
        threading.Thread(target=worker, daemon=True).start()

    HBEAM_IK_DESIGNS = 12

    def _hbeam_allow_cable_contacts(self, progress):
        """Worker: when the start posture (the H-beam 1G welding posture) collides in MoveIt only with the torch cable
        model (a flexible hose modelled rigid; 2026-11-22: link4 17 mm) and / or as the wire on the H-beam (the wire
        left on the corner: 0.2 mm), allow exactly those pairs for this run. Returns the original matrix to restore,
        or None (nothing changed). Other contacts are left to the check in _hbeam_ik_checked_design (refused before
        any motion)."""
        from construct_robot.core.collision_matrix import acm_allowing, expected_start_contacts
        host = self.host
        valid, contacts, pairs = host.node.check_state_validity("right_manipulator")
        if valid or not expected_start_contacts(pairs):
            return None
        base = host.node.read_allowed_collision_matrix()
        host.node.apply_allowed_collision_matrix(acm_allowing(base, pairs))
        message = ("시작 자세의 접촉(케이블 모델 / 와이어-형강)을 이번 캘리브레이션 동안만 허용: " + ", ".join(contacts)
                   + " (끝나면 원래대로)")
        progress(message)
        host.post(host.log, f"TCP calibration H-beam 1G · {message}")
        return base

    def _hbeam_ik_checked_design(self, corner, start_quat, model, centres, progress, current_quat=None):
        """Worker: random designs until one whose every orientation passes the IK pre-check along the run's legs
        (wire_tip_pivot.ik_feasible_plan, seeded from the measured joints); else the one with the most passing
        orientations (at least MIN_PIVOT_SAMPLES). Raises before any motion when none is good enough."""
        from geometry_msgs.msg import Pose
        from construct_robot.core.tcp_calibration import pivot_design_sigma
        node = self.host.node
        names, positions, _tcp, _prov = node.capture_measured_teaching_snapshot("right_manipulator", "tcp_calibration")

        valid, contacts, _pairs = node.check_state_validity("right_manipulator")
        if not valid:                            # MoveIt plans nothing from a colliding start (21:1x: link4 / cable)
            raise RuntimeError("지금 자세가 MoveIt에서 충돌 상태라 어떤 이동도 계획되지 않음 (로봇은 안 움직임): "
                               + ", ".join(contacts))

        from construct_robot.core.collision_matrix import unexpected_contacts

        def solve(position, quat, seed, collisions=True):
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in position)
            pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (float(v) for v in quat)
            resolved, _reason = node._solve_tcp_ik("right_manipulator", pose, names, seed, avoid_collisions=collisions)
            if resolved is None:
                return None
            joints = [resolved[n] for n in names]
            if not collisions:                   # at the touch: only the wire may meet the H-beam (22:0x scanner hit)
                valid, _text, pairs = node.check_state_validity("right_manipulator", names, joints)
                bad = [] if valid else unexpected_contacts(pairs)
                if bad:
                    return "터치 자세 충돌 " + ", ".join(f"{x}-{y}" for x, y in bad)
            return joints
        count = wire_tip_pivot.HBEAM_1G_ORIENTATIONS
        best, reasons = None, []
        for attempt in range(1, self.HBEAM_IK_DESIGNS + 1):
            if self.touch_run is not None and self.touch_run.cancelled:
                raise RuntimeError("회전 캘리브레이션 정지됨")
            progress(f"자세 계획 + IK 사전 검사 {attempt}/{self.HBEAM_IK_DESIGNS} (로봇 정지 상태)")
            design = random_pivot_plan(corner, start_quat, model, weld_quats=[q for _l, q in centres], count=count,
                                       up=wire_tip_pivot.HBEAM_1G_PLATE_UP, lift_dir=wire_tip_pivot.HBEAM_1G_LIFT_DIR,
                                       tilt_deg=wire_tip_pivot.HBEAM_1G_TILT_DEG,
                                       max_from_up_deg=wire_tip_pivot.HBEAM_1G_MAX_FROM_UP_DEG)
            kept, dropped = wire_tip_pivot.ik_feasible_plan(
                design["plan"], corner, model, wire_tip_pivot.HBEAM_1G_LIFT_DIR, wire_tip_pivot.HBEAM_1G_TURN_AWAY_M,
                wire_tip_pivot.HBEAM_1G_CLEAR, solve, positions, current_quat=current_quat)
            reasons += [r for _l, r in dropped]
            if len(kept) > wire_tip_pivot.MIN_PIVOT_SAMPLES:
                sigma = pivot_design_sigma([t["quat"] for t in kept])
                if np.isfinite(sigma[0]):
                    candidate = dict(design, plan=kept, dropped=[f"{l}: {r}" for l, r in dropped],
                                     sigma_tip=sigma[0], sigma_point=sigma[1])
                    if best is None or (len(kept), -sigma[0]) > (len(best["plan"]), -best["sigma_tip"]):
                        best = candidate
                    if len(kept) == count:
                        break
        if best is None:
            import collections
            common = collections.Counter(r.split(" (포즈")[0] for r in reasons).most_common(4)
            raise RuntimeError(f"IK 사전 검사를 통과하는 자세 세트 없음 ({self.HBEAM_IK_DESIGNS}회 시도, 로봇은 안 움직임) "
                               "· 주요 이유: " + ", ".join(f"{r} x{n}" for r, n in common))
        return best

    def pool_pivot_hbeam_1g(self):
        """Operator 2026-11-22 23:2x: one tip from the recent H-beam runs of the same wire (one corner per run), as the
        report the '결과 적용' button applies. No motion."""
        host = self.host
        if self.touch_run is not None or self.busy:
            return
        try:
            stickout = (tcp_calibration.load_offset_doc() or {}).get("stickout_mm")
            runs = wire_tip_pivot.hbeam_runs_for_pool(None if stickout is None else float(stickout))
            if len(runs) < 2:
                raise ValueError(f"합칠 실행이 {len(runs)}개 (최근 {wire_tip_pivot.HBEAM_POOL_HOURS:g}시간, 같은 와이어 돌출)")
            result = wire_tip_pivot.pooled_pivot(runs)
            result["stickout_mm"] = stickout
            report = wire_tip_pivot.evaluate_hbeam_1g(result, scan_correction.wire_tip_model(0.0212))
            message = (f"H형강 1G {len(runs)}회 실행 합침 {'완료' if not report['reasons'] else '불통과'} (적용 안 됨) · "
                       f"샘플 {report['samples']} · 와이어 끝 {np.round(report['tip_mm'], 2).tolist()} mm "
                       f"± {np.round(result['tip_sigma_mm'], 1).tolist()} (1σ) · 현재 모델 대비 "
                       f"{np.round(report['tip_change_mm'], 2).tolist()} mm · rms {report['rms_mm']:.2f} mm")
            if result["dropped_samples"]:
                message += " · 제외: " + ", ".join(result["dropped_samples"])
            if report["reasons"]:
                message = "ERROR · " + message + " · " + " / ".join(report["reasons"])
            else:
                message += " · '결과 적용'을 누르면 이 값이 사용 중인 와이어 끝 모델이 됩니다"
        except (OSError, ValueError) as error:
            message = f"ERROR · H형강 1G 실행 합치기: {error}"
        self.show_tcp_calibration(message)
        (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration H-beam 1G · {message}")

    def apply_pivot_hbeam_1g(self):
        """Apply the last passing H-beam 1G result (wire-tip model + 1G hand-eye shift). No motion."""
        from tkinter import messagebox
        host = self.host
        if self.touch_run is not None or self.busy:
            return
        if not messagebox.askyesno("H형강 1G 결과 적용", (
                "마지막 H형강 1G 회전 캘리브레이션 결과를 사용 중인 와이어 끝 모델로 적용합니다 (키보드 회전 중심, "
                "타깃 생성에 쓰임; 이전 값은 scan_teaching/history에 백업). 1G 시편 핸드아이는 바꾸지 않습니다. "
                "적용할까요?"), parent=host.root):
            return
        try:
            report = wire_tip_pivot.apply_hbeam_1g()
            message = (f"H형강 1G 결과 적용됨 ({report['computed']}) · 와이어 끝 {np.round(report['tip_mm'], 2).tolist()} mm"
                       " · 키보드 회전 중심은 다음 키보드 ON부터")
        except Exception as error:
            message = f"ERROR · H형강 1G 결과 적용: {error}"
        self.show_tcp_calibration(message)
        (host.error if message.startswith("ERROR") else host.log)(f"TCP calibration H-beam 1G · {message}")

    def stop_touch_calibration(self):
        if self.touch_run is not None:
            self.touch_run.cancel()

    def compute_tcp_calibration(self):
        try:
            result = tcp_calibration.compute_and_save()
        except Exception as error:
            self.show_tcp_calibration(f"ERROR · {error}")
            return
        message = (f"wire tip {np.round(result['tip_tcp_m'] * 1e3, 2).tolist()} mm (TCP frame), rms "
                   f"{result['rms_m'] * 1e3:.2f} mm over {len(result['residuals_m'])} samples, tilt spread "
                   f"{result['spread_deg']:.0f} deg → {result['file']} · 4패스 티칭 다시 쓰기 권장")
        self.host.log(f"TCP calibration · {message}")
        self.show_tcp_calibration(message)
        self.show_four_pass()

    def clear_tcp_samples(self):
        tcp_calibration.clear_samples()
        self.show_tcp_calibration("samples cleared (archived in history)")

    # ---- shared ----------------------------------------------------------------------------------------------

    def _set_busy(self, busy, lock_tabs=True):
        self.busy = busy
        for button in self.scan_buttons.values():
            button.configure(state=tk.DISABLED if busy else tk.NORMAL)
        for button in getattr(self, "cancel_buttons", None) or [self.direct_cancel_button]:
            button.configure(state=tk.NORMAL if busy else tk.DISABLED)
        # Lock the other operator pages, TASK sub-pages and 1G / 3G tab while the robot scans.
        notebooks = tuple(n for n in (self.host.operator_notebook, self.host.task_notebook,
                                      getattr(self, "kind_notebook", None)) if n is not None)
        if busy and lock_tabs:
            self._tab_states = {}
            for notebook in notebooks:
                selected = notebook.select()
                for tab in notebook.tabs():
                    if tab != selected:
                        self._tab_states[(notebook, tab)] = notebook.tab(tab, "state")
                        notebook.tab(tab, state=tk.DISABLED)
        elif not busy:
            for (notebook, tab), state in self._tab_states.items():
                notebook.tab(tab, state=state)
            self._tab_states = {}

    def _motion_blocker(self, moves_robot=True, check_live=True):
        """Reason a scan may not start now, or None."""
        host = self.host
        if host.sequence_running or host.seam_auto_running or host.node.active_motion_goal is not None:
            return "Stop the current motion / sequence before starting a scan"
        if host.keyboard_velocity_arm is not None or host.keyboard_velocity_switching or host.keyboard_jog_enabled.get():
            return "Disable Keyboard Teaching before scanning"
        live = getattr(host.node, "scanner_live", None)
        if check_live and live is not None and live.active:
            return "Stop scanner live view (1. CONNECTION) first: the sensor accepts one client"
        if moves_robot and (not host.execution_allowed or not host.robot_connected.get("right", False)):
            return "Right robot must be connected and motion execution enabled"
        return None
