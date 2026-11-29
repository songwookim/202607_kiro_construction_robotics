"""Sequence Builder · 1G/3G multipass steps: one button per stage of a pass, so each result can be
looked at before the next. Nothing welds: the start-touch build stops at the touched START.

0 out of the groove (ROBOT MOVES now) · 1 scan C → D → C (ROBOT MOVES now; the Scan tab's own scan) · 2 Apply P#
(mode-specific parameters) · 3 Load Selected Pass P# · 4 touch correction (3G only; rows → Execute) · 5 start
touch only (rows → Execute).
"""

import threading
import time
import tkinter as tk
from tkinter import ttk

from construct_robot.application import multipass_3g_steps as steps3g
from construct_robot.application import scan_cycle_params as scp

SCAN_MIN_CLEARANCE_M = 0.040          # outward from START: +Y in 3G, plate normal / +Z in 1G
RETREAT_VELOCITY_SCALE_MAX = 0.2


class Multipass3GStepsPanel:
    def __init__(self, host, parent, position="3G"):
        if position not in ("1G", "3G"):
            raise ValueError("position must be 1G or 3G")
        self.position = position
        self.host = host
        self.pass_number = tk.IntVar(value=1)
        touch_step = " → (4 터치 보정 → Execute, 끝나면 자동 적용)" if position == "3G" else ""
        self.status = tk.StringVar(value=f"{position} 단계: 0 → 1 → 2 → 3{touch_step} → 5 → Execute · 아크 없음")
        self.busy = False
        self.pass_load_result = None
        # operator 2026-11-25: the run's stage list first (as the H-beam sequence tab), the one-at-a-time buttons below
        from construct_robot.gui.multipass_3g_auto import Multipass3GAuto
        self.auto = Multipass3GAuto(self, parent)
        box = ttk.LabelFrame(parent, text=f"{position} 단계 버튼 (하나씩 · 용접 없음)")
        box.pack(fill=tk.X, pady=(0, 4))
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        ttk.Label(row, text="Pass").pack(side=tk.LEFT, padx=(6, 2))
        ttk.Combobox(row, textvariable=self.pass_number, values=scp.passes_for(position), width=3,
                     state="readonly").pack(side=tk.LEFT, padx=(0, 6))
        for text, command in (("0 홈 밖으로 100 mm (ROBOT MOVES)", self.retreat),
                              ("1 스캔 C→D→C (ROBOT MOVES)", lambda: self.scan()),
                              ("2 P# 파라미터 적용", self.apply_params),
                              ("3 P# 불러오기", self.load_pass),
                              *([("4 터치 보정 빌드", self.build_touch_correction)] if position == "3G" else []),
                              ("5 시작 터치까지 빌드", self.build_start_touch)):
            ttk.Button(row, text=text, command=command).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Label(box, textvariable=self.status, wraplength=1050, justify=tk.LEFT).pack(anchor=tk.W, padx=6)

    # ------------------------------------------------------------------ helpers
    def _k(self):
        return int(self.pass_number.get())

    def _report(self, text, error=False):
        self.status.set(text)
        (self.host.error if error else self.host.log)(f"{self.position} STEPS · {text}")

    def _keyboard_off_then(self, retry):
        """Operator 2026-11-13: there is no Disable button - a checked Keyboard Teaching is switched off here and
        `retry` (the pressed button) runs again once the controller handover succeeded. True when it had to."""
        host = self.host
        if getattr(host, "keyboard_velocity_switching", False):
            return True
        if getattr(host, "keyboard_velocity_arm", None) is None:
            if getattr(host, "keyboard_jog_enabled", None) is not None and host.keyboard_jog_enabled.get():
                host.keyboard_jog_enabled.set(False)          # checked but never switched on: just untick it
            return False
        host._after_keyboard_disabled = retry
        host._disable_keyboard_velocity_async()
        return True

    def _blocked(self, motion=False, retry=None):
        host = self.host
        if motion and retry is not None and getattr(host, "welding_position", "1G") == self.position \
                and self._keyboard_off_then(retry):
            return "키보드 티칭 해제 중 → 해제되면 자동으로 계속"
        if getattr(host, "welding_position", "1G") != self.position:
            return f"Welding · {self.position} 작업을 먼저 선택하세요"
        if host.sequence_running or self.busy:
            return "시퀀스 / 단계 동작 중"
        if motion:
            if not host.execution_allowed or not host.robot_connected.get("right", False):
                return "로봇 실행 불가 (연결 / 실행 허용 확인)"
            if getattr(host, "keyboard_velocity_arm", None) is not None:
                return "키보드 티칭을 끄세요"
        return None

    def _params(self):
        return self.params_panel().params()

    def params_panel(self):
        return (self.host.scan_cycle_params_3g_panel if self.position == "3G"
                else self.host.scan_cycle_params_panel)

    def scan_root(self):
        from construct_robot.io.scan_paths import scan_results_root, scan_results_root_3g
        return scan_results_root_3g() if self.position == "3G" else scan_results_root()

    def outward(self):
        if self.position == "3G":
            return (0., 1., 0.)
        from construct_robot.application.scan_four_pass import four_pass_plate_normal, four_pass_position
        folder = getattr(self.host, "four_pass_loaded_folder", None)
        normal = four_pass_plate_normal(folder) if folder and four_pass_position(folder) == "1G" else None
        if normal is None:
            return (0., 0., 1.)
        import math
        length = math.sqrt(sum(v*v for v in normal))
        if len(normal) != 3 or not math.isfinite(length) or length < .5:
            raise ValueError("invalid 1G plate normal")
        sign = 1 if normal[2] >= 0 else -1
        up = [sign*v/length for v in normal]
        # Reuse the same direction validation used by the actual retreat.
        from geometry_msgs.msg import Pose
        steps3g.retreat_target(Pose(), up=up, position="1G")
        return up

    def clearance_error(self, current, start):
        if start is None:
            return "1G START 기준이 없음: 먼저 교시/패스를 불러오세요" if self.position == "1G" else None
        try:
            gap = sum((getattr(current.position, a)-getattr(start.position, a))*v
                      for a, v in zip("xyz", self.outward()))
        except ValueError as error:
            return str(error)
        if gap < SCAN_MIN_CLEARANCE_M:
            return f"TCP가 홈에서 {gap*1000:.0f} mm - 먼저 0 홈 밖으로"
        return None

    # ------------------------------------------------------------------ 0 out of the groove
    def retreat(self):
        blocked = self._blocked(motion=True, retry=self.retreat)
        if blocked:
            self._report(f"0 홈 밖으로: {blocked}", error=True)
            return
        host = self.host
        try:
            current = host.node._current_tcp_pose("right_manipulator")
            if current is None:
                raise ValueError("현재 TCP 없음")
            target = steps3g.retreat_target(current, up=self.outward(), position=self.position)
            scale = min(RETREAT_VELOCITY_SCALE_MAX, max(0.01, float(host.velocity_percent.get()) / 100.0))
        except (ValueError, tk.TclError) as error:
            self._report(f"0 홈 밖으로: {error}", error=True)
            return
        self.busy = True
        self.status.set(f"0 홈 밖으로 100 mm ({self.position}) 이동 중...")

        def worker():
            from construct_robot.core.cartesian_path_common import named_tcp_linear_waypoints
            try:
                host.sequence_stop_requested = False
                points = named_tcp_linear_waypoints(current, target)
                ok, text = host.node.run_sequence_cartesian_motion({
                    "planning_group": "right_manipulator", "interpolation_step": 0.002, "velocity_scale": scale,
                    "tcp_speed_m_s": 0.0, "points": points, "path_kind": f"{self.position} steps · out of the groove 100 mm",
                    # it may start with the wire on the work (after a start touch): no touch guard, initial ON ok
                    "touch_guard": False, "continue_after_touch": False, "allow_initial_touch_motion": True,
                }, True)
            except Exception as error:
                ok, text = False, str(error)
            host.post(self._retreat_done, ok, text)
        threading.Thread(target=worker, daemon=True).start()

    def _retreat_done(self, ok, text):
        self.busy = False
        self._report(f"0 홈 밖으로 100 mm: {'완료' if ok else '실패'} · {text}", error=not ok)

    # ------------------------------------------------------------------ 1 scan
    def scan(self, from_auto=False):
        blocked = self._blocked(motion=True, retry=None if from_auto else self.scan)
        if blocked:
            self._report(f"1 스캔: {blocked}", error=True)
            return False
        host = self.host
        current = host.node._current_tcp_pose("right_manipulator")
        start = (host.taught_robot_poses.get("weld_start") or (None,) * 4)[3]
        if current is None:
            self._report("1 스캔: 현재 TCP 없음", error=True)
            return False
        clearance = self.clearance_error(current, start)
        if clearance:
            self._report(f"1 스캔: {clearance}", error=True)
            return False
        self._report("1 스캔 C → D → C 시작 → 홈 추정 (선택 패스는 3 P# 불러오기에서 생성)")
        return bool(host.precision_sensing_test_panel.start_local_scan(self.position))

    # ------------------------------------------------------------------ 2 params
    def apply_params(self):
        blocked = self._blocked()
        if blocked:
            self._report(f"2 파라미터: {blocked}", error=True)
            return
        k = self._k()
        if self.params_panel().apply_pass(k):
            self._report(f"2 P{k} {scp.PASS_NAMES_3G[k] if self.position == '3G' else ''} 파라미터 + 자세 적용 → 다음: 3 P{k} 불러오기")

    # ------------------------------------------------------------------ 3 load the pass
    def load_pass(self):
        blocked = self._blocked()
        if blocked:
            self._report(f"3 불러오기: {blocked}", error=True)
            return False
        from construct_robot.application.scan_four_pass import ensure_scan_pass, ensure_scan_pass_3g
        host, k = self.host, self._k()
        sensing = host.precision_sensing_test_panel
        if any(getattr(sensing, flag, False) for flag in ("busy", "capturing", "estimating")):
            self._report("3 불러오기: 스캔 / 추정 완료를 기다리세요", error=True)
            return False
        scan, why = steps3g.newest_estimated_scan(self.scan_root())
        if scan is None:
            self._report(f"3 불러오기: {why}", error=True)
            return False
        estimate = getattr(sensing, "local_estimate_result", None)
        if estimate and estimate.get("scan_dir") == str(scan) and estimate.get("status") != "OK":
            self._report("3 불러오기: 최신 추정 실패 - 다시 추정하세요", error=True)
            return False
        self.busy = True
        self.pass_load_result = {"status": "PENDING", "scan_dir": str(scan), "pass": k}
        self._report(f"3 P{k} 생성 / 불러오기 중 · {scan.name}")

        def done(folder, elapsed, error=None):
            self.busy = False
            newest, why = steps3g.newest_estimated_scan(self.scan_root())
            if (newest != scan or self._k() != k or host.welding_position != self.position
                    or any(getattr(sensing, flag, False) for flag in ("busy", "capturing", "estimating"))):
                error = error or "스캔 또는 선택 패스가 변경됨 - 다시 불러오세요"
            loader = host.load_scan_pass_3g if self.position == "3G" else host.load_scan_pass
            if error is None and not loader(folder, k):
                error = "선택 패스 적용 / 관절 계산 시작 실패 (로그 확인)"
            self.pass_load_result = {"status": "ERROR" if error else "OK", "scan_dir": str(scan),
                                     "pass": k, "message": error}
            if error:
                self._report(f"3 P{k}: {error}", error=True)
                return
            host.log(f"{self.position} P{k} · prepare/load {elapsed:.3f}s · selected-pass IK started · {folder}")
            self._pass_loaded(folder, k)

        def worker():
            started = time.perf_counter()
            try:
                folder = (ensure_scan_pass_3g(scan, k) if self.position == "3G"
                          else ensure_scan_pass(scan, k, "1G"))
            except Exception as error:
                host.post(done, None, time.perf_counter() - started, str(error))
                return
            host.post(done, folder, time.perf_counter() - started)
        threading.Thread(target=worker, daemon=True).start()
        return True

    def _pass_loaded(self, folder, k):
        host = self.host
        self._show_loaded_targets(k)
        source = (host.teaching_capture_provenance.get("weld_start") or {}).get("capture_source", "taught")
        try:
            corrected = self.position == "3G" and self._params()["passes"][k]["groove_touch"]
        except ValueError:
            corrected = False
        after = ("4 터치 보정 빌드 → Execute (끝나면 자동 적용)" if corrected and not self._touch_corrected(folder, k)
                 else "5 시작 터치까지 빌드 → Execute")
        self._report(f"3 P{k} 불러옴 · {folder.name} · START 출처 {source} → 다음: {after}")

    def _show_loaded_targets(self, k):
        """Operator 2026-11-13: RViz shows the loaded P#'s START / GOAL (TCP, wire tip, wait poses) with the scan -
        exactly the corrected references this load applies. Display only; a failure is logged, never blocks."""
        host = self.host
        try:
            reference = host.four_pass_corrected[k]
            targets = {end: ((reference[end].position.x, reference[end].position.y, reference[end].position.z),
                             (reference[end].orientation.x, reference[end].orientation.y,
                              reference[end].orientation.z, reference[end].orientation.w))
                       for end in ("start_wait", "start", "goal_wait", "goal")}
            try:
                from construct_robot.application.scan_correction import wire_tip_model
                tip = wire_tip_model(0.0212)
            except Exception:
                tip = None
            # the expected real wire = model tip - the common tcp_shift (the shift moves the TCP so that the model tip
            # lands that far past the aim); a per-pass translation is meant to move the real wire and stays in
            offset = None
            if self.position == "3G":
                from construct_robot.application.scan_four_pass import load_target_adjustment
                adjustment = load_target_adjustment("3G")
                if adjustment is not None:
                    offset = [-float(v) for v in adjustment["tcp_shift_world_m"]]
            host.precision_sensing_test_panel.show_estimate(
                (self.pass_load_result or {}).get("scan_dir"), kind=self.position,
                loaded={"k": k, "targets": targets, "tip": tip, "tip_offset_world": offset})
        except Exception as error:
            host.error(f"RViz P{k} loaded targets: {error}")

    @staticmethod
    def _touch_corrected(folder, k=1):
        import yaml
        try:
            doc = yaml.safe_load((folder / f"pass_{k}.yaml").read_text()) or {}
        except (OSError, yaml.YAMLError):
            return False
        return bool((doc.get("generated_from") or {}).get("touch_correction"))

    # ------------------------------------------------------------------ 4 touch correction
    def build_touch_correction(self):
        blocked = self._blocked()
        if blocked:
            self._report(f"4 터치 보정: {blocked}", error=True)
            return
        k = self._k()
        try:
            enabled = self._params()["passes"][k]["groove_touch"]
        except ValueError as error:
            self._report(f"4 터치 보정: 파라미터 오류 {error}", error=True)
            return
        if not enabled:
            self._report(f"4 터치 보정: P{k}는 MULTIPASS PARAMS에서 Touch corr. 꺼짐", error=True)
            return
        if self.host.build_groove_touch_3g(k):
            what = "바닥 + 벽" if k == 1 else "벽 쪽 비드면 + 벽, 패스 위치 비드면"
            self._report(f"4 P{k} 터치 보정 행 빌드 · Execute (끝 → 시작, {what} 터치, 아크 없음) → 끝나면 P{k} 자동 "
                         "적용 → 5 시작 터치 확인 또는 Build Weld Scenario")

    # ------------------------------------------------------------------ 5 start touch only
    def build_start_touch(self):
        blocked = self._blocked()
        if blocked:
            self._report(f"5 시작 터치: {blocked}", error=True)
            return
        host = self.host
        if not bool(host.scan_cycle_traverse_enabled.get()):
            self._report("5 시작 터치: Traverse (START touch)를 켜세요 (2 파라미터 적용이 켭니다)", error=True)
            return
        # the Sequence holds only this step (as the touch-correction build): Execute runs nothing else
        before = list(host.sequence_steps)
        host.sequence_steps = []
        host.build_sensed_weld_sequence()
        built = list(host.sequence_steps)
        try:
            if not built:
                raise ValueError("빌드 실패 (로그 확인)")
            kept = steps3g.start_touch_only(built)
        except ValueError as error:
            host.sequence_steps = before
            host.refresh_sequence_table(select_last=True)
            self._report(f"5 시작 터치: {error}", error=True)
            return
        host.sequence_steps = kept
        host.refresh_sequence_table(select_last=True)
        policy = next(s for s in kept if s.get("weld_scenario_stage") == "start_contact")["start_touch_probe"]
        mode = "1G: START에서 World −Z 터치 탐색" if self.position == "1G" else ("스캔 START: 5 mm 위에서 -Y 탐색, 닿은 높이가 시작 높이" if policy.get("approach_clearance_m")
                else "티칭 START: START까지 간 뒤 더 깊게만")
        self._report(f"5 시작 터치까지 {len(kept)}행 (ARC 없음 · {mode}) → Execute → 와이어 위치 확인 → 0 홈 밖으로")
