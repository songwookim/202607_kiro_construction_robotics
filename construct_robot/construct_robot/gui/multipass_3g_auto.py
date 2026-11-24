"""1G/3G multipass auto sequence - drives the shared step buttons and Execute in order:

first a joint move to D (the scan end pose, operator 05:0x), then

per pass (1G P1–P4, 3G P1–P3): scan C -> D -> C -> Apply P# (the mode's pass parameters
+ posture) -> 3 Load P# -> Build Weld Scenario -> Execute (ARC, real weld) -> torch wire cut -> D (scan end pose);
then it waits at D until the operator presses Play (not after the last pass).

One confirmation at the start covers every Execute of the run (the per-Execute dialog is skipped); each Execute still
runs its own preflight and STOP NOW / an unrecovered failed step stops the sequence. The executor may recover one
pre-ARC approach contact per scenario (outward retreat and guarded reapproach). The runner never retries a weld
or skips a failed stage. The robot is stopped with STOP NOW.
"""

import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from construct_robot.application import multipass_3g_steps as steps3g
from construct_robot.application.tcp_ik_batch import tcp_ik_ready

POLL_MS = 500
SCAN_TIMEOUT_S = 900.0               # scan + estimate
EXECUTE_START_S = 5.0                # Execute must be running this long after it was requested
PENDING = "3g-auto-pending"
STAGE_TEXT = {"scan": "스캔 C→D→C", "params": "P# 파라미터 + 자세 적용", "load": "P# 불러오기",
              "build": "Build Weld Scenario", "weld": "용접 Execute (ARC)", "cut": "와이어 컷 Execute",
              "to_d": "D 자세로 이동", "wait_play": "D에서 Play 대기"}


class Multipass3GAuto:
    def __init__(self, panel, parent):
        self.panel = panel
        self.position = panel.position
        self.last_pass = 3 if self.position == "3G" else 4
        self.host = panel.host
        self.widget = parent
        self.plan = []
        self.index = 0
        self.active = False
        self.waiting_play = False
        self._stage_started = 0.0
        self._scan_before = None
        self._after_id = None
        self.first_pass = 1
        self.paused_at = None
        self._d_busy = False
        self.status = tk.StringVar(value=f"자동: D로 이동 → P1→P{self.last_pass} (스캔 → 적용 → 불러오기 → 빌드 → 용접 → 와이어 컷 → D → Play 대기)")
        row = ttk.Frame(parent)
        row.pack(fill=tk.X)
        self.start_button = ttk.Button(row, text=f"{self.position} 멀티패스 자동 P1→P{self.last_pass} (ARC)", command=self.start)
        self.start_button.pack(side=tk.LEFT, padx=2, pady=2)
        self.restart_button = ttk.Button(row, text="선택 P#부터 시작 / 재시작 (ARC)", command=self.start_selected)
        self.restart_button.pack(side=tk.LEFT, padx=2, pady=2)
        self.play_button = ttk.Button(row, text="▶ Play (다음 패스)", command=self.play, state=tk.DISABLED)
        self.play_button.pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(row, text="자동 중단", command=lambda: self.abort("운전자 중단")).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Label(parent, textvariable=self.status, wraplength=1050, justify=tk.LEFT).pack(anchor=tk.W, padx=6)

    # ------------------------------------------------------------------ control
    def _say(self, text, error=False):
        self.status.set(text)
        (self.host.error if error else self.host.log)(f"{self.position} AUTO · {text}")

    def start(self):
        self._start_from(1)

    def start_selected(self):
        try:
            k = int(self.panel.pass_number.get())
        except (ValueError, tk.TclError):
            self._say("Pass 번호를 선택하세요", error=True)
            return
        self._start_from(k)

    def _start_from(self, first):
        if self.active:
            self._say("이미 진행 중", error=True)
            return
        if first not in range(1, self.last_pass + 1):
            self._say(f"{self.position}: P1~P{self.last_pass}를 선택하세요", error=True)
            return
        sensing = getattr(self.host, "precision_sensing_test_panel", None)
        if self._d_busy or any(getattr(sensing, flag, False) for flag in ("busy", "capturing", "estimating")):
            self._say("이전 이동 / 스캔 / 추정이 끝난 뒤 재시작하세요", error=True)
            return
        blocked = self.panel._blocked(motion=True, retry=lambda: self._start_from(first))
        if blocked:
            self._say(f"시작: {blocked}", error="해제 중" not in blocked)
            return
        # the first move is a joint move to D (no touch guard): start out of the groove, as the scan does
        current = self.host.node._current_tcp_pose("right_manipulator")
        start = (self.host.taught_robot_poses.get("weld_start") or (None,) * 4)[3]
        if current is None:
            self._say("시작 불가: 현재 TCP 없음", error=True)
            return
        clearance = self.panel.clearance_error(current, start)
        if clearance:
            self._say(f"시작 불가: {clearance}", error=True)
            return
        if not messagebox.askyesno(
                f"{self.position} 멀티패스 자동", f"D 자세로 이동한 뒤 P{first} → P{self.last_pass}를 자동으로 진행합니다:\n"
                "스캔 → 파라미터 적용 → 불러오기 → 빌드 → 실용접(ARC) → 와이어 컷 → D 자세\n"
                "선택 패스는 처음부터 다시 용접합니다. 이미 일부/전부 용접한 패스인지 확인하세요.\n"
                f"마지막 패스 전까지 D에서 Play를 기다립니다. 각 Execute 확인창은 뜨지 않습니다.\n\n시작할까요?"):
            return
        self.plan = steps3g.auto_plan(range(first, self.last_pass + 1), position=self.position)
        self.first_pass = first
        self.paused_at = None
        self.waiting_play = False
        self.play_button.configure(state=tk.DISABLED)
        self.panel.pass_number.set(first)
        self.index = 0
        self.active = True
        # STOP NOW leaves sequence_stop_requested set until the next Execute resets it; a STOP pressed BEFORE this
        # confirmed start must not abort the new run at its first stage (operator 2026-11-13 19:17) - only a STOP
        # during the run does
        self.host.sequence_stop_requested = False
        self._run_stage()

    def abort(self, why):
        if not self.active:
            return
        self.active = False
        self.waiting_play = False
        self.play_button.configure(state=tk.DISABLED)
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        k, stage = self.plan[self.index] if self.index < len(self.plan) else (None, None)
        self.paused_at = (k, stage)
        if k is not None:
            self.panel.pass_number.set(k)
        where = f"P{k} {STAGE_TEXT.get(stage, stage)}" if k else ""
        self._say(f"재시작 대기 · {where} · {why} · 선택 P#부터 재시작 가능 (로봇이 움직이면 STOP NOW)", error=True)

    def play(self):
        if not (self.active and self.waiting_play):
            return
        self.waiting_play = False
        self.play_button.configure(state=tk.DISABLED)
        self._next()

    def _next(self):
        self.index += 1
        if self.index >= len(self.plan):
            self.active = False
            self.paused_at = None
            self._say(f"자동 완료 · P{self.first_pass}→P{self.last_pass} 용접 끝, D 자세")
            return
        self._run_stage()

    def _poll(self, check):
        self._after_id = self.widget.after(POLL_MS, lambda: self._tick(check))

    def _interrupted(self):
        if self.host.welding_position != self.position:
            self.abort(f"작업 모드 변경: {self.position} → {self.host.welding_position}")
            return True
        if getattr(self.host, "sequence_stop_requested", False):
            self.abort("STOP 요청 감지: 자동 진행 중단")
            return True
        return False

    def _tick(self, check):
        self._after_id = None
        if not self.active:
            return
        if self._interrupted():
            return
        try:
            done = check()
        except Exception as error:          # a broken check ends the run, never leaves it hanging
            self.abort(str(error))
            return
        if done:
            self._next()
        elif self.active:
            self._poll(check)

    # ------------------------------------------------------------------ stages
    def _run_stage(self):
        if self._interrupted():
            return
        k, stage = self.plan[self.index]
        self._stage_started = time.monotonic()
        self._say(f"P{k} · {STAGE_TEXT[stage]} ({self.index + 1}/{len(self.plan)})")
        try:
            getattr(self, f"_stage_{stage}")(k)
        except Exception as error:
            self.abort(str(error))

    def _stage_scan(self, k):
        root = self.panel.scan_root()
        scans = sorted(p.name for p in root.glob("*_scan"))
        self._scan_before = scans[-1] if scans else ""
        self.panel.pass_number.set(k)
        if not self.panel.scan(from_auto=True):
            raise RuntimeError("스캔을 시작하지 못함 (멀티패스 단계 상태 확인)")
        sensing = self.host.precision_sensing_test_panel

        def check():
            if time.monotonic() - self._stage_started > SCAN_TIMEOUT_S:
                raise RuntimeError("스캔 / 추정이 끝나지 않음 (로그 확인)")
            result = getattr(sensing, "local_scan_result", None)
            if result is None or sensing.busy:
                return False
            if result.get("status") != "OK" or not result.get("folder"):
                raise RuntimeError(f"스캔 실패: {result.get('message')}")
            scan = Path(result["folder"])
            if scan.name <= self._scan_before:
                raise RuntimeError("이번 실행의 새 스캔이 아님")
            estimate = getattr(sensing, "local_estimate_result", None)
            if (getattr(sensing, "estimating", False) or not estimate
                    or estimate.get("scan_dir") != str(scan) or estimate.get("status") == "PENDING"):
                return False
            if estimate.get("status") != "OK":
                raise RuntimeError(f"추정 실패: {estimate.get('message')}")
            self._scan_dir = scan
            return True
        self._poll(check)

    def _stage_params(self, k):
        if not self.panel.params_panel().apply_pass(k):
            raise RuntimeError("파라미터 적용 실패")
        self._poll(self._ik_ready)

    def _stage_load(self, k):
        scan, why = steps3g.newest_estimated_scan(self.panel.scan_root())
        if scan != self._scan_dir:
            raise RuntimeError(f"이번 스캔이 아님: {why or scan}")
        self.panel.pass_number.set(k)
        if not self.panel.load_pass():
            raise RuntimeError("불러오기 실패 (멀티패스 단계 상태 확인)")
        def check():
            loaded = self.panel.pass_load_result
            if time.monotonic() - self._stage_started > 120.0:
                raise RuntimeError("패스 생성 / 관절 계산 시간 초과; 재로드 필요")
            if (not loaded or loaded.get("scan_dir") != str(scan) or loaded.get("pass") != k
                    or loaded["status"] == "PENDING"):
                return False
            if loaded["status"] != "OK":
                raise RuntimeError(f"패스 불러오기 실패: {loaded.get('message')}")
            return self._ik_ready()
        self._poll(check)

    def _ik_ready(self):
        if tcp_ik_ready(self.host):
            return True
        if time.monotonic() - self._stage_started > 120.0:
            raise RuntimeError("패스 관절 계산/적용 시간 초과; 재로드 필요")
        return False

    def _stage_build(self, k):
        host = self.host
        if not bool(host.scan_cycle_traverse_enabled.get()):
            raise RuntimeError("Traverse (START touch)가 꺼져 있음")
        host.sequence_steps = []
        host.build_sensed_weld_sequence()
        rows = list(host.sequence_steps)
        if not any(row.get("type") == "digital_weld" for row in rows):
            raise RuntimeError("Build Weld Scenario 실패 (로그 확인)")
        self._next()

    def _execute(self):
        host = self.host
        host.sequence_model.status = PENDING
        host.run_sequence(True, True, confirmed=True)

        def check():
            if host.sequence_running:
                return False
            status = host.sequence_model.status
            if status == PENDING:
                if time.monotonic() - self._stage_started > EXECUTE_START_S:
                    raise RuntimeError("Execute가 시작되지 않음 (로그의 preflight 확인)")
                return False
            if status != "complete":
                raise RuntimeError(f"시퀀스 실패: {status}")
            return True
        self._poll(check)

    def _stage_weld(self, k):
        self._execute()

    def _stage_cut(self, k):
        self.host.sequence_steps = []
        if not self.host.build_torch_clean_sequence(cut_only=True):
            raise RuntimeError("와이어 컷 빌드 실패")
        self._execute()

    def _stage_to_d(self, k):
        from construct_robot.application.direct_scan import load_scan_pose
        host = self.host
        blocked = self.panel._blocked(motion=True)
        if blocked:
            raise RuntimeError(blocked)
        end = load_scan_pose(host.precision_sensing_test_panel.scan_point_path("3g_end" if self.position == "3G" else "local_end"))
        scale = max(0.01, min(1.0, float(host.velocity_percent.get()) / 100.0))
        step = {"type": "named_pose", "pose_name": "scan_end", "pose_label": f"Scan end D ({self.position} auto)",
                "planning_group": "right_manipulator", "joint_names": tuple(end.joint_names),
                "positions": tuple(end.positions), "tcp_pose": end.tcp, "use_joint_planning": True,
                "velocity_scale": scale, "touch_guard": False, "continue_after_touch": False}
        result = {}
        self._d_busy = True

        def worker():
            try:
                # Only a newly confirmed start clears an old STOP. Never clear a
                # STOP arriving between scheduling this worker and dispatch.
                if getattr(host, "sequence_stop_requested", False) or host.welding_position != self.position:
                    result["ok"], result["text"] = False, "D 이동 전 STOP 또는 작업 모드 변경"
                    return
                result["ok"], result["text"] = host.node.run_sequence_named_pose(step, True)
            except Exception as error:
                result["ok"], result["text"] = False, str(error)
            finally:
                self._d_busy = False
        try:
            threading.Thread(target=worker, daemon=True).start()
        except Exception:
            self._d_busy = False
            raise

        def check():
            if "ok" not in result:
                return False
            if not result["ok"]:
                raise RuntimeError(f"D 이동 실패: {result['text']}")
            return True
        self._poll(check)

    def _stage_wait_play(self, k):
        self.waiting_play = True
        self.play_button.configure(state=tk.NORMAL)
        self._say(f"P{k} 끝 · D에서 대기 · 확인 후 ▶ Play → P{k + 1} 스캔부터")
