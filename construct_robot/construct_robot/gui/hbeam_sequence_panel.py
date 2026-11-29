"""H-beam sequence tab, next to the 1G / 3G multipass tabs (operator 2026-11-23).

Runs application.hbeam_sequence.STAGES in order (all, from a selected stage, or one stage) with the existing
actions: a joint move to the saved H-beam scan reference posture or to the task's taught Initial pose, a scan and end
estimate, H-BEAM PARAMS Apply P# + Build Weld Scenario + Execute (ARC), and the torch wire cut.
The sequence tab can use saved weld targets and choose the scan backend independently. The sensing tab uses each new
scan to calculate weld targets. One confirmation at the start covers
every Execute of the run; each Execute still runs its own preflight, and a failed action or STOP ends the run (no
retry, nothing skipped). The robot is stopped with STOP NOW.

Consecutive motions (scan reference / Initial pose, and the cleaner '01. start' when a wire cut follows) run as one
joint move that does not stop at the postures in between (operator 2026-11-24 "구분동작 없이 interpolation";
node.run_blended_joint_path, every sample collision-checked first). When that move cannot be used the postures are
moved one by one as before, and the cut then starts at its '01. start' row either way.
"""

from contextvars import copy_context
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from construct_robot.application import hbeam_sequence as hs
from construct_robot.application import hbeam_scan_weld as scan_weld
from construct_robot.application.hbeam_sensing import HBeamFiles, LIVE_STEPS, hbeam_motion_scope
from construct_robot.application.tcp_ik_batch import tcp_ik_ready

POLL_MS = 500
PENDING = "hbeam-sequence-pending"
EXECUTE_START_S = 5.0
IK_TIMEOUT_S = 120.0
SCAN_TIMEOUT_S = 1800.0              # the operator approves the scan motions
JOINT_LABELS = {"1G": "상부 플랜지 (1G)", "3G": "웨브 (3G)"}
JOINT_IDS = {"1G": "top_flange", "3G": "web"}
# The regular sequence records the taught sweep. The Hongik option uses the independent scan-based programme.
SCAN_WITH_HONGIK = False


class HBeamSequencePanel:
    def __init__(self, host, parent):
        self.host = host
        self.widget = parent
        self.plan = []
        self.index = 0
        self.active = False
        self._after_id = None
        self._started = 0.0
        self._command = None
        self._move_busy = False
        self._cut_from_start = None
        self.scan_based = False
        self._saved_targets = None
        self.motion_owner = None
        self.scan_listbox = None
        self.done = set()
        self.status = tk.StringVar(value="H형강 시퀀스: " + hs.summary())
        # operator 2026-11-24: the sequence's scans go without waiting for RUN (the start confirmation covers them)
        self.auto_scan_approval = tk.BooleanVar(value=True)
        self.use_hongik_scan = tk.BooleanVar(value=SCAN_WITH_HONGIK)
        self.use_corrected_targets = tk.BooleanVar(value=False)
        # operator 2026-11-27: "2배속" - FAKE ARC motion tests only (refused with a real ARC)
        self.double_speed = tk.BooleanVar(value=False)
        self._speed_factor = 1.0
        box = ttk.LabelFrame(parent, text="H형강 시퀀스 · 1G P1/P2 → 3G P1/P2 (실용접 ARC 포함)")
        box.pack(fill=tk.X, pady=(0, 4))
        self.listbox = tk.Listbox(box, height=min(len(hs.STAGES), 18), width=60, exportselection=False)
        scroll = ttk.Scrollbar(box, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side=tk.LEFT, padx=(6, 0), pady=4)
        scroll.pack(side=tk.LEFT, fill=tk.Y, pady=4)
        buttons = ttk.Frame(box)
        buttons.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=4)
        for text, command in (("전체 시작 (ARC)", lambda: self.start(0)),
                              ("선택 단계부터 (ARC)", lambda: self.start(self._selected())),
                              ("선택 단계만", lambda: self.start(self._selected(), only=True)),
                              ("스캔 이동 승인 (RUN)", self.confirm_scan),
                              ("시퀀스 중단", lambda: self.abort("운전자 중단"))):
            ttk.Button(buttons, text=text, command=command).pack(fill=tk.X, pady=1)
        self.corrected_check = ttk.Checkbutton(
            buttons, text="보정 목표 사용 (저장값)", variable=self.use_corrected_targets)
        self.corrected_check.pack(fill=tk.X, pady=1)
        self.hongik_check = ttk.Checkbutton(buttons, text="홍익 서버 사용 (홈 기준 이동)",
                                            variable=self.use_hongik_scan, command=self._fill_list)
        self.hongik_check.pack(fill=tk.X, pady=1)
        ttk.Checkbutton(buttons, text="스캔 이동 자동 승인", variable=self.auto_scan_approval).pack(fill=tk.X, pady=1)
        self.double_speed_check = ttk.Checkbutton(buttons, text="2배속 (FAKE ARC 모션 테스트 전용)",
                                                  variable=self.double_speed)
        self.double_speed_check.pack(fill=tk.X, pady=1)
        ttk.Label(parent, textvariable=self.status, wraplength=1050, justify=tk.LEFT).pack(anchor=tk.W, padx=6)
        self._fill_list()

    def add_scan_view(self, parent):
        """Show the same sequence runner in the H-beam sensing tab."""
        box = ttk.LabelFrame(parent, text="스캔 기반 전체 시퀀스 · 1G P1/P2 → 3G P1/P2")
        box.pack(fill=tk.X, pady=(0, 4))
        self.scan_listbox = tk.Listbox(box, height=12, width=61, exportselection=False)
        scroll = ttk.Scrollbar(box, command=self.scan_listbox.yview)
        self.scan_listbox.configure(yscrollcommand=scroll.set)
        self.scan_listbox.pack(side=tk.LEFT, fill=tk.BOTH, padx=(6, 0), pady=4)
        scroll.pack(side=tk.LEFT, fill=tk.Y, pady=4)
        buttons = ttk.Frame(box)
        buttons.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=4)
        for text, command in (
            ("원 시퀀스 전체 실행", lambda: self.start(0, scan_based=True)),
            ("선택 단계부터 실행", lambda: self.start(self._selected(self.scan_listbox), scan_based=True)),
            ("선택 단계만 실행", lambda: self.start(self._selected(self.scan_listbox), only=True, scan_based=True)),
            ("스캔 이동 승인 (RUN)", self.confirm_scan),
            ("시퀀스 중단", self.stop_scan_sequence),
        ):
            ttk.Button(buttons, text=text, command=command).pack(fill=tk.X, pady=1)
        ttk.Checkbutton(buttons, text="스캔 이동 자동 승인", variable=self.auto_scan_approval).pack(anchor=tk.W)
        ttk.Checkbutton(buttons, text="FAKE ARC (모의)", variable=self.host.fake_arc_enabled,
                        command=self.host.fake_arc_changed).pack(anchor=tk.W)
        ttk.Label(box, textvariable=self.status, wraplength=450, justify=tk.LEFT).pack(side=tk.LEFT, padx=6)
        self._fill_list()

    # ------------------------------------------------------------------ view
    def _fill_list(self, current=None):
        development = getattr(getattr(self.host, "hbeam_sensing_panel", None), "development", None)
        busy = self.active or getattr(development, "sequence_panel", None) is self
        for check in (self.corrected_check, self.hongik_check, getattr(self, "double_speed_check", None)):
            if check is None:
                continue
            check.configure(state=tk.DISABLED if busy else tk.NORMAL)
        for box, sensed in ((self.listbox, False), (self.scan_listbox, True)):
            if box is None:
                continue
            selection = box.curselection()
            top, _bottom = box.yview()
            box.delete(0, tk.END)
            for i, stage in enumerate(hs.STAGES):
                mark = "▶" if i == current else ("✓" if i in self.done else " ")
                label = self._stage_text(i, sensed)
                if not sensed and self._hongik_scan() and stage.kind == "scan":
                    task = "P1 홈 스캔 · 목표 계산" if hs.scan_pass(i) == 1 else "P2 재스캔 기록"
                    label = f"{stage.position} {task}"
                box.insert(tk.END, f"{mark} {i + 1:2d}. {label}")
            if selection:
                box.selection_set(selection[0])
            if current is not None:
                box.see(current)
            else:
                box.yview_moveto(top)

    @staticmethod
    def _stage_text(index, sensed):
        stage = hs.STAGES[index]
        if sensed and stage.kind == "scan":
            return f"{stage.position} P{hs.scan_pass(index)} 왕복 스캔 + 목표 계산"
        return stage.text

    def _selected(self, box=None):
        chosen = (self.listbox if box is None else box).curselection()
        return int(chosen[0]) if chosen else None

    def _say(self, text, error=False):
        self.status.set(text)
        (self.host.error if error else self.host.log)(f"H-BEAM SEQUENCE · {text}")

    # ------------------------------------------------------------------ control
    def _blocked(self):
        host = self.host
        sensing = getattr(host, "hbeam_sensing_panel", None)
        if (host.sequence_running or self._move_busy or (sensing is not None
                and (sensing.command is not None or getattr(sensing, "posture_busy", False)
                     or getattr(getattr(sensing, "development", None), "active", False)))):
            return "진행 중인 시퀀스 / 이동 / H형강 단계가 끝난 뒤 시작하세요"
        if not host.execution_allowed or not host.robot_connected.get("right", False):
            return "로봇 실행 불가 (오른팔 연결 / 실행 허용 확인)"
        if host.keyboard_jog_enabled.get() or host.keyboard_velocity_arm is not None or host.keyboard_velocity_switching:
            return "키보드 티칭을 먼저 끄세요"
        return None

    def start(self, first, only=False, *, scan_based=False):
        if self.active:
            self._say("이미 진행 중", error=True)
            return
        if first is None:
            self._say("목록에서 단계를 선택하세요", error=True)
            return
        keyboard_off = getattr(self.host, "_keyboard_off_then", None)
        if keyboard_off is not None and keyboard_off(lambda: self.start(first, only, scan_based=scan_based), "H형강 시퀀스 시작"):
            return
        blocked = self._blocked()
        if blocked:
            self._say(f"시작 불가: {blocked}", error=True)
            return
        if not scan_based and self._hongik_scan():
            try:
                development = getattr(self._sensing(), "development", None)
                if development is None:
                    raise RuntimeError("홍익 H형강 센싱 개발 경로를 열 수 없습니다.")
                development.start(first, only=only, sequence_panel=self)
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
                self._say(str(error), error=True)
            return
        last = first if only else len(hs.STAGES) - 1
        chosen = hs.STAGES[first:last + 1]
        use_saved = not scan_based and self.use_corrected_targets.get()
        has_scan = any(stage.kind == "scan" for stage in chosen)
        saved = None
        try:
            if scan_based:
                self.scan_session = self._sensing().files.session.resolve()
                self._check_scan_stages(first, last)
            elif use_saved:
                saved = {(stage.position, stage.k): scan_weld.load_saved_targets(stage.position, stage.k)
                         for stage in chosen if stage.kind == "weld"}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            self._say(str(error), error=True)
            return
        arc = any(stage.kind == "weld" for stage in chosen)
        fake = getattr(self.host, "fake_arc_enabled", None)
        double = bool(getattr(self, "double_speed", None) is not None and self.double_speed.get())
        if double and not (fake is not None and fake.get()):
            self._say("시작 불가: 2배속은 FAKE ARC 모션 테스트 전용입니다 (Sequence Builder의 Fake ARC를 켜거나 2배속 해제)",
                      error=True)
            return
        arc_text = ("FAKE ARC: 아크 없이 용접 동작만 (Sequence Builder의 Fake ARC 체크됨)" if fake is not None and fake.get()
                    else "실용접 ARC (아크 없이 하려면 Sequence Builder의 'Fake ARC' 체크)")
        text = "\n".join(f"{i + 1}. {self._stage_text(i, scan_based)}" for i in range(first, last + 1))
        weld_targets = ("스캔·터치 보정값" if scan_based else
                        "Apply P1·P2에 저장된 보정 목표" if use_saved else "원래 P1·P2 교시값")
        if scan_based and not has_scan:
            weld_targets = f"저장된 {weld_targets}"
        weld_text = f"용접 목표는 {weld_targets}을 사용합니다.\n" if arc else ""
        scan_text = ""
        if has_scan:
            if scan_based or self._hongik_scan():
                approval = ("스캔 이동은 자동 승인됩니다 (RUN 대기 없음)." if self._auto_scan()
                            else "스캔 이동은 '스캔 이동 승인'으로 승인합니다.")
                scan_text = f"홍익 서버로 패스마다 왕복 스캔합니다. {approval}\n"
            else:
                scan_text = "교시한 시작점부터 끝점까지 레이저로 스캔해 저장합니다.\n"
        if not messagebox.askyesno(
                "H형강 시퀀스", f"다음 단계를 순서대로 실행합니다 (로봇 이동"
                + (f", {arc_text}" if arc else "") + "):\n\n" + text +
                "\n\n" + weld_text + scan_text
                + ("2배속: 이동·용접 진행 속도 2배 (터치 탐색·레이저 스캔 속도는 그대로).\n" if double else "")
                + "각 Execute 확인창은 뜨지 않습니다.\n시작할까요?",
                parent=self.host.root):
            return
        self.plan = hs.plan(first, last)
        self.index = 0
        self._cut_from_start = None
        self.scan_based = scan_based
        self._saved_targets = saved
        self.motion_owner = object() if scan_based or use_saved else None
        self._fresh_scans = {}
        self._active_target = None
        self._built_steps = ()
        self._confirmed_fake_arc = bool(fake.get()) if fake is not None else False
        self._speed_factor = hs.FAKE_ARC_SPEED_FACTOR if double else 1.0
        self.done = set(range(first)) if not only else set()
        self.active = True
        # a STOP pressed before this confirmed start must not end the new run (as the multipass auto run)
        self.host.sequence_stop_requested = False
        if self.motion_owner is not None:
            self.host.lock_hbeam_navigation(True)
            self.host._refresh_keyboard_fast_context()
        self._run_action()

    def _scan_files(self, position):
        return HBeamFiles(self.scan_session, JOINT_IDS[position])

    def _check_scan_stages(self, first, last):
        required = set()
        sensing = self._sensing()
        if reason := sensing._live_blocker("auto-weld"):
            raise RuntimeError(reason)
        if sensing.arrival is not None:
            raise ValueError("기존 H형강 접근에서 복귀한 뒤 스캔 시퀀스를 시작하세요.")
        for index in range(first, last + 1):
            stage = hs.STAGES[index]
            if stage.kind == "scan":
                number = hs.scan_pass(index)
                files = self._scan_files(stage.position)
                require_p1 = number == 2 and (stage.position, 1) not in required
                scan_weld.check_scan_inputs(files, number, require_saved_p1=require_p1)
                if not files.reference.is_file() or not files.placement_matches_teach(sensing.site_placement):
                    raise ValueError(f"{stage.position} 레이저 교시와 배치 계산을 먼저 완료하세요.")
                required.add((stage.position, number))
            elif stage.kind == "weld" and (stage.position, stage.k) not in required:
                scan_weld.load_targets(self._scan_files(stage.position), stage.k, for_weld=True)

    def stop_scan_sequence(self):
        if self.active and self.scan_based:
            self.host.stop_sequence()
            self.abort("운전자 중단")

    def abort(self, why):
        development = getattr(getattr(self.host, "hbeam_sensing_panel", None), "development", None)
        if getattr(development, "sequence_panel", None) is self:
            development.stop()
            return
        if not self.active:
            return
        self.active = False
        owned_motion = self.motion_owner is not None
        self.motion_owner = None
        if self._after_id is not None:
            try:
                self.widget.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        sensing = getattr(self.host, "hbeam_sensing_panel", None)
        if sensing is not None and self._command is not None and sensing.command is self._command:
            sensing.cancel()
        stage = hs.STAGES[self.plan[self.index][0]] if self.index < len(self.plan) else None
        self._fill_list()
        where = f"{self.plan[self.index][0] + 1}. {stage.text}" if stage else ""
        self._say(f"중단 · {where} · {why} · 선택 단계부터 다시 시작 가능 (로봇이 움직이면 STOP NOW)", error=True)
        if owned_motion:
            if sensing is None or sensing.command is None or sensing.step not in LIVE_STEPS:
                self.host.lock_hbeam_navigation(False)
            self.host._refresh_keyboard_fast_context()

    def _hongik_scan(self):
        """Use the Hongik scan-based development programme when enabled."""
        var = getattr(self, "use_hongik_scan", None)
        return SCAN_WITH_HONGIK if var is None else bool(var.get())

    def _auto_scan(self):
        var = getattr(self, "auto_scan_approval", None)
        return True if var is None else bool(var.get())

    def confirm_scan(self):
        sensing = getattr(self.host, "hbeam_sensing_panel", None)
        development = getattr(sensing, "development", None)
        if getattr(development, "sequence_panel", None) is self:
            development.confirm_scan()
            return
        if sensing is None or sensing.command is None or sensing.confirmation is None:
            self._say("승인할 스캔 이동이 없습니다", error=True)
            return
        sensing._confirm()

    # ------------------------------------------------------------------ runner
    def _run_action(self):
        if self._interrupted():
            return
        i, action = self.plan[self.index]
        stage = hs.STAGES[i]
        self._fill_list(current=i)
        self._started = time.monotonic()
        self._say(f"{i + 1}. {self._stage_text(i, getattr(self, 'scan_based', False))} · {action}")
        try:
            getattr(self, f"_do_{action}")(stage)
        except Exception as error:
            self.abort(str(error))

    def _next(self):
        i, _action = self.plan[self.index]
        self.index += 1
        if self.index >= len(self.plan) or self.plan[self.index][0] != i:
            self.done.add(i)
        if self.index >= len(self.plan):
            self.active = False
            owned_motion = self.motion_owner is not None
            self.motion_owner = None
            self._fill_list()
            self._say(f"시퀀스 완료 · {i + 1}. {hs.STAGES[i].text}까지")
            if owned_motion:
                self.host.lock_hbeam_navigation(False)
                self.host._refresh_keyboard_fast_context()
            return
        self._run_action()

    def _interrupted(self):
        if getattr(self.host, "sequence_stop_requested", False):
            self.abort("STOP 요청 감지")
            return True
        return False

    def _poll(self, check):
        self._after_id = self.widget.after(POLL_MS, lambda: self._tick(check))

    def _tick(self, check):
        self._after_id = None
        if not self.active or self._interrupted():
            return
        try:
            finished = check()
        except Exception as error:
            self.abort(str(error))
            return
        if finished:
            self._next()
        elif self.active:
            self._poll(check)

    # ------------------------------------------------------------------ actions
    def _do_select(self, stage):
        self._select_task(stage.position)
        self._next()

    def _select_task(self, position, *, keep_view=False):
        """The Welding task of the stage, as clicking its TASK tab does (no motion)."""
        host = self.host
        if host.welding_position == position:
            return
        host.welding_tasks.switch(position)
        tab = next(tab for tab, value in host._welding_task_tabs.items() if value == position)
        if not keep_view and self.motion_owner is None:
            host.task_notebook.select(tab)
        if hasattr(host, "weld_3g_enabled"):
            host.weld_3g_enabled.set(position == "3G")
        page = host._welding_task_pages[position]
        if str(host._welding_controls.pack_info().get("in")) != str(page):
            host._welding_controls.pack_forget()
            host._welding_controls.pack(in_=page, fill=tk.BOTH, expand=True)
        host.welding_task_title.set(f"Welding task · {position}")
        host.welding_task_storage.set(f"Active task: {position} · feedback: {host._weld_feedback_directory()}")

    def _do_apply(self, stage):
        opts = {"use_saved_targets": False}
        if getattr(self, "scan_based", False):
            files = self._scan_files(stage.position)
            capture = self._fresh_scans.get((stage.position, stage.k))
            path, target = scan_weld.load_targets(files, stage.k, capture=capture, for_weld=True)
            self._active_target = (path, target)
            opts = {"corrected_poses": {"source": path, "states": target["states"], "scan_weld": True}}
        elif self._saved_targets is not None:
            path, target = self._saved_targets[(stage.position, stage.k)]
            self._active_target = (path, target)
            opts = {"corrected_poses": {"source": path, "states": target["states"], "scan_weld": True,
                                        "capture_source": "hbeam_saved_target"}}
        if not self.host.hbeam_params_panels[stage.position].apply_pass(stage.k, **opts):
            raise RuntimeError(f"H-BEAM {stage.position} P{stage.k} 적용 실패 (로그 확인)")

        def check():
            if tcp_ik_ready(self.host):
                return True
            if time.monotonic() - self._started > IK_TIMEOUT_S:
                raise RuntimeError("자세 관절 계산 시간 초과")
            return False
        self._poll(check)

    def _do_build(self, stage):
        host = self.host
        if not bool(host.scan_cycle_traverse_enabled.get()):
            raise RuntimeError("Traverse (START touch)가 꺼져 있음")
        if self.motion_owner is not None:
            target = self._active_target[1]
            self._built_steps = host.build_sensed_weld_sequence(
                teaching_poses=host.taught_robot_poses, append=False, force_unsensed=True,
                hbeam_normal=target["normal_world"],
            ) or ()
            if self._built_steps:
                self._built_steps = scan_weld.configure_weld_entry(self._built_steps, target)
            rows = self._built_steps
            if rows:
                rows[0]["keep_moveit_collision_checking"] = True
        else:
            host.sequence_steps = []
            host.build_sensed_weld_sequence()
            rows = host.sequence_steps
        if not any(row.get("type") == "digital_weld" for row in rows):
            raise RuntimeError("Build Weld Scenario 실패 (로그 확인)")
        self._apply_speed()
        self._next()

    def _do_build_cut(self, stage):
        owned_motion = self.motion_owner is not None
        if not owned_motion:
            self.host.sequence_steps = []
        # the H-beam cell's own cleaner teaching (H-BEAM PARAMS > H-beam Cleaner), else the welding position's
        options = {"append": False} if owned_motion else {}
        cut_steps = self.host.build_torch_clean_sequence(cut_only=True,
                            panel=getattr(self.host, "hbeam_cleaner_panel", None), **options)
        if not cut_steps:
            raise RuntimeError("와이어 컷 빌드 실패")
        if owned_motion:
            self._built_steps = cut_steps
        cut = getattr(self, "_cut_from_start", None)
        if cut is not None and cut == self.plan[self.index][0]:
            self._cut_from_start = None
            if owned_motion:
                self._built_steps = hs.without_cut_lead_in(self._built_steps)
            else:
                self.host.sequence_steps = hs.without_cut_lead_in(self.host.sequence_steps)
                refresh = getattr(self.host, "refresh_sequence_table", None)
                if refresh is not None:
                    refresh(select_last=True)
            self._say("와이어 컷 · 로봇이 이미 '01. start'에 있음 → 컷 동작부터")
        self._apply_speed()
        self._next()

    def _factor(self):
        return float(getattr(self, "_speed_factor", 1.0) or 1.0)

    def _scale(self):
        """The GUI velocity scale for this run's joint moves (2배속 FAKE ARC test: x2, at most 50 % - the wrist lag)."""
        scale = min(1.0, float(self.host.velocity_percent.get()) / 100.0)
        return hs.faster_joint_scale(scale, self._factor()) if self._factor() > 1.0 else scale

    def _apply_speed(self):
        """2배속 (FAKE ARC only): the rows just built, faster (application.hbeam_sequence.faster_rows)."""
        factor = self._factor()
        if factor <= 1.0:
            return
        if not bool(self.host.fake_arc_enabled.get()):
            raise RuntimeError("2배속은 FAKE ARC 전용 · FAKE ARC가 꺼져 있음")
        if self.motion_owner is not None:
            self._built_steps = hs.faster_rows(self._built_steps, factor)
        else:
            self.host.sequence_steps = hs.faster_rows(self.host.sequence_steps, factor)
            refresh = getattr(self.host, "refresh_sequence_table", None)
            if refresh is not None:
                refresh(select_last=True)

    def _do_execute(self, stage):
        host = self.host
        if self._factor() > 1.0 and not bool(host.fake_arc_enabled.get()):
            raise RuntimeError("2배속은 FAKE ARC 전용 · 실행 전 FAKE ARC가 꺼짐")
        host.sequence_model.status = PENDING
        if self.motion_owner is not None:
            if self._confirmed_fake_arc != bool(host.fake_arc_enabled.get()):
                raise RuntimeError("시퀀스 확인 이후 FAKE ARC 설정이 변경되었습니다.")
            if self.scan_based and stage.kind == "weld":
                files = self._scan_files(stage.position)
                capture = self._fresh_scans.get((stage.position, stage.k))
                if scan_weld.load_targets(files, stage.k, capture=capture, for_weld=True) != self._active_target:
                    raise RuntimeError("IK 계산 중 스캔 목표가 변경되었습니다.")
            with hbeam_motion_scope(self.motion_owner):
                started = host.run_sequence(True, True, steps_override=self._built_steps, confirmed=True)
            if not started:
                raise RuntimeError("Execute 시작 실패 · preflight 로그를 확인하세요.")
        else:
            host.run_sequence(True, True, confirmed=True)

        def check():
            if host.sequence_running:
                return False
            status = host.sequence_model.status
            if status == PENDING:
                if time.monotonic() - self._started > EXECUTE_START_S:
                    raise RuntimeError("Execute가 시작되지 않음 (로그의 preflight 확인)")
                return False
            if status != "complete":
                raise RuntimeError(f"시퀀스 실패: {status}")
            return True
        self._poll(check)

    def _do_move(self, stage):
        self._run_motions()

    def _do_init(self, stage):
        self._run_motions()

    def _motion_step(self, stage, robot_q=None):
        """The joint move row of a to_ref / init stage."""
        from construct_robot.application.hbeam_sense_poses import reference_move_step
        host = self.host
        scale = self._scale()
        if stage.kind == "init":
            return hs.init_move_step((getattr(host, "taught_robot_poses", None) or {}).get("robot_start"), scale,
                                     robot_q)
        return reference_move_step(stage.position, scale)

    def _robot_q(self):
        arm_q = getattr(self.host, "_measured_arm_q", None)
        return arm_q({"states": {"init": {"group": "right_manipulator"}}}) if arm_q is not None else None

    def _cleaner_start_step(self):
        """The H-beam cleaner's '01. start' row (the first row the wire cut moves to after the 1G reference)."""
        panel = getattr(self.host, "hbeam_cleaner_panel", None)
        if panel is None:
            return None
        steps = panel.build_sequence_steps(cut_only=True)
        return next((dict(step) for step in steps if step.get("type") == "named_pose"
                     and step.get("pose_label") == "Cleaner start"), None)

    def _run_motions(self):
        """This motion and the ones right after it (plus the cleaner start when a cut follows) as one move."""
        group = hs.motion_run(self.plan, self.index, getattr(self.host, "welding_position", None))
        stages = [hs.STAGES[self.plan[j][0]] for j in group if self.plan[j][1] != "select"]
        steps = [self._motion_step(stages[0], self._robot_q())]
        for stage in stages[1:]:        # an Initial pose later in the run: the wrist branch nearest the posture before
            before = steps[-1]
            steps.append(self._motion_step(stage, dict(zip(before["joint_names"], before["positions"]))))
        cut = hs.cut_after(self.plan, group[-1] + 1)
        if cut is not None:
            start = self._cleaner_start_step()
            if start is not None:
                steps.append(start)
                self._cut_from_start = cut
        labels = " → ".join([stage.text for stage in stages] + (["클리너 '01. start'"] if cut is not None
                                                                and self._cut_from_start == cut else []))
        self._move_to(steps, labels, skip=len(group) - 1)

    def _move_to(self, steps, label, skip=0):
        """Joint moves in a worker: two or more postures as one blended move (node.run_blended_joint_path), else /
        when that is not possible one by one. skip: plan entries this run also completes (after the current)."""
        host = self.host
        steps = [steps] if isinstance(steps, dict) else list(steps)
        result = {}
        self._move_busy = True
        post = getattr(host, "post", None)

        def note(text):
            if post is not None:
                post(host.log, f"H-BEAM SEQUENCE · {text}")

        def worker():
            try:
                if getattr(host, "sequence_stop_requested", False):
                    result["ok"], result["text"] = False, "이동 전 STOP"
                    return
                blend = getattr(host.node, "run_blended_joint_path", None)
                if len(steps) > 1 and blend is not None:
                    ok, text = blend(steps[0]["planning_group"], steps[0]["joint_names"],
                                     [step["positions"] for step in steps], steps[0]["velocity_scale"], label)
                    if ok is not None:
                        result["ok"], result["text"] = ok, text
                        return
                    note(f"연속 이동 불가 ({text}) → 자세마다 멈추며 이동")
                for step in steps:
                    if getattr(host, "sequence_stop_requested", False):
                        result["ok"], result["text"] = False, "이동 중 STOP"
                        return
                    ok, text = host.node.run_sequence_named_pose(step, True)
                    if not ok:
                        result["ok"], result["text"] = False, f"{step.get('pose_label')}: {text}"
                        return
                result["ok"], result["text"] = True, text
            except Exception as error:
                result["ok"], result["text"] = False, str(error)
            finally:
                self._move_busy = False
        with hbeam_motion_scope(self.motion_owner):
            threading.Thread(target=copy_context().run, args=(worker,), daemon=True).start()

        def check():
            if "ok" not in result:
                return False
            if not result["ok"]:
                self._cut_from_start = None
                raise RuntimeError(f"{label} 실패: {result['text']}")
            self._complete(skip)
            return True
        self._poll(check)

    def _complete(self, count):
        """Mark `count` plan entries after the current one done (one motion covered them); _next does the last."""
        for _ in range(count):
            self.done.add(self.plan[self.index][0])
            self.index += 1

    def _sensing(self):
        sensing = getattr(self.host, "hbeam_sensing_panel", None)
        if sensing is None or self.host.hbeam_mode == "off":
            raise RuntimeError("H형강 센싱(hongik_v5 + 홍익 센싱 설정)이 없음")
        if sensing.command is not None:
            raise RuntimeError("H형강 센싱 탭에서 다른 단계가 진행 중")
        return sensing

    def _skip_failed_scan(self, text):
        """Operator 2026-11-24 "에러 나와도 그냥 진행": a scan / end estimate that fails does not end the run (the
        sequence welds at the taught places; the scan does not correct them). STOP still ends it."""
        self._say(f"{text} → 무시하고 다음 단계 진행 (스캔은 용접 위치를 보정하지 않음)", error=True)

    def _wait_sensing(self, sensing, label, waiting_text):
        command = self._command = sensing.command
        if command is None:
            if getattr(self, "scan_based", False):
                raise RuntimeError(f"{label} 시작 안 됨 · {sensing.status.get()}")
            self._skip_failed_scan(f"{label} 시작 안 됨: {sensing.status.get()}")
            self._next()
            return

        def check():
            if sensing.command is command:
                if time.monotonic() - self._started > SCAN_TIMEOUT_S:
                    raise RuntimeError(f"{label} 시간 초과")
                if sensing.confirmation is not None and self._auto_scan():
                    self._say(f"{label} · 스캔 이동 자동 승인 · {sensing.status.get()}")
                    sensing._confirm()          # same as 스캔 이동 승인 (RUN); a server not ready yet is retried
                pending = sensing.confirmation is not None
                self.status.set(f"{label} · {'이동 승인 대기 → 스캔 이동 승인 (RUN)' if pending else waiting_text} · "
                                f"{sensing.status.get()}")
                return False
            finished = getattr(sensing, "last_finished", None) or {}
            self._command = None
            if finished.get("command") is command and finished.get("stopped"):
                raise RuntimeError(f"{label} 중지 · {sensing.status.get()}")
            if finished.get("command") is not command or finished.get("rc") != 0:
                if getattr(self, "scan_based", False):
                    raise RuntimeError(f"{label} 실패 · {sensing.status.get()}")
                self._skip_failed_scan(f"{label} 실패 (코드 {finished.get('rc')}) · {sensing.status.get()}")
            return True
        self._poll(check)

    def _end_sensor(self, position):
        """The KIRO recorder's sensor settings (1. CONNECTION; 3G: its own hand-eye file, as the 3G specimen scans)."""
        sensing = getattr(self.host, "precision_sensing_test_panel", None)
        if sensing is None:
            raise RuntimeError("스캐너 연결 설정(1. CONNECTION)이 없음")
        sensor = sensing._sensor()
        if position == "3G":
            from construct_robot.io.scan_calib import kiro_calib_path_3g
            sensor["calib_file"] = str(kiro_calib_path_3g())
        return sensor

    def _end_capture_scan(self, stage):
        """Taught scan start posture, then the recorded sweep to the taught scan end (ROBOT MOVES). A failure is skipped like
        the Hongik scan's (the scan does not correct the welds); STOP ends the run."""
        from construct_robot.application import hbeam_end_capture as ec
        from construct_robot.nodes.scan_record_process import RecordSession
        host, node = self.host, self.host.node
        self._end_capture = None
        try:
            sensor = self._end_sensor(stage.position)
            hongik = getattr(node, "precision_sensing_test", None)
            panel = getattr(host, "hbeam_sensing_panel", None)
            if (hongik is not None and hongik.busy) or (panel is not None and panel.command is not None):
                raise RuntimeError("홍익 스캔이 센서를 사용 중")
            live = getattr(node, "scanner_live", None)
            if live is not None and live.streaming:      # the sensor takes one client: the recorder needs it
                live.stop()
            scale = self._scale()          # the move to the scan start; the sweep keeps its own TCP speed
        except Exception as error:
            self._skip_failed_scan(f"{stage.position} 스캔 시작 안 됨: {error}")
            self._next()
            return
        result = {}
        self._move_busy = True
        post = getattr(host, "post", None)

        def say(text):
            if post is not None:
                post(host.log, f"H-BEAM SEQUENCE · {text}")

        def worker():
            try:
                with hbeam_motion_scope(self.motion_owner):
                    result["capture"] = ec.capture_ends(
                        node, stage.position, sensor, scale, RecordSession, say=say,
                        stop_requested=lambda: getattr(host, "sequence_stop_requested", False))
            except Exception as error:
                result["error"] = str(error)
            finally:
                self._move_busy = False
        threading.Thread(target=worker, daemon=True).start()

        def check():
            if "capture" not in result and "error" not in result:
                if time.monotonic() - self._started > SCAN_TIMEOUT_S:
                    raise RuntimeError(f"{stage.position} 스캔 시간 초과")
                self.status.set(f"{stage.position} 스캔 · 시작 → 끝 레이저 스캔 중 (ROBOT MOVES)")
                return False
            if "error" in result:
                if result["error"] == "STOP" or getattr(host, "sequence_stop_requested", False):
                    raise RuntimeError(f"{stage.position} 스캔 중지")
                self._skip_failed_scan(f"{stage.position} 스캔 실패 · {result['error']}")
                return True
            self._end_capture = result["capture"]
            self._say(f"{stage.position} 스캔 저장 · {self._end_capture['folder']}")
            return True
        self._poll(check)

    def _end_capture_estimate(self, stage):
        """Groove points of the capture just made, logged and saved (end_estimate.json) - not applied to any weld."""
        from construct_robot.application import hbeam_end_capture as ec
        capture = getattr(self, "_end_capture", None)
        if not capture or capture.get("position", stage.position) != stage.position:
            self._skip_failed_scan(f"{stage.position} 끝점 계산 생략: 방금 스캔한 데이터 없음")
            self._next()
            return
        try:
            _doc, text = ec.estimate_ends(stage.position, capture)
            self._say(text)
        except Exception as error:
            self._skip_failed_scan(f"{stage.position} 끝점 계산 실패 · {error}")
        self._end_capture = None
        self._next()

    def _do_scan(self, stage):
        scan_based = getattr(self, "scan_based", False)
        if not scan_based and not self._hongik_scan():
            self._end_capture_scan(stage)
            return
        sensing = self._sensing()
        sensing.joint.set(JOINT_LABELS[stage.position])
        sensing._change_scan_selection()
        self._captures_before = set(sensing.files.captures())
        if scan_based:
            number = hs.scan_pass(self.plan[self.index][0])
            files = self._scan_files(stage.position)
            if files.work.resolve() != sensing.files.work.resolve():
                raise RuntimeError("시퀀스 시작 이후 H형강 작업 폴더가 변경되었습니다.")
            scan_weld.invalidate_target(files, number)
        sensing._scan(True)
        self._wait_sensing(sensing, f"{stage.position} 스캔", "스캔 중")

    def _do_estimate(self, stage):
        if getattr(self, "scan_based", False):
            sensing = self._sensing()
            number = hs.scan_pass(self.plan[self.index][0])
            files = self._scan_files(stage.position)
            captures = files.captures()
            new = set(captures) - self._captures_before
            if len(new) != 1:
                raise RuntimeError("이번 패스의 새 왕복 스캔 파일을 하나로 확인할 수 없습니다.")
            capture = captures[new.pop()]
            self._fresh_scans[(stage.position, number)] = capture
            sensing._start("weld-estimate", "--session", files.session, "--joint", files.joint,
                           "--pass-index", number, "--result", capture)
            self._wait_sensing(sensing, f"{stage.position} P{number} 스캔 목표 계산", "계산 중")
            return
        if not self._hongik_scan():
            self._end_capture_estimate(stage)
            return
        sensing = self._sensing()
        if sensing.result is None or sensing.run_name.get() in getattr(self, "_captures_before", set()):
            self._skip_failed_scan(f"{stage.position} 끝점 계산 생략: 방금 스캔한 결과가 아님 (새 수집 없음)")
            self._next()
            return
        sensing._estimate()
        self._wait_sensing(sensing, f"{stage.position} 끝점 계산", "계산 중")
