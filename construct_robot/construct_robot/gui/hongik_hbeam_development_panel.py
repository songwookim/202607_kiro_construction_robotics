"""The sensing tab's independent copy of the production H-beam sequence."""

import json
from pathlib import Path
import threading
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_srvs.srv import SetBool
from visualization_msgs.msg import MarkerArray

from construct_robot.application import hbeam_sequence as sequence
from construct_robot.application import hbeam_sequence_trace as trace
from construct_robot.application import hongik_hbeam_development as scans
from construct_robot.application import hongik_hbeam_program as program
from construct_robot.application.hbeam_pass_arrival import NODES, POSITIONS, WAIT_NODES
from construct_robot.application.hbeam_scan_weld import _pose_from_transform, invalidate_target, reference_path
from construct_robot.application.hbeam_sensing import HBeamCommand, HBeamFiles, hbeam_motion_scope, read_report
from construct_robot.application.hbeam_weld_reference import source_record
from construct_robot.application.hongik_hbeam_runtime import HongikHBeamRuntime
from construct_robot.gui.status_bar import display_message
from construct_robot.nodes.hbeam_scan_result_viz import (
    DEVELOPMENT_COMPARISON_TOPIC, LIVE_TOPIC, SEQUENCE_TRACE_TOPIC, development_comparison_markers, live_tip_markers,
    root_approach_markers, sequence_trace_markers,
)
from construct_robot.nodes.robot_model import fetch_robot_description


class HongikHBeamDevelopmentPanel:
    def __init__(self, sensing, parent):
        self.sensing, self.gui = sensing, sensing.gui
        self.tools = Path(__file__).resolve().parents[3] / "tools"
        self.active = False
        self.motion_owner = None
        self.sequence_panel = None
        self.stopped = threading.Event()
        self.command = None
        self._scan_confirmation = None
        self._comparison_publisher = None
        self._trace_publisher = None
        self._live_publisher = None
        self._live_doc = None
        self.live_tip = tk.BooleanVar(parent, True)
        self._noncontact_now = False
        self._comparison_lock = threading.Lock()
        self._moving = False
        self.position = tk.StringVar(parent, "1G")
        self.number = tk.StringVar(parent, "1")
        self.status = tk.StringVar(parent)
        self.fake_arc = tk.BooleanVar(parent, True)
        self.use_rescan_correction = tk.BooleanVar(parent, False)
        self.controls = []
        box = ttk.LabelFrame(parent, text="14번 시퀀스 기반 H형강 센싱 개발", padding=6)
        box.pack(fill=tk.X)
        teach = ttk.Frame(box)
        teach.pack(fill=tk.X)
        for variable, values in ((self.position, ("1G", "3G")), (self.number, ("1", "2"))):
            choice = ttk.Combobox(teach, textvariable=variable, values=values, state="readonly", width=4)
            choice.pack(side=tk.LEFT, padx=2)
            self.controls.append((choice, "readonly"))
        self._button(teach, "기준 왕복 스캔 저장", self.capture_reference)
        self._button(teach, "스캔 경로 계획", self.plan_scan)
        self._button(teach, "1G P1 접근 계획", self.plan_root_approach)
        ttk.Button(teach, text="4패스 경로 RViz 표시", command=self.preview_plans).pack(side=tk.LEFT, padx=2, pady=1)
        ttk.Checkbutton(teach, text="RViz 실시간 와이어 끝 거리", variable=self.live_tip).pack(side=tk.LEFT, padx=4)
        ttk.Label(box, text=f"1G는 {scans.LANDMARK_LABELS['1G']}, 3G는 {scans.LANDMARK_LABELS['3G']} 양끝을 "
                            "P1 진행 방향으로 기록합니다. 1G P2는 P1 모서리 보정과 P2 교시·J를 사용합니다. "
                            "3G 두 토치 각도가 가까우면 P1 기록을 공유합니다.",
                  wraplength=920).pack(anchor=tk.W, pady=3)
        row = ttk.Frame(box)
        row.pack(fill=tk.X)
        for end, label in scans.LABEL.items():
            self._button(row, f"{label} WAIT 자세 이동", lambda end=end: self.teach_attitude(end))
            self._button(row, f"모서리 {label} 기록", lambda end=end: self.record(end))
        self._button(row, "선택 자세 모서리 2점 보정", self.fit)
        self._button(row, "기록된 터치 새 기준·와이어로 재보정", self.rebind)
        truth = ttk.Frame(box)
        truth.pack(fill=tk.X)
        for end, label in scans.LABEL.items():
            self._button(truth, f"현재 자세 = 용접 {label}점 정답", lambda end=end: self.record_truth(end))
        body = ttk.Frame(box)
        body.pack(fill=tk.X, pady=4)
        self.listbox = tk.Listbox(body, height=12, width=65, exportselection=False)
        scroll = ttk.Scrollbar(body, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=scroll.set)
        self.listbox.pack(side=tk.LEFT)
        scroll.pack(side=tk.LEFT, fill=tk.Y)
        buttons = ttk.Frame(body)
        buttons.pack(side=tk.LEFT, padx=8)
        for text, callback in (("전체 시퀀스 실행", lambda: self.start(0)),
                               ("선택 단계부터 실행", lambda: self.start(self.selected())),
                               ("선택 단계만 실행", lambda: self.start(self.selected(), only=True))):
            self._button(buttons, text, callback, side=tk.TOP)
        ttk.Button(buttons, text="시퀀스 중지", command=self.stop).pack(fill=tk.X)
        check = ttk.Checkbutton(buttons, text="FAKE ARC", variable=self.fake_arc)
        check.pack(anchor=tk.W)
        self.controls.append((check, tk.NORMAL))
        correction = ttk.Checkbutton(buttons, text="재스캔 보정 사용", variable=self.use_rescan_correction,
                                     command=self._fill_stages)
        correction.pack(anchor=tk.W)
        self.controls.append((correction, tk.NORMAL))
        ttk.Label(box, textvariable=self.status, wraplength=980, justify=tk.LEFT).pack(anchor=tk.W)
        try:
            self.stages = tuple(sequence.Stage(*row) for row in program.load_program()["stages"])
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.stages = ()
            self.status.set(str(error))
        self._fill_stages()

    def _stage_label(self, index, skip_rescan_correction):
        stage = self.stages[index]
        if stage.kind != "scan":
            return stage.text
        if sequence.scan_pass(index, self.stages) == 1:
            return f"{stage.position} P1 용접 전 스캔"
        action = "재스캔 기록 · P1 스캔으로 P2 계산" if skip_rescan_correction else "P1 후 재스캔 · P2 보정"
        return f"{stage.position} {action}"

    def _fill_stages(self):
        selected = self.selected()
        top, _ = self.listbox.yview()
        skip_rescan_correction = not self.use_rescan_correction.get()
        self.listbox.delete(0, tk.END)
        for index in range(len(self.stages)):
            self.listbox.insert(tk.END, f"{index + 1:2d}. {self._stage_label(index, skip_rescan_correction)}")
        if selected is not None:
            self.listbox.selection_set(selected)
        self.listbox.yview_moveto(top)

    def _button(self, parent, text, command, side=tk.LEFT):
        widget = ttk.Button(parent, text=text, command=command)
        widget.pack(side=side, padx=2, pady=1, fill=tk.X)
        self.controls.append((widget, tk.NORMAL))

    def _files(self, position):
        return HBeamFiles(scans.SESSION, program.JOINTS[position])

    def attach(self):
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._comparison_publisher = self.gui.node.create_publisher(MarkerArray, DEVELOPMENT_COMPARISON_TOPIC, qos)
        self._trace_publisher = self.gui.node.create_publisher(MarkerArray, SEQUENCE_TRACE_TOPIC, qos)
        self._live_publisher = self.gui.node.create_publisher(MarkerArray, LIVE_TOPIC, 1)
        self.gui.root.after(1000, self._live_tick)
        threading.Thread(target=self._publish_comparison, daemon=True).start()
        threading.Thread(target=self._initial_trace, args=(self._preview_noncontact(),), daemon=True).start()

    def _initial_trace(self, noncontact):
        """Passes with a target but no trace entry yet (older runs) get their scan layer, then all are shown."""
        try:
            setup = program.load_program()
            wire = np.asarray(setup["wire_tcp_m"])
            for position in program.JOINTS:
                for number in (1, 2):
                    if trace.scan_entry(scans.SESSION, position, number) is None:
                        try:
                            layer = trace.scan_layer(self._files(position), setup, number, wire)
                        except (OSError, ValueError, KeyError, TypeError):
                            continue
                        trace.record_scan(scans.SESSION, position, number, layer)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 시퀀스 추적 준비 실패 · {error}")
        self._publish_plans(noncontact)

    def _preview_noncontact(self):
        return bool(self.fake_arc.get()) and not self.gui.hicomm_connected

    def preview_plans(self):
        """Button: every pass's WAITs and approach / exit as the weld stage would build them (no motion)."""
        noncontact = self._preview_noncontact()
        threading.Thread(target=self._publish_plans, args=(noncontact,), daemon=True).start()

    def _plan_for(self, position, number, setup, wire, noncontact, robot):
        """One pass's plan layer: the built rows, else (refused) the target's states with the reason, else the
        taught states."""
        files = self._files(position)
        obstacles = None
        try:
            approach = None
            if position == "1G" and number == 1:
                path, _ = scans.load_target(files, setup, 1, wire)
                approach = scans.load_root_approach(path, robot(), noncontact=noncontact)
                if any("blocked_at" in row or row.get("accepted_contacts") for row in approach["routes"].values()):
                    obstacles = [point for edges in approach.get("obstacles", {}).values() for point in edges]
            _path, target, rows = scans.pass_rows(files, setup, number, wire, noncontact=noncontact,
                                                  root_approach=approach)
            return trace.plan_layer(rows, target["states"], wire, obstacles=obstacles)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            reason = str(error)
        try:
            _path, target = scans.load_target(files, setup, number, wire)
            if not (position == "1G" and number == 1):
                target = scans.plan_scanned_waits(files, target, wire)
            return trace.plan_layer(None, target["states"], wire, source="target states", error=reason,
                                    obstacles=obstacles)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            return trace.plan_layer(None, scans._config(files, setup, number)["states"], wire,
                                    source="taught states", error=reason)

    def _publish_plans(self, noncontact):
        robot_xml = []

        def robot():
            if not robot_xml:
                robot_xml.append(fetch_robot_description(self.gui.node))
            return robot_xml[0]

        try:
            setup = program.load_program()
            wire = np.asarray(setup["wire_tcp_m"])
            doc = None
            notes = []
            for position in program.JOINTS:
                for number in (1, 2):
                    layer = self._plan_for(position, number, setup, wire, noncontact, robot)
                    doc = trace.record_plan(scans.SESSION, position, number, layer)
                    if layer["error"]:
                        notes.append(f"{position} P{number} {layer['source']} · {layer['error']}")
            self._publish_trace(doc)
            self._message("RViz 4패스 경로 표시" + (" · " + " / ".join(notes) if notes else ""))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 4패스 경로 표시 실패 · {error}")

    def _trace_plan(self, files, number, target, rows):
        try:
            layer = trace.plan_layer(rows, target["states"], target["wire_tcp_m"])
            self._publish_trace(trace.record_plan(scans.SESSION, POSITIONS[files.joint], number, layer))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 경로 기록 실패 · {error}")

    LIVE_PERIOD_MS = 250

    def _live_tick(self):
        """RViz: the live wire tip and its across / up distances to the scanned groove (operator 2026-11-28: see at
        once where scan and wire disagree). Display only; a missing TF or trace just skips."""
        if getattr(self.gui, "_closing", False):
            return
        try:
            if self.live_tip.get() and self._live_publisher is not None and self._live_doc is not None:
                from rclpy.duration import Duration
                from rclpy.time import Time
                from construct_robot.application.tcp_calibration import stickout_tip_tcp_m
                from construct_robot.core.scan_reference import quat_matrix

                node = self.gui.node
                frame = node.tf_buffer.lookup_transform("World", "right_manipulator_ee_point", Time(),
                                                        timeout=Duration(seconds=0.))
                t, q = frame.transform.translation, frame.transform.rotation
                tip = (np.array((t.x, t.y, t.z)) + quat_matrix((q.x, q.y, q.z, q.w))
                       @ stickout_tip_tcp_m())          # the Connection tab wire (a small file, read per tick)
                self._live_publisher.publish(live_tip_markers(tip, self._live_doc, node.get_clock().now().to_msg()))
        except Exception:      # noqa: BLE001 - a display tick never stops the GUI
            pass
        self.gui.root.after(self.LIVE_PERIOD_MS, self._live_tick)

    def _publish_trace(self, doc=None):
        """RViz: the sequence's predicted groove / START-GOAL and the touched and travelled ones (display only)."""
        if self._trace_publisher is None:
            return
        try:
            doc = trace.load(scans.SESSION) if doc is None else doc
            self._live_doc = doc
            self._trace_publisher.publish(sequence_trace_markers(doc, self.gui.node.get_clock().now().to_msg()))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 시퀀스 추적 표시 실패 · {error}")

    def _trace_scan(self, files, setup, number, wire):
        """The pass's new scan target: its estimated / registered groove and predicted START-GOAL."""
        try:
            layer = trace.scan_layer(files, setup, number, wire)
            self._publish_trace(trace.record_scan(scans.SESSION, POSITIONS[files.joint], number, layer))
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 시퀀스 추적 기록 실패 (스캔) · {error}")
        self._publish_plans(self._noncontact_now)

    def _trace_weld(self, files, setup, number, wire, runtime, fake, result):
        """What the weld touched and travelled, also after a refused touch or STOP. A weld run without this
        session's scan stage first records the scan layer of the target it used."""
        try:
            position = POSITIONS[files.joint]
            scan = trace.scan_entry(scans.SESSION, position, number)
            current = trace.scan_layer(files, setup, number, wire)
            if scan is None or scan.get("capture") != current["capture"] or scan.get("predicted") != current["predicted"]:
                trace.record_scan(scans.SESSION, position, number, current)
            layer = trace.weld_layer(runtime.last_rows, list(runtime.actual_tcp), wire, current["predicted"],
                                     fake_arc=fake, result=result)
            doc = trace.record_weld(scans.SESSION, position, number, layer)
            self._publish_trace(doc)
            if summary := trace.touch_summary(doc, position, number):
                self._message(summary)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
            self._message(f"RViz 시퀀스 추적 기록 실패 (용접) · {error}")

    def _publish_comparison(self):
        if self._comparison_publisher is None:
            return
        with self._comparison_lock:
            try:
                setup = program.load_program()
                passes, sections, wire = scans.pose_comparison(setup)
                stamp = self.gui.node.get_clock().now().to_msg()
                markers = development_comparison_markers(passes, sections, wire, stamp)
                current = next((capture for position, number, _, states, capture in passes
                                if position == "1G" and number == 1 and states is not None), None)
                if current is not None:
                    path, _ = scans.load_target(self._files("1G"), setup, 1, wire)
                    approach = read_report(scans.root_approach_path(path))
                    if approach.get("target") == source_record(path):
                        markers.markers.extend(root_approach_markers(approach, wire, stamp))
                self._comparison_publisher.publish(markers)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
                self._message(f"RViz 자세 비교 갱신 실패 · {error}")

    def selected(self):
        rows = self.listbox.curselection()
        return int(rows[0]) if rows else None

    def _check_stop(self):
        if self.stopped.is_set():
            raise RuntimeError("운전자 중지")

    def _message(self, text):
        self.gui.post(self._set_status, text)
        self.gui.post(self.gui.log, f"홍익 H형강 개발 · {text}")

    def _set_status(self, text, sequence_panel=None):
        message = display_message(text)
        self.status.set(message)
        panel = sequence_panel if sequence_panel is not None else self.sequence_panel
        if panel is not None:
            panel.status.set(message)

    def _begin(self, work, *, move=False, sensor=False, sequence_panel=None):
        if self.active:
            return
        main = getattr(self.gui, "hbeam_sequence_panel", None)
        if (getattr(main, "active", False) or self.sensing.command is not None or self.sensing.posture_busy
                or self.sensing.arrival is not None):
            self._set_status("기존 용접·센싱 작업을 끝낸 뒤 시작하세요.", sequence_panel)
            return
        if reason := self.sensing._live_blocker("run" if sensor else "weld-record"):
            self._set_status(reason, sequence_panel)
            return
        if move:
            if not self.gui.execution_allowed:
                self._set_status("로봇 실행을 허용하고 다시 시도하세요.", sequence_panel)
                return
            if self.gui._keyboard_off_then(lambda: self._begin(work, move=move, sensor=sensor,
                                                               sequence_panel=sequence_panel), "홍익 H형강 개발"):
                return
        self.stopped.clear()
        self.active = True
        self._moving = move
        self.motion_owner = object()
        self.sequence_panel = sequence_panel
        self.gui.lock_hbeam_navigation(True)
        self.gui._refresh_keyboard_fast_context()
        for widget, _ in self.controls:
            widget.configure(state=tk.DISABLED)
        if sequence_panel is not None:
            sequence_panel._fill_list()

        def worker():
            failed = False
            try:
                with hbeam_motion_scope(self.motion_owner):
                    message = work()
                    self._check_stop()
            except Exception as error:
                message, failed = str(error), True
            self._publish_comparison()
            self.gui.post(self._finished, message, failed)

        threading.Thread(target=worker, daemon=True).start()

    def _finished(self, message, failed):
        self.active = False
        self._moving = False
        self.motion_owner = None
        self.gui.lock_hbeam_navigation(False)
        self.gui._refresh_keyboard_fast_context()
        for widget, state in self.controls:
            widget.configure(state=state)
        self._set_status(message)
        if self.sequence_panel is not None:
            panel, self.sequence_panel = self.sequence_panel, None
            panel._fill_list()
        (self.gui.error if failed else self.gui.log)(f"홍익 H형강 개발 · {message}")

    def stop(self):
        if not self.active:
            return
        self.stopped.set()
        if self.command is not None:
            self.command.cancel()
        self._set_status("개발 시퀀스 중지 중")
        if self._moving:
            self.gui.node.cancel_active_motion()
            client = self.gui.hicomm_client
            if client is not None:
                client.inhibit_outputs()

    def _line(self, command, line, confirm_scan):
        # Preserve the full scanner transcript without inserting each line
        # into Tk's log widget during feedback-sensitive scan planning.
        self.gui.node.get_logger().info(f"홍익 H형강 개발 · {line}")
        self.gui.post_latest("hongik_hbeam_command_status", self._command_status, command, display_message(line))
        if confirm_scan and line.startswith("CONFIRM "):
            self.gui.post(self._scan_prompt, command)

    def _command_status(self, command, message):
        if command is self.command:
            self._set_status(message)

    def _scan_prompt(self, command):
        if command is not self.command or self.stopped.is_set():
            return
        self._scan_confirmation = command
        if self.sequence_panel is None or self.sequence_panel._auto_scan():
            self.confirm_scan()
        else:
            self._set_status("RViz에서 스캔 경로 확인 후 스캔 이동 승인 (RUN)을 누르세요.")

    def confirm_scan(self):
        if self._scan_confirmation is None:
            self._set_status("승인 대기 중인 스캔이 없습니다.")
            return
        command, self._scan_confirmation = self._scan_confirmation, None
        self._confirm_scan(command)

    def _confirm_scan(self, command):
        if command is not self.command or self.stopped.is_set():
            return
        client = self.sensing.confirm_service

        def reject(error):
            self._message(f"스캔 이동 자동 승인 실패 · {error}")
            command.cancel()

        def confirmed(future):
            if command is not self.command or self.stopped.is_set():
                return
            try:
                response = future.result()
                if not response.success:
                    raise RuntimeError(response.message)
            except Exception as error:
                reject(error)
            else:
                self._message("스캔 이동 자동 승인")

        try:
            if not self.gui.execution_allowed:
                raise RuntimeError("로봇 실행 허용이 해제되었습니다.")
            if client is None or not client.service_is_ready():
                raise RuntimeError("홍익 스캔 서버 연결이 끊겼습니다.")
            client.call_async(SetBool.Request(data=True)).add_done_callback(confirmed)
        except Exception as error:
            reject(error)

    def _command(self, tool, args, *, confirm_scan=False):
        self._check_stop()
        command = HBeamCommand(tool)
        self.command = command
        capture_error = None

        def receive(line):
            nonlocal capture_error
            self._line(command, line, confirm_scan)
            if args[1] == "scan" and line.startswith("capture rc "):
                try:
                    report = json.loads(line.partition(": ")[2])
                except ValueError:
                    return
                if isinstance(report, dict) and isinstance(report.get("message"), str):
                    capture_error = report.get("message")

        try:
            self._check_stop()
            code = command.run(args, receive)
        finally:
            self.command = None
            self._scan_confirmation = None
        self._check_stop()
        if code:
            if capture_error:
                if ("bf_approach: move_group not answering (no /joint_states" in capture_error
                        and "before planning: nothing sent" in capture_error):
                    capture_error = "접근 계획에 새 관절 피드백(/joint_states)이 들어오지 않았습니다 · 이동 명령 미전송"
                raise RuntimeError(f"{args[0]} 스캔 실패 · {capture_error}")
            raise RuntimeError(f"{args[0]} {args[1]} 실패 (코드 {code}) · 개발 로그를 확인하세요.")

    def _capture(self, files, setup, prior=None, *, execute=True):
        placement, view = scans.scan_inputs(files, setup, prior)
        previous = set(files.captures())
        args = [files.joint, "scan", placement, view, "--mode", self.gui.hbeam_mode]
        if execute:
            args.append("--execute")
        self._command(self.tools / "hongik_hbeam_development", args, confirm_scan=execute)
        if execute:
            new = set(files.captures()) - previous
            if len(new) != 1:
                raise RuntimeError(f"{files.joint}의 이번 왕복 스캔을 하나로 확인할 수 없습니다.")
            return files.captures()[new.pop()]
        return None

    def _estimate(self, files, capture):
        self._command(self.tools / "hongik_hbeam_development", [files.joint, "estimate", capture])

    def capture_reference(self):
        position = self.position.get()
        if not messagebox.askyesno("기준 스캔 저장",
                                   f"{position} 용접 전 왕복 스캔을 수집하고 개발용 P1/P2 보정 기준을 새로 지정할까요?",
                                   parent=self.gui.root):
            return

        def work():
            setup, files = program.load_program(), self._files(position)
            capture = self._capture(files, setup)
            self._estimate(files, capture)
            scans.save_reference(files, capture)
            return f"{position} 개발 기준 스캔 저장 · {capture.parent.name}"

        self._begin(work, move=True, sensor=True)

    def plan_scan(self):
        position, number = self.position.get(), int(self.number.get())
        use_rescan_correction = self.use_rescan_correction.get()

        def work():
            setup, files = program.load_program(), self._files(position)
            if number == 2:
                _, prior = scans.root_baseline(files, setup, np.asarray(setup["wire_tcp_m"]),
                                              require_weld=use_rescan_correction)
            else:
                prior = scans.load_reference(files) if reference_path(files).exists() else None
            self._capture(files, setup, prior, execute=False)
            return f"{position} P{number} 스캔 경로 계획 완료"

        self._begin(work, sensor=True)

    def teach_attitude(self, end):
        position, number = self.position.get(), int(self.number.get())
        if not messagebox.askyesno("접촉 교시용 자세",
                                   f"{position} {scans.LABEL[end]} WAIT에서 보정에 쓸 토치 각도를 맞출까요?",
                                   parent=self.gui.root):
            return

        def work():
            setup, files = program.load_program(), self._files(position)
            wire = np.asarray(setup["wire_tcp_m"])
            calibration = scans.calibration_pass(files, setup, number, wire)
            record = setup["positions"][position]["passes"][str(calibration)]
            pass_end = scans.pass_ends_by_root(files, setup, calibration, wire)[end]
            states = record["states"]
            state = dict(states[WAIT_NODES[pass_end]], orientation_xyzw=states[NODES[pass_end]]["orientation_xyzw"])
            group, names, positions, pose = program.state_pose(state)
            row = dict(type="named_pose", pose_name="hongik_development_teaching", pose_label="접촉 교시용 WAIT",
                       planning_group=group, joint_names=names, positions=positions, tcp_pose=pose,
                       velocity_scale=record["velocity_percent"] / 100., use_joint_planning=True,
                       resolve_target_tcp_ik=True, touch_guard=True, continue_after_touch=False)
            self._move_one(row)
            landmark = scans.LANDMARK_LABELS[position]
            return f"{position} P{calibration} 자세 도착 · 조그로 {landmark} {scans.LABEL[end]}점에 와이어 끝을 맞추세요."

        self._begin(work, move=True)

    def record(self, end):
        position, number = self.position.get(), int(self.number.get())

        def work():
            setup, files = program.load_program(), self._files(position)
            wire = np.asarray(setup["wire_tcp_m"])
            calibration = scans.calibration_pass(files, setup, number, wire)
            names, q, pose, _ = self.gui.node.capture_measured_teaching_snapshot(
                "right_manipulator", f"hongik development {position} P{calibration} {end}")
            state = program.state_data("right_manipulator", names, q, pose)
            self._check_stop()
            scans.record_touch(files, setup, calibration, end, state, fetch_robot_description(self.gui.node), wire)
            return f"{position} P{calibration} 자세의 {scans.LANDMARK_LABELS[position]} {scans.LABEL[end]}점 저장"

        self._begin(work)

    def record_truth(self, end):
        """The arm stands at the real weld pose of the selected pass end: its wire tip corrects the scan targets."""
        position, number = self.position.get(), int(self.number.get())

        def work():
            setup, files = program.load_program(), self._files(position)
            wire = np.asarray(setup["wire_tcp_m"])
            names, q, pose, _ = self.gui.node.capture_measured_teaching_snapshot(
                "right_manipulator", f"hongik development {position} P{number} weld truth {end}")
            state = program.state_data("right_manipulator", names, q, pose)
            self._check_stop()
            bias, deltas = scans.record_weld_truth(files, setup, number, end, state, wire)
            ends = " / ".join(f"{scans.LABEL[name]} ({', '.join(f'{v:+.1f}' for v in delta)})"
                              for name, delta in deltas.items())
            return (f"{position} P{number} 용접 정답 저장 · 스캔 목표 대비 {ends} mm · 보정 "
                    f"({', '.join(f'{v * 1000:+.1f}' for v in bias)}) mm · 다음 P{number} 스캔 계산부터 적용")

        self._begin(work)

    def rebind(self):
        """After a new reference scan or a Connection-tab wire change: the recorded corner touches fitted again
        (valid while the specimen has not moved since the touches)."""
        position = self.position.get()
        if not messagebox.askyesno(
                "터치 재보정", f"{position} 모서리 터치 기록을 현재 기준 스캔과 Connection 탭 와이어 길이로 다시 "
                "보정합니다. 터치 이후 시편이 움직이지 않았을 때만 맞습니다. 진행할까요?", parent=self.gui.root):
            return

        def work():
            files = self._files(position)
            self._command(self.tools / "hongik_hbeam_development", [files.joint, "rebind"])
            return f"{position} 모서리 터치 재보정 완료"

        self._begin(work)

    def fit(self):
        position, number = self.position.get(), int(self.number.get())

        def work():
            setup, files = program.load_program(), self._files(position)
            self._command(self.tools / "hongik_hbeam_development", [files.joint, "fit", number])
            if scans.calibration_pass(files, setup, 2, np.asarray(setup["wire_tcp_m"])) == 1:
                return f"{position} P1·P2 공통 보정 저장"
            return f"{position} P{number} 전용 보정 저장"

        self._begin(work)

    def _move_one(self, row):
        self._check_stop()
        ok, detail = self.gui.node.run_sequence_named_pose(row, True)
        if not ok:
            raise RuntimeError(detail)

    def _prepare_root_approach(self, files, path, *, noncontact=False):
        options = ["--noncontact"] if noncontact else []
        self._command(self.tools / "hongik_hbeam_development", [files.joint, "approach", path, *options])
        self._check_stop()
        report = scans.load_root_approach(path, fetch_robot_description(self.gui.node), noncontact=noncontact)
        from construct_robot.application.hongik_hbeam_root_approach import accepted_contacts_note
        if note := accepted_contacts_note(report):
            self._message(note)
        return report

    def plan_root_approach(self):
        def work():
            files, setup = self._files("1G"), program.load_program()
            wire = np.asarray(setup["wire_tcp_m"])
            path, target = scans.load_target(files, setup, 1, wire)
            report = self._prepare_root_approach(files, path)
            scale = scans._config(files, setup, 1)["velocity_percent"] / 100.
            checks = []
            for end, route in report["routes"].items():
                self._check_stop()
                if "blocked_at" in route:
                    witness = route["witness"]
                    checks.append(f"{end.upper()} 간섭 · {witness['tool_link']} / {witness['piece']}")
                    continue
                state = target["states"][route["anchor"]]
                q = dict(zip(state["names"], state["positions"], strict=True))
                points = [_pose_from_transform(np.asarray(p)) for p in [*route["transit"], route["near"]]]
                ok, result = self.gui.node.run_sequence_cartesian_motion(
                    dict(planning_group="right_manipulator", interpolation_step=.001, velocity_scale=scale,
                         start_joint_positions=[q[f"right_manipulator_joint{i}"] for i in range(1, 7)],
                         hbeam_plan=True, points=points, collision_checking=True), False)
                checks.append(f"{end.upper()} MoveIt 계획 {'완료' if ok else result}")
            return " · ".join(checks)

        self._begin(work)

    def _reference_row(self, setup, position, scale):
        saved = setup["positions"][position]["scan_reference"]
        return dict(type="named_pose", pose_name=f"hbeam_scan_{position.lower()}_reference",
                    pose_label=f"{position} 스캔 기준 자세", planning_group="right_manipulator",
                    joint_names=tuple(saved["names"]), positions=tuple(saved["positions_rad"]), tcp_pose=None,
                    resolve_tcp_from_joints=True, use_joint_planning=True, velocity_scale=scale,
                    touch_guard=False, continue_after_touch=False, parallel_slot=1, duration=0.)

    def _movement(self, setup, stages, scale, cleaner_entry=None):
        hint = self.gui._measured_arm_q({"states": {"initial": {"group": "right_manipulator"}}})
        steps = []
        for stage in stages:
            if stage.kind == "to_ref":
                row = self._reference_row(setup, stage.position, scale)
            else:
                initial = setup["positions"][stage.position]["passes"]["1"]["states"]["robot_start"]
                row = sequence.init_move_step(program.state_pose(initial), scale, hint)
            hint = dict(zip(row["joint_names"], row["positions"]))
            steps.append(row)
        if cleaner_entry is not None:
            steps.append(cleaner_entry)
        self._check_stop()
        if len(steps) > 1:
            first = steps[0]
            names = first["joint_names"]
            mapped = [dict(zip(row["joint_names"], row["positions"], strict=True)) for row in steps]
            ok, detail = self.gui.node.run_blended_joint_path(first["planning_group"], names,
                                    [tuple(row[name] for name in names) for row in mapped],
                                    scale, "홍익 H형강 개발 통과 자세")
            if ok is not None:
                if not ok:
                    raise RuntimeError(detail)
                return
            self._message(f"연속 이동 불가 · {detail} · 개별 자세 계획")
        for row in steps:
            self._move_one(row)

    def start(self, first, *, only=False, sequence_panel=None):
        if first is None or not self.stages:
            self.status.set("실행할 단계를 선택하세요.")
            return
        last = first if only else len(self.stages) - 1
        skip_rescan_correction = sequence_panel is not None or not self.use_rescan_correction.get()
        apply_session = self.sensing.files.session
        fake = self.fake_arc.get() if sequence_panel is None else self.gui.fake_arc_enabled.get()
        double = sequence_panel is not None and sequence_panel.double_speed.get()
        if double and not fake:
            self._set_status("2배속은 FAKE ARC 모션 테스트 전용입니다.", sequence_panel)
            return
        speed_factor = sequence.FAKE_ARC_SPEED_FACTOR if double else 1.
        noncontact = fake and not self.gui.hicomm_connected
        has_weld = any(stage.kind == "weld" for stage in self.stages[first:last + 1])
        if not messagebox.askyesno(
                "홍익 H형강 개발 시퀀스",
                f"{first + 1}~{last + 1}단계에서 로봇이 움직입니다. "
                + ("모의 아크이며 커팅·와이어 공급은 실제 동작입니다." if fake else "용접 단계는 실제로 아크를 켭니다.")
                + ("\nP1·P2 스캔을 저장하고, P2 목표는 P1 스캔에서 계산합니다." if skip_rescan_correction else "")
                + ("\nHi-COMM 미연결 상태의 용접 모션은 설정된 이격 경로를 사용합니다." if noncontact and has_weld else "")
                + "\n진행할까요?", parent=self.gui.root):
            return
        self._begin(lambda: self._run(first, last, fake, noncontact, apply_session, skip_rescan_correction, speed_factor),
                    move=True, sensor=True, sequence_panel=sequence_panel)

    def _preflight(self, setup, first, last, wire, fake, skip_rescan_correction):
        upcoming_scans, upcoming_roots = set(), set()
        for index in range(first, last + 1):
            stage = self.stages[index]
            files = self._files(stage.position)
            if stage.kind == "scan":
                number = sequence.scan_pass(index, self.stages)
                if number == 1:
                    scans.require_fit(files, setup, 1, wire)
                else:
                    scans.require_cap_inputs(files, setup, wire, skip_rescan_correction=skip_rescan_correction)
                    if skip_rescan_correction:
                        if (stage.position, 1) not in upcoming_scans:
                            scans.load_target(files, setup, 1, wire)
                    elif stage.position not in upcoming_roots:
                        scans.root_baseline(files, setup, wire)
                    elif fake:
                        raise ValueError("P2 비드를 분석하려면 실용접 루트가 필요합니다. 모의 아크는 P1까지 단계별로 확인하세요.")
                upcoming_scans.add((stage.position, number))
            elif stage.kind == "weld":
                if (stage.position, stage.k) not in upcoming_scans:
                    scans.load_target(files, setup, stage.k, wire, skip_rescan_correction=skip_rescan_correction)
                if stage.k == 1:
                    upcoming_roots.add(stage.position)
                elif skip_rescan_correction and not fake and stage.position not in upcoming_roots:
                    scans.root_baseline(files, setup, wire)

    def _run(self, first, last, fake, noncontact, apply_session, skip_rescan_correction, speed_factor=1.):
        self._noncontact_now = noncontact
        setup = program.load_program()
        if [list(row) for row in setup["stages"]] != [[s.kind, s.position, s.k] for s in self.stages]:
            raise ValueError("개발 시퀀스 단계가 변경되었습니다. GUI를 다시 열어 목록을 갱신하세요.")
        wire = np.asarray(setup["wire_tcp_m"])
        self._preflight(setup, first, last, wire, fake, skip_rescan_correction)
        scale = setup["positions"]["1G"]["passes"]["1"]["velocity_percent"] / 100.
        if speed_factor > 1.:
            scale = sequence.faster_joint_scale(scale, speed_factor)
        runtime = HongikHBeamRuntime(self.gui, scans.SESSION, self.stopped, fake, self._message)
        cleaner = program.cleaner_rows(setup, scale)
        index = first
        cut_at = None
        try:
            while index <= last:
                self._check_stop()
                stage = self.stages[index]
                self._message(f"{index + 1}. {self._stage_label(index, skip_rescan_correction)}")
                files = self._files(stage.position)
                if stage.kind in ("to_ref", "init"):
                    end = index + 1
                    while end <= last and self.stages[end].kind in ("to_ref", "init"):
                        end += 1
                    cut_at = end if end <= last and self.stages[end].kind == "cut" else None
                    self._movement(setup, self.stages[index:end], scale, cleaner[0] if cut_at is not None else None)
                    index = end
                    continue
                if stage.kind == "cut":
                    rows = (sequence.without_cut_lead_in(cleaner) if cut_at == index
                            else [self._reference_row(setup, "1G", scale), *cleaner])
                    if cut_at != index:
                        rows = [dict(row, parallel_slot=i) for i, row in enumerate(rows, 1)]
                    runtime.run_rows(rows, stage.position)
                elif stage.kind == "scan":
                    number = sequence.scan_pass(index, self.stages)
                    self._scan_stage(setup, files, number, wire, apply_session, skip_rescan_correction)
                else:
                    if stage.k == 2 and skip_rescan_correction and not fake:
                        scans.root_baseline(files, setup, wire)
                    approach = None
                    if stage.position == "1G" and stage.k == 1:
                        path, _ = scans.load_target(files, setup, 1, wire,
                                                    skip_rescan_correction=skip_rescan_correction)
                        approach = self._prepare_root_approach(files, path, noncontact=noncontact)
                    path, target, rows = scans.pass_rows(files, setup, stage.k, wire, noncontact=noncontact,
                                                         root_approach=approach,
                                                         skip_rescan_correction=skip_rescan_correction)
                    self._trace_plan(files, stage.k, target, rows)
                    if speed_factor > 1.:
                        rows = sequence.faster_rows(rows, speed_factor)
                    if stage.k == 1:
                        scans.invalidate_cap(files)
                    outcome = "failed"
                    try:
                        runtime.run_rows(rows, stage.position, states=target["states"], source=path,
                                         noncontact=noncontact)
                        outcome = "ok"
                    except Exception as error:
                        outcome = f"failed: {error}"
                        raise
                    finally:
                        self._trace_weld(files, setup, stage.k, wire, runtime, fake, outcome)
                    if stage.k == 1:
                        scans.root_done(files, path, fake)
                index += 1
        finally:
            runtime.feedback.shutdown()
        return f"{last + 1}단계까지 완료"

    def _scan_stage(self, setup, files, number, wire, apply_session, skip_rescan_correction):
        record_rescan = number == 2 and skip_rescan_correction
        if number == 1:
            invalidate_target(files, 1)
            scans.invalidate_cap(files)
            prior = scans.load_reference(files)
        else:
            invalidate_target(files, 2)
            root, prior = scans.root_baseline(files, setup, wire, require_weld=not record_rescan)
            root_source = source_record(root) if record_rescan else None
            if record_rescan or files.joint == "top_flange":
                scans.save_apply_corrected(HBeamFiles(apply_session, files.joint))
        self._publish_comparison()
        capture = self._capture(files, setup, prior)
        if record_rescan:
            self._check_stop()
            self._message(f"{POSITIONS[files.joint]} P2 재스캔 기록 저장 · {capture}")
            path = scans.calculate_p2_from_root(files, setup, wire, capture, expected_root=root_source)
            self._message(f"{POSITIONS[files.joint]} P1 스캔으로 P2 목표 저장 · {path}")
            self._publish_comparison()
            self._trace_scan(files, setup, number, wire)
            return
        inputs = scans.prepare_cap(files, setup, capture, wire) if number == 2 else None
        self._estimate(files, capture)
        self._check_stop()
        path = (scans.calculate_cap(files, setup, capture, wire, inputs) if number == 2
                else scans.calculate_root(files, setup, capture, wire))
        self._message(f"P{number} 개발 목표 저장 · {path}")
        if note := scans.registration_note(files, setup, number, wire):
            self._message(note)
        if number == 1 and (note := scans.view_note(files, capture)):
            self._message(note)
        if number == 2 and files.joint == "top_flange":
            ends = read_report(path)["cap_rescan"]["ends"]
            changes = " / ".join(f"{scans.LABEL[end]} {observation['height_change_m'] * 1000:+.2f} mm"
                                 for end, observation in ends.items())
            self._message(f"1G P2 비드 높이 보정 · {changes} · Apply Corrected P2 갱신")
        self._publish_comparison()
        self._trace_scan(files, setup, number, wire)
