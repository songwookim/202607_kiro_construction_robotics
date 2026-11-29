"""An independent executor state using the existing MoveIt, Fastech and ARC drivers."""

from copy import deepcopy
import threading
from time import monotonic
from types import SimpleNamespace

from construct_robot.application.hbeam_scan_weld import endpoint_touch_enable
from construct_robot.application.scan_start_touch import TOUCH_FRESH_SAMPLE_TIMEOUT_S, guarded_move, touch_ready_error
from construct_robot.application.sequence_executor import (
    SequenceExecutor, attach_execution_conditions, contains_weld_command, record_step_conditions,
)
from construct_robot.application.weld_execution_controller import (
    WeldExecutionController, WeldFeedbackRecorder, weld_status_snapshot,
)
from construct_robot.core.sequence_model import SequenceModel, validate_managed_weld_sequence


class HongikHBeamRuntime:
    def __init__(self, gui, folder, stop, fake_arc, status):
        self.gui = gui
        self.folder = folder
        self.stop_requested = stop
        self._status = status
        self.node, self.log, self.error = gui.node, gui.log, gui.error
        self.fake_arc_enabled = SimpleNamespace(get=lambda: fake_arc)
        self._sequence_fake_arc_snapshot = fake_arc
        self.sequence_model = SequenceModel()
        self.weld_feedback_lock = threading.Lock()
        self.active_weld_feedback_session = None
        self.weld_motion_done_event = threading.Event()
        self.weld_arc_on_done_event = threading.Event()
        self.weld_arc_established_event = threading.Event()
        self.weld_motion_success = self.weld_arc_on_success = False
        self._weld_feedback_stopped = False
        self.welding_position = "1G"
        self._teaching = {}
        self._result = None
        # the last run_rows: its executed rows (start_touch_result) and the weld's actual TCP [(xyz, xyzw)], for the
        # sequence trace (display only)
        self.last_rows = []
        self.actual_tcp = []
        self.executor = SequenceExecutor(self, touch_io_backend="fastech_ethernet")
        self.feedback = WeldFeedbackRecorder(self, tcp_sample_period_s=.01)
        controller = WeldExecutionController(self, fake_arc=self.executor.fake_arc)
        self._interruptible_wait = self.executor.interruptible_wait
        self._sequence_worker_body = self.executor.run_groups
        self._execute_fake_arc = controller.execute_fake_arc
        self._execute_hicomm_weld = controller.execute_hicomm_weld
        self._execute_triggered_arc_off = controller.execute_triggered_arc_off
        self._execute_software_crater = controller.execute_software_crater
        self._execute_custom_hot_start = controller.execute_custom_hot_start
        self._software_crater_restore = (lambda _: None) if fake_arc else controller.software_crater_restore
        self._begin_weld_feedback_record = self.feedback.begin
        self._finish_weld_feedback_record = self.feedback.finish
        self._record_actual_tcp_until_motion_done = self.feedback.record_actual_tcp_until_motion_done
        self._mark_weld_motion_timing = self.feedback.mark_weld_motion_timing
        self._mark_arc_off_control = self.feedback.mark_arc_off_control
        self._pending_weld_final_status = self.feedback.pending_final_status
        self._custom_hot_start_record = self.feedback.record_custom_hot_start
        self._software_crater_record = self.feedback.record_software_crater
        self._weld_status_snapshot = weld_status_snapshot
        self._set_fastech_output_sync = gui._set_fastech_output_sync

    @property
    def sequence_running(self):
        return self.sequence_model.running

    @property
    def sequence_stop_requested(self):
        return self.stop_requested.is_set()

    @sequence_stop_requested.setter
    def sequence_stop_requested(self, stop):
        if stop:
            self.stop_requested.set()

    @property
    def hicomm_client(self):
        return self.gui.hicomm_client

    @property
    def hicomm_connected(self):
        return self.gui.hicomm_connected

    @property
    def fastech_connected(self):
        return self.gui.fastech_connected

    @property
    def robot_connected(self):
        return self.gui.robot_connected

    @property
    def execution_allowed(self):
        return self.gui.execution_allowed

    def post(self, callback, *args):
        if callback == self._sequence_finished:
            callback(*args)
        else:
            self.gui.post(callback, *args)

    def _set_sequence_status(self, text):
        self._status(text)

    def _sequence_finished(self, success, message):
        self._result = success, message

    def _run_sequence_step(self, step, execute):
        if self.sequence_stop_requested:
            return False, "운전자 중지"
        if step.get("noncontact_guard") and (
                not self._noncontact_guard_ready() or self.node.node_touch_input_states["right"]):
            return False, "무아크 이격 이동 전에 Fastech 접촉 정지 입력과 해제 상태를 확인하세요."
        if execute and step.get("root_opening_transfer") and not step.get("noncontact_guard"):
            def check():
                if self.sequence_stop_requested:
                    raise RuntimeError("운전자 중지")

            try:
                with endpoint_touch_enable(self, check):
                    return guarded_move(self, dict(step, touch_guard=True))
            except RuntimeError as error:
                return False, str(error)
        return self.executor.run_step(step, execute)

    def record_weld_tcp_sample(self, pose, **sample):
        self.feedback.record_tcp_sample(pose, **sample)
        if pose is None or self.active_weld_feedback_session is None:
            return
        row = (tuple(float(getattr(pose.position, a)) for a in "xyz"),
               tuple(float(getattr(pose.orientation, a)) for a in "xyzw"))
        if not self.actual_tcp or self.actual_tcp[-1] != row:
            self.actual_tcp.append(row)

    def _weld_feedback_directory(self):
        return self.folder / "feedback" / self.welding_position

    def _teaching_snapshot_document(self):
        return {name: dict(planning_group=row["group"],
                           joint_state=dict(names=row["names"], positions_rad=row["positions"]),
                           tcp_pose_world=dict(position_m=dict(zip("xyz", row["position_m"])),
                                               orientation_xyzw=dict(zip("xyzw", row["orientation_xyzw"]))))
                for name, row in self._teaching.items()}

    def _touch_snapshot_document(self):
        return {}

    def _noncontact_guard_ready(self):
        state = self.gui.fastech_previous_state
        return (self.fastech_connected and state is not None and state.connected
                and len(state.digital_out) > 0 and bool(state.digital_out[0])
                and self.node.node_touch_input_states.get("right") is not None
                and monotonic() - (self.node.fastech_touch_input_at or 0.) <= TOUCH_FRESH_SAMPLE_TIMEOUT_S)

    @property
    def fastech_previous_state(self):
        return self.gui.fastech_previous_state

    def _sample_feedback(self, done, noncontact):
        client = self.hicomm_client
        if client is None and not noncontact:
            return
        last = None
        while not done.wait(.02 if noncontact else .01):
            if noncontact and (self.sequence_stop_requested or not self._noncontact_guard_ready()):
                if not self.sequence_stop_requested:
                    self.sequence_stop_requested = True
                    self._status("무아크 이격 이동 중 Fastech 접촉 정지 입력이 끊겨 정지했습니다.")
                self.node.cancel_active_motion()
                continue
            status = client.latest_status() if client is not None else None
            if status:
                stamp = status.get("timestamp_monotonic")
                if stamp is None or stamp != last:
                    self.feedback.record_feedback_sample(status)
                    last = stamp

    def run_rows(self, rows, position, *, states=None, source=None, noncontact=False):
        if self.sequence_stop_requested:
            raise RuntimeError("운전자 중지")
        rows = deepcopy(rows)
        self.last_rows, self.actual_tcp = rows, []
        validate_managed_weld_sequence(rows, require_complete=True)
        # Work-cycle preflight defers the ARC connection check and still
        # validates the robot, contact inputs and any physical wire feed.
        simulated_arc = self.executor.fake_arc() and all(
            row["type"] not in ("gas", "scan_weld_pass") for row in rows
        )
        if error := self.executor.execution_preflight_error(rows, work_cycle=simulated_arc):
            raise RuntimeError(error)
        if noncontact:
            if not simulated_arc or any(row.get("start_touch_probe") for row in rows):
                raise ValueError("이격 경로는 접촉 탐색이 없는 FAKE ARC 전용입니다.")
            if not self._noncontact_guard_ready() or self.node.node_touch_input_states["right"]:
                raise RuntimeError("무아크 이격 이동에는 Fastech DO0 ON과 접촉 입력 OFF가 필요합니다.")
            # Leave the existing touch circuit active throughout the dry pass.
            rows = [row for row in rows if row.get("weld_scenario_stage") not in ("touch_output_off", "touch_output_on")]
            for row in rows:
                if row["type"] in ("motion", "named_pose"):
                    row.update(noncontact_guard=True, touch_guard=True, continue_after_touch=False,
                               accept_initial_touch=False, allow_initial_touch_motion=False)
                    if row["type"] == "motion":
                        row["path_kind"] = f"noncontact_{row['weld_scenario_stage']}"
            clearance = next(row["safe_approach_mm"] for row in rows if row.get("weld_scenario_stage") == "weld_motion")
            self._status(f"Hi-COMM 미연결 · FAKE ARC 이격 경로 {clearance:g} mm · Fastech 접촉 정지 사용")
        elif any(row.get("start_touch_probe") for row in rows) and (error := touch_ready_error(self)):
            raise RuntimeError(error)
        indices = list(range(len(rows)))
        self._result = None
        self.welding_position = position
        self._teaching = states or {}
        attach_execution_conditions(rows, dict(mode="hongik_hbeam_development", welding_position=position,
                                               noncontact=noncontact,
                                               target=str(source) if source else None,
                                               steps=record_step_conditions(rows, indices)))
        self.sequence_model.start(indices, True)
        done = threading.Event()
        sampler = threading.Thread(target=self._sample_feedback, args=(done, noncontact), daemon=True)
        try:
            if contains_weld_command(rows) and not self._sequence_fake_arc_snapshot:
                if self.sequence_stop_requested:
                    raise RuntimeError("운전자 중지")
                self.hicomm_client.allow_outputs()
                if self.sequence_stop_requested:
                    self.hicomm_client.inhibit_outputs()
                    raise RuntimeError("운전자 중지")
            sampler.start()
            self.executor.run_worker(rows, indices, True)
            success, message = self._result or (False, "단계 실행 완료 응답 없음")
            if not success or self.sequence_stop_requested:
                raise RuntimeError(message)
        finally:
            done.set()
            if sampler.ident is not None:
                sampler.join(.3)
            self.sequence_model.finish(bool(self._result and self._result[0]),
                                       self._result[1] if self._result else "failed")
