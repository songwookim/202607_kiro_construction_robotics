"""Fastech contact stop for the final H-beam root approach."""

import threading
import time

from construct_msgs.msg import DigitalIoState
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from construct_robot.application.scan_start_touch import TOUCH_FRESH_SAMPLE_TIMEOUT_S
from construct_robot.nodes.action_call import wait_for_future
from construct_robot.nodes.fastech_io_node import TOUCH_OUTPUT_CHANNEL


class RootTouchGuard:
    """Require fresh Fastech readback and stop the active trajectory on DI0 or loss of sensing."""

    SOURCE = "Fastech root approach"
    CONTACT = "Fastech DI0 root contact"

    def __init__(self, node, latch):
        self.node = node
        self.latch = latch
        self.changed = threading.Condition()
        self.contact = None
        self.contact_at_ns = 0
        self.output = None
        self.io_at_ns = 0
        self.connected = False
        self.armed = False
        self.stopping = False
        self.stop_reason = None
        self.stop_at_ns = None
        self.disable_needed = False
        self.watcher = None
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
        self.client = node.create_client(SetBool, "/touch/enable")
        self.subscriptions = [
            node.create_subscription(DigitalIoState, "/fastech/io_state", self._io_state, qos),
            node.create_subscription(Bool, "/touch/contact", self._contact_state, qos),
        ]

    def _io_state(self, message):
        with self.changed:
            self.io_at_ns = time.monotonic_ns()
            self.connected = message.connected and len(message.digital_out) > TOUCH_OUTPUT_CHANNEL
            self.output = bool(message.digital_out[TOUCH_OUTPUT_CHANNEL]) if self.connected else None
            if not self.output:
                self._record_stop("Fastech touch sensing unavailable during root approach", self.io_at_ns)
            self.changed.notify_all()

    def _contact_state(self, message):
        with self.changed:
            self.contact_at_ns = time.monotonic_ns()
            self.contact = bool(message.data)
            if self.contact:
                self._record_stop(self.CONTACT, self.contact_at_ns)
            self.changed.notify_all()

    def _record_stop(self, reason, at_ns):
        if self.armed and self.stop_reason is None:
            self.stop_reason = reason
            self.stop_at_ns = at_ns

    def _set_output(self, enable):
        if not self.client.wait_for_service(timeout_sec=1.0):
            raise RuntimeError("Fastech /touch/enable is unavailable")
        request = SetBool.Request(data=enable)
        response = wait_for_future(self.client.call_async(request), 3.0, "Fastech /touch/enable")
        if response is None or not response.success:
            raise RuntimeError(f"Fastech DO0 readback failed: {getattr(response, 'message', 'no response')}")

    def _wait_low(self, since_ns, *, require_enabled=False):
        deadline = time.monotonic() + TOUCH_FRESH_SAMPLE_TIMEOUT_S
        with self.changed:
            while True:
                if self.io_at_ns > since_ns and self.contact_at_ns > since_ns:
                    if self.connected and (not require_enabled or self.output) and self.contact is False:
                        self.armed = require_enabled
                        return self.output
                    raise RuntimeError("Fastech requires connected I/O and DI0 LOW before approach, with DO0 enabled for motion")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("Fastech requires fresh I/O and DI0 readback before approach")
                self.changed.wait(remaining)

    def _watch(self):
        timeout_ns = int(TOUCH_FRESH_SAMPLE_TIMEOUT_S * 1e9)
        with self.changed:
            while not self.stopping and self.stop_reason is None:
                now_ns = time.monotonic_ns()
                age_ns = now_ns - min(self.io_at_ns, self.contact_at_ns)
                if age_ns >= timeout_ns:
                    self._record_stop("Fastech touch sensing unavailable during root approach", now_ns)
                    break
                self.changed.wait((timeout_ns - age_ns) / 1e9)
        if self.stop_reason is not None and not self.latch.is_set:
            self.latch.fire(self.stop_reason, self.SOURCE, t_trigger_ns=self.stop_at_ns)

    def __enter__(self):
        try:
            was_enabled = self._wait_low(0)
            since_ns = time.monotonic_ns()
            if not was_enabled:
                self.disable_needed = True
                self._set_output(True)
            self._wait_low(since_ns, require_enabled=True)
            self.watcher = threading.Thread(target=self._watch, name="hbeam-root-touch")
            self.watcher.start()
            return self
        except BaseException:
            self.close()
            raise

    def wait_for_sample_after_motion(self, after_ns):
        deadline = time.monotonic() + TOUCH_FRESH_SAMPLE_TIMEOUT_S
        with self.changed:
            while self.contact_at_ns <= after_ns and self.stop_reason is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.changed.wait(remaining)

    def close(self):
        with self.changed:
            self.armed = False
            self.stopping = True
            self.changed.notify_all()
        try:
            if self.watcher is not None:
                self.watcher.join()
            if self.disable_needed:
                self._set_output(False)
        finally:
            for subscription in self.subscriptions:
                self.node.destroy_subscription(subscription)
            self.node.destroy_client(self.client)

    def __exit__(self, *_exc):
        self.close()
