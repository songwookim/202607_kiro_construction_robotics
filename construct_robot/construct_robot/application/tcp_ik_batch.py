"""Track completion of a pass/posture IK batch, including its queued UI writes."""

import threading


def tcp_ik_ready(host):
    batch = getattr(host, "_tcp_ik_batch", None)
    if not batch:
        return True
    if batch["status"] == "pending":
        return False
    if batch["status"] == "failed":
        raise RuntimeError(batch["error"] or "TCP IK failed; reload the pass")
    return True


def mark_tcp_ik_failed(host, name, message):
    batch = getattr(host, "_tcp_ik_batch", None)
    if batch and batch["status"] == "pending" and name in batch["names"]:
        batch["error"] = f"{name}: {message}"


def start_tcp_ik_batch(host, targets, task_position=None, *, on_applied=None):
    previous = getattr(host, "_tcp_ik_batch", None)
    if previous and previous["status"] == "pending":
        raise RuntimeError("Previous TCP IK is still applying; wait before loading another pass")
    batch = {"status": "pending", "error": None, "names": {t[4] for t in targets}}
    host._tcp_ik_batch = batch

    def finished(ok):
        # Called on Tk AFTER every apply_corrected_tcp_joint_state callback.
        if host._tcp_ik_batch is not batch:
            return
        if task_position is not None and task_position != getattr(host, "welding_position", None):
            batch["error"] = "Welding task changed while applying IK; reload the pass"
        if ok and not batch["error"] and on_applied is not None:
            try:
                on_applied()
            except (OSError, ValueError, RuntimeError) as error:
                batch["error"] = str(error)
                host.error(batch["error"])
        batch["status"] = "ready" if ok and not batch["error"] else "failed"

    def worker():
        try:
            host.node.resolve_tcp_joint_states(targets, task_position=task_position, on_finished=finished)
        except Exception as error:
            host.post(failed, str(error))

    def failed(message):
        batch["error"] = message
        finished(False)

    threading.Thread(target=worker, daemon=True).start()
