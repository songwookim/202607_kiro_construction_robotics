"""File and process interface to the Hongik H-beam workflow."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import threading
from tempfile import NamedTemporaryFile


LIVE_STEPS = {"teach", "run", "record-touch", "weld-record", "record-landmark", "apply-placement", "arrive", "leave"}
MOTION_STEPS = {"run", "arrive", "leave"}
TOUCH_LABELS = ("end_a", "end_b")
CONFIRM_SERVICE = "/hongik_fine_sensing/hongik_auto_teach_server/confirm_move"
hbeam_motion_owner = ContextVar("hbeam_motion_owner", default=None)


@contextmanager
def hbeam_motion_scope(owner):
    """Associate motion requests with the active H-beam operation in this worker."""
    token = hbeam_motion_owner.set(owner)
    try:
        yield
    finally:
        hbeam_motion_owner.reset(token)


def scan_view_args(joint):
    """Pin 1G to its proven wrist family. The automatic 3G route reads the saved teach."""
    return ("--arm-configuration", "w2neg") if joint == "top_flange" else ()


def read_report(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_report(path, report):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(report, stream, indent=1)
    temporary.replace(path)


def touch_candidate(estimate, measured, request):
    """Use the observed end to locate a fixed-length joint for manual two-end touch."""
    if (estimate.get("status") != "SENSING_INCOMPLETE" or request.get("stage") != "pre_weld"
            or measured.get("estimator") != "design_placement"):
        return None
    try:
        ends = measured["ends"]
        observed = [name for name in ("S", "E") if ends[name]["observed"] is True]
        extent = measured["end_observation"]
        if (len(observed) != 1 or not all(ends[name]["located"] is True for name in ("S", "E"))
                or extent["length_tolerance_m"] != 0 or measured["length_source"] != "declared_design"):
            return None
        anchor = observed[0]
        inferred = "E" if anchor == "S" else "S"
        station = ("S", "E").index(anchor)
        axis = measured["centerline"]["u"]
        shift = extent["ends"][station]["shift_m"] - extent["offsets_m"][station]
        length = measured["nominal_length_m"]
        if not (math.isfinite(shift) and length > 0 and len(axis) == 3
                and measured["frame"] == request["base_frame"] and math.isclose(math.hypot(*axis), 1.0, abs_tol=1e-8)
                and math.isclose(math.dist(ends["S"]["point_m"], ends["E"]["point_m"]), length, abs_tol=1e-6)):
            return None
        translation = [shift * unit for unit in axis]
        points = {name: {"point_base_mm": [1000 * (position + delta) for position, delta in
                                          zip(ends[name]["point_m"], translation)],
                         "observed": name == anchor} for name in ("S", "E")}
        return dict(estimate, touch_ready=True, frame=measured["frame"], request=request, task_ends=points,
                    touch_candidate=dict(observed_end=anchor, inferred_end=inferred, translation_m=translation,
                                         design_length_mm=1000 * length),
                    warnings=[*measured.get("warnings", []),
                              f"{inferred} inferred from the observed {anchor} and the fixed design length. Confirm both ends by touch."])
    except (IndexError, KeyError, TypeError, ValueError):
        return None


@dataclass(frozen=True)
class HBeamFiles:
    session: Path
    joint: str

    @property
    def work(self):
        return self.session / self.joint

    @property
    def teach(self):
        return self.work / "kiro_teach.yaml"

    @property
    def reference(self):
        return self.work / "cell_reference_posture.yaml"

    @property
    def placement(self):
        return self.work / f"global_input_{self.joint}.json"

    def placement_matches_teach(self, site_placement=None):
        placement = read_report(self.placement)
        try:
            provenance = placement["lab_teach_placement"]
            if sha256(self.teach.read_bytes()).hexdigest() != provenance["teach_file"]["sha256"]:
                return False
            if site_placement is not None:
                digest = sha256(site_placement.read_bytes()).hexdigest()
                return digest == provenance["placement_declaration"]["sha256"]
            return True
        except (OSError, KeyError, TypeError):
            return False

    def captures(self):
        """List completed acquisitions, leaving previews and aborted scans out."""
        captures = {}
        for path in sorted((self.work / "runs").glob("*/LAB_HBEAM_RESULT.json"), reverse=True):
            result = read_report(path)
            if result.get("joint") == self.joint and (result.get("capture") or {}).get("status") == "OK":
                captures[path.parent.name] = path
        return captures


def pending_arrival(result):
    if result is None:
        return None
    for path in sorted((result.parent / "arrivals").glob("*/LAB_HBEAM_ARRIVE.json"), reverse=True):
        arrival = read_report(path)
        if arrival.get("command") == "arrive" and not arrival.get("dry_run") and arrival.get("plan"):
            if not arrival.get("moves") and "nothing sent" in (arrival.get("message") or ""):
                continue
            leave = read_report(path.with_name("LAB_HBEAM_LEAVE.json"))
            return path if leave.get("status") != "OK" else None
    return None


def current_correction(result):
    run = result.parent
    correction = read_report(run / "gui_correction.json")
    try:
        records = correction["records"]
        records_path = Path(records.get("path") or run / "gui_touches.yaml").resolve()
        if records_path.parent not in (run.resolve(), (run / "touch_records").resolve()):
            return {}
        files = ((records_path, records["sha256"]),
                 (run / "ends/measured_joint.json", correction["reference_scan"]["measured_joint"]["sha256"]))
        candidate = correction["reference_scan"].get("touch_candidate")
        if candidate:
            files += ((run / "ends/end_estimate.json", candidate["sha256"]),)
        if all(sha256(path.read_bytes()).hexdigest() == digest for path, digest in files):
            return correction
    except (OSError, KeyError, TypeError):
        pass
    return {}


def _touch_view(result):
    run_log = Path(read_report(result.parent / "capture.json")["out_dir"]) / "run_log.json"
    arm = read_report(run_log)["plan"]["arm_configuration"]
    return str(arm["chosen"]), int(arm["tool_yaw_along_SE"])


def _touch_design(request):
    spec = read_report(Path(request["joint_spec"]["path"]))
    return spec["scene"]["model"]["sha256"], spec["groove"], float(spec["length_mm"])


def _touch_request(result):
    return read_report(result.parent / "ends/end_estimate.json").get("request") or read_report(
        result.parent / "ends/request.json"
    )


def latest_touch_correction(result):
    """Return the newest completed compatible A/B correction for this joint's scans."""
    result = Path(result).resolve()
    run = result.parent
    doc = read_report(result)
    request = _touch_request(result)
    candidates = []
    paths = {run / "gui_correction.json"}
    if run.parent.name == "runs":
        paths.update(run.parent.glob("*/gui_correction.json"))
    for path in paths:
        try:
            candidates.append((path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, path in sorted(candidates, reverse=True):
        reference = path.with_name(result.name)
        correction = current_correction(reference)
        try:
            source = correction["reference_scan"]["result"]
            ref_doc = read_report(reference)
            points = correction["points"]
            if (correction.get("schema") != "hongik.lab_hbeam_touch_correction/2"
                    or ref_doc.get("dry_run") or ref_doc.get("p1_rescan") or doc["joint"] != correction["joint"]
                    or ref_doc["joint"] != doc["joint"] or Path(source["path"]).resolve() != reference
                    or sha256(reference.read_bytes()).hexdigest() != source["sha256"]
                    or len(points) != 2 or {point["end"] for point in points} != {"S", "E"}
                    or {point["record"]["label"] for point in points} != set(TOUCH_LABELS)
                    or correction["frame"] != request["base_frame"] or correction["tcp_frame"] != request["tcp_frame"]
                    or not math.isclose(float(correction["wire_mm"]), float(request["wire"]["length_mm"]), abs_tol=1e-6)
                    or correction["robot_model_sha256"] != sha256((run / "robot/robot_description.urdf").read_bytes()).hexdigest()):
                continue
            if reference != result:
                ref_request = _touch_request(reference)
                new_mount = (request.get("sensor_mount") or {}).get("T_flange_opt_m")
                old_mount = (ref_request.get("sensor_mount") or {}).get("T_flange_opt_m")
                if (ref_request["tcp_from_wire_mm"] != request["tcp_from_wire_mm"] or old_mount != new_mount
                        or _touch_view(reference) != _touch_view(result)
                        or _touch_design(ref_request) != _touch_design(request)):
                    continue
            return path, correction
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None, {}


def freeze_touch_records(result, records):
    """Pin the A/B records used in a completed fit while the operator teaches a new pair."""
    raw = Path(records).read_bytes()
    folder = Path(result).resolve().parent / "touch_records"
    folder.mkdir(exist_ok=True)
    snapshot = folder / f"{sha256(raw).hexdigest()}.yaml"
    with NamedTemporaryFile(mode="wb", dir=folder, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(raw)
    temporary.replace(snapshot)
    return snapshot


def confirm_channel(step, line):
    if step == "run" and line.startswith("CONFIRM"):
        return "service"
    if step in {"arrive", "leave"} and line.startswith("READY: type RUN "):
        return "stdin"
    return None


class HBeamCommand:
    """Run one CLI step, streaming its output and forwarding a controlled stop."""

    def __init__(self, tool):
        self.tool = tool
        self._lock = threading.Lock()
        self._process = None
        self._stopped = False

    def run(self, args, on_line):
        env = {**os.environ, "HONGIK_HBEAM_INHERIT_DOMAIN": "1", "PYTHONUNBUFFERED": "1"}
        with self._lock:
            if self._stopped:
                return 130
            proc = subprocess.Popen([str(self.tool), *map(str, args)], env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            self._process = proc
        try:
            with proc.stdin, proc.stdout:
                for line in proc.stdout:
                    on_line(line.rstrip())
            return proc.wait()
        finally:
            with self._lock:
                self._process = None

    def send(self, token):
        with self._lock:
            proc = self._process
            if self._stopped or proc is None or proc.poll() is not None:
                return False
            try:
                proc.stdin.write(token + "\n")
                proc.stdin.flush()
            except (OSError, ValueError):
                return False
            return True

    def cancel(self):
        with self._lock:
            self._stopped = True
            if self._process is not None:
                try:
                    os.killpg(self._process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
