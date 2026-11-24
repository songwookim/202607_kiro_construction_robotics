"""Bridge the 3G touch baseline, Hongik post-weld sensing and P2 teaching."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from construct_robot.application.hbeam_sensing import TOUCH_LABELS, latest_touch_correction, read_report, write_report
from construct_robot.application.hbeam_weld_reference import reference_frames, scan_frame, source_record
from construct_robot.application.pass_postures import POSTURE_STATES, read_pass_posture_poses
from construct_robot.core.hbeam_placement import fixed_transform
from construct_robot.core.scan_reference import matrix_quat, quat_matrix

REPORT_SCHEMA = "construct_robot.hbeam_p2_correction/1"


def _matrix(value):
    T = np.asarray(value, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1)):
        raise ValueError("Invalid rigid pose")
    return T.copy()


def _tcp(pose):
    T = np.eye(4)
    T[:3, :3] = quat_matrix(pose["orientation_xyzw"])
    T[:3, 3] = pose["position_m"]
    return _matrix(T)


def _world_from_base(robot, base):
    return fixed_transform(ET.parse(robot).getroot(), "World", base)


def _check(record, path=None):
    if source_record(path or record["path"]) != {k: record[k] for k in ("path", "sha256")}:
        raise ValueError(f"Source changed: {record['path']}")


def touch_baseline(result, *, selected=None):
    """Return the current compatible two-touch transform for a web pre-weld capture."""
    result = Path(result).resolve(strict=True)
    run = result.parent
    doc = read_report(result)
    if doc.get("dry_run") or doc.get("p1_rescan") or Path(doc.get("run_dir", "")).resolve() != run:
        raise ValueError("Select the completed pre-weld web capture")
    current = scan_frame(run)
    _path, touch = selected if selected is not None else latest_touch_correction(result)
    points = touch.get("points", [])
    model_hash = current["sources"]["robot_description"]["sha256"]
    if (touch.get("schema") != "hongik.lab_hbeam_touch_correction/2" or touch.get("joint") != "web"
            or touch.get("tcp_frame") != current["tcp_frame"] or len(points) != 2
            or {p["end"] for p in points} != {"S", "E"}
            or {p["record"]["label"] for p in points} != set(TOUCH_LABELS)
            or touch.get("robot_model_sha256") != model_hash
            or touch["records"].get("robot_description_sha256") != model_hash):
        raise ValueError("Compute a two-end touch correction compatible with the selected web capture first")
    _check(touch["reference_scan"]["result"])
    return current, touch, _matrix(touch["C_base_m"])


def freeze_baseline(result, run, references, *, post_request=None, selected=None):
    """Bind the captured datum and frozen two-pass programme to this rescan only."""
    result, run, references = Path(result).resolve(), Path(run), Path(references).resolve()
    current, touch, C = touch_baseline(result, selected=selected)
    before = result.parent
    request = read_report(before / "ends/request.json")
    if post_request is not None:
        validate_rescan_geometry(post_request, request)
        if any(post_request[k] != request[k] for k in ("base_frame", "tcp_frame", "tcp_from_wire_mm")):
            raise ValueError("The rescan requires the pre-weld TCP and wire reference")
    measured = read_report(before / "ends/measured_joint.json")
    reference = yaml.safe_load(references.read_text())
    old_frame, new_frame = reference_frames(reference, current)
    W = _world_from_base(run / "robot/robot_description.urdf", request["base_frame"])
    if source_record(run / "robot/robot_description.urdf")["sha256"] != current["sources"]["robot_description"]["sha256"]:
        raise ValueError("Robot description changed since the pre-weld scan")
    if (touch["frame"] != request["base_frame"] or not np.isclose(touch["wire_mm"], request["wire"]["length_mm"])
            or set(reference["passes"]) != {1, 2}):
        raise ValueError("The 3G two-pass programme or its touch/wire reference does not match the scan")
    # Registration acts on optical coordinates. Pull the taught physical TCPs into
    # that frame before transferring them between the two scan placements.
    optical_from_taught_world = np.linalg.solve(W, new_frame @ np.linalg.solve(old_frame, W)) @ np.linalg.inv(W @ C)
    programme = []
    for index in (1, 2):
        saved = reference["passes"][index]["taught_tcp_world"]
        targets = {}
        for end in ("start", "goal"):
            T = optical_from_taught_world @ _tcp(saved[end])
            T[:3, 3] *= 1000
            targets[f"{end}_tcp_pose_base_mm"] = T.tolist()
        programme.append(dict(pass_index=index, tcp_frame=request["tcp_frame"],
                              current_wire_reference={"tcp_from_wire_mm": request["tcp_from_wire_mm"]}, **targets))
    path = references.parent / reference["passes"][2]["posture_file"]
    p2 = read_pass_posture_poses(path)
    for end, name in (("start", "weld_start"), ("goal", "weld_end")):
        if not np.allclose(_tcp(p2["states"][name]), _tcp(reference["passes"][2]["taught_tcp_world"][end])):
            raise ValueError("The saved P2 teaching differs from its reference poses")
    if set(p2["states"]) != set(POSTURE_STATES):
        raise ValueError("The recorded P2 posture is missing weld states")

    # The estimator registers optical surfaces in its own frame. Touches authorize the
    # located pair as a registration datum, with the original optical evidence retained.
    measured["endpoints_ready"] = True
    measured["registration_basis"] = "located pre-weld section, verified on both ends by operator touch"
    frozen = run / "rescan_reference"
    frozen.mkdir()
    measured_path = frozen / "pre_weld_section.json"
    previous = frozen / "pre_weld_programme.json"
    correction_path = frozen / "touch_correction.json"
    write_report(measured_path, measured)
    write_report(correction_path, touch)
    write_report(previous, dict(frame=request["base_frame"], request=request, passes=programme,
                                measured_joint_file=str(measured_path.resolve()), completed_pass_index=0))

    correction = source_record(correction_path)
    sources = [source_record(result), correction,
               source_record(touch["records"]["path"]), source_record(before / "ends/request.json")]
    sources += [*current["sources"].values(), request["joint_spec"], *measured["provenance"]["raw"]]
    sources += [source_record(references), source_record(path), source_record(measured_path), source_record(previous)]
    rough = read_report(Path(request["joint_spec"]["path"]))["rough"]
    u, n = (np.asarray(measured["centerline"][axis], dtype=float) for axis in ("u", "n"))
    sigmas = np.asarray([rough[f"sigma_{axis}_m"] for axis in ("along", "across", "normal")])
    sigma_base = np.sqrt((np.array([u, np.cross(n, u), n]) ** 2).T @ sigmas ** 2)
    return dict(stage="post_weld", completed_pass_index=1, previous=str(previous.resolve()),
                rescan_placement_prior=dict(translation_sigma_m=sigma_base.tolist(),
                                            rotation_sigma_rad=rough["tilt_sigma_rad"],
                                            source="pre-weld placed design uncertainty"),
                p1_rescan=dict(baseline=str(result), C_base_m=C.tolist(), p2_posture=source_record(path), touch_correction=correction,
                               sources=[{k: s[k] for k in ("path", "sha256")} for s in sources]))


def validate_rescan_request(request, binding):
    if request.get("stage") != "post_weld" or request.get("completed_pass_index") != 1 or request["p1_rescan"] != binding:
        raise ValueError("The P1 rescan does not match its pre-weld reference")
    for source in binding["sources"]:
        _check(source)
    before = read_report(Path(request["previous"]))["request"]
    if (not request["captures"] or set(before["captures"]) & set(request["captures"])
            or any(request[k] != before[k] for k in ("base_frame", "tcp_frame", "tcp_from_wire_mm"))):
        raise ValueError("A separate post-P1 acquisition with the same TCP and wire is required")
    validate_rescan_geometry(request, before)


def validate_rescan_geometry(request, before):
    spec, old_spec = (read_report(Path(r["joint_spec"]["path"])) for r in (request, before))
    if (any(spec[k] != old_spec[k] for k in ("id", "groove", "length_mm"))
            or spec["scene"]["model"]["id"] != old_spec["scene"]["model"]["id"]):
        raise ValueError("The rescan's joint geometry differs from its pre-weld reference")


def measure_pre_weld_landings(request, estimate):
    """Read the same optical windows before P1, to reject unchanged wall returns."""
    from scan_l0.joint_rescan import SurfaceOptions, landing_height, surface_observation
    from scan_l0.kiro_joint_delivery import inputs
    from scan_l0.measured_joint import observation

    previous = read_report(Path(request["previous"]))
    section = read_report(Path(previous["measured_joint_file"]))
    legs, _spec, _scene, _design, sensor, _provenance = inputs(previous["request"])
    options = SurfaceOptions(**estimate["rescan_correction"]["surface_options"])
    points, rows, row_offset = [], [], 0
    for leg in legs:
        p, profile_rows = surface_observation(observation([leg], sensor), section, options)
        points.append(p)
        rows.append(profile_rows + row_offset)
        row_offset += leg["res"].n_profiles
    points, rows = np.concatenate(points), np.concatenate(rows)

    saved = next(row for row in previous["passes"] if row["pass_index"] == 2)
    wire = _matrix(request["tcp_from_wire_mm"])
    before = {}
    for end in ("start", "goal"):
        tip_m = (_matrix(saved[f"{end}_tcp_pose_base_mm"]) @ wire)[:3, 3] / 1000
        try:
            before[end] = landing_height(points, rows, section, tip_m, options)["surface_height_m"]
        except ValueError as error:
            raise ValueError(f"P2 {end}: no comparable pre-weld surface at the wire aim ({error})") from error
    return before


def make_report(result, request, estimate, measured, view_check, pre_weld_heights):
    """Deliver the next-pass TCPs only when the rescan has bead support at both weld ends."""
    correction = estimate["rescan_correction"]
    if (estimate.get("status") != "ENDS_ESTIMATED" or not correction["applied"]
            or correction["next_pass_index"] != 2 or len(estimate["passes"]) != 1
            or estimate["passes"][0]["pass_index"] != 2 or not view_check["same"]):
        raise ValueError("P2 requires a successful post-P1 estimate in the baseline scan view")
    binding = request["p1_rescan"]
    run = result.parent
    W = _world_from_base(run / "robot/robot_description.urdf", request["base_frame"])
    C = _matrix(binding["C_base_m"])
    Tw = _matrix(request["tcp_from_wire_mm"])
    targets = estimate["passes"][0]
    surface = measured["rescan_surface"]
    floor = measured["section_planes"]["floor"]
    normal = np.asarray(floor["N"], dtype=float)
    pre = read_report(Path(request["previous"]))
    baseline_floor = next(s for s in read_report(Path(pre["measured_joint_file"]))["surfaces"] if s["role"] == "floor")
    # Use the bare backing observed before welding to tell it apart from a bead.
    noise = float(baseline_floor["residual_p90_m"])
    if not np.isfinite(noise) or noise < 0:
        raise ValueError("No valid backing-plane residual is available")
    p2 = read_pass_posture_poses(Path(binding["p2_posture"]["path"]))
    support_by_end = targets["rescan_correction"]["ends"]
    for end, name, wait in (("start", "weld_start", "weld_start_wait"), ("goal", "weld_end", "weld_goal_wait")):
        support = support_by_end[end]
        T = _matrix(targets[f"{end}_tcp_pose_base_mm"])
        tip = (T @ Tw)[:3, 3] / 1000
        above_floor = float(tip @ normal - floor["c"])
        new_height = support["surface_height_m"] - pre_weld_heights[end]
        if (not np.isfinite([above_floor, new_height]).all() or min(above_floor, new_height) <= noise
                or abs(support["aim_lateral_m"] - support["lateral_used_m"]) > surface["options"]["lateral_bin_m"] / 2):
            raise ValueError(f"P2 {end}: wire aim has no supported bead surface above the pre-weld returns "
                             f"(change {1000 * new_height:+.2f} mm)")
        T[:3, 3] /= 1000
        T = W @ C @ T
        start_pose = _tcp(p2["states"][name])
        wait_pose = _tcp(p2["states"][wait])
        support.update(above_backing_mm=1000 * above_floor,
                       above_pre_weld_mm=1000 * new_height,
                       taught_tcp_shift_world_mm=(1000 * (T[:3, 3] - start_pose[:3, 3])).tolist())
        for key, pose in ((name, T), (wait, T @ np.linalg.solve(start_pose, wait_pose))):
            p2["states"][key].update(position_m=pose[:3, 3].tolist(),
                                     orientation_xyzw=matrix_quat(pose[:3, :3]).tolist())
    return dict(schema=REPORT_SCHEMA, status="REVIEW_REQUIRED", frame="World", pass_index=2,
                baseline=binding["baseline"], run=result.parent.name, view=view_check,
                touch_correction=binding.get("touch_correction"),
                registration=estimate["rescan_registration"], ends=support_by_end, states=p2["states"],
                sources=[*binding["sources"], source_record(run / "ends/request.json"),
                         source_record(run / "ends/end_estimate.json"), source_record(run / "ends/measured_joint.json"),
                         source_record(run / "robot/robot_description.urdf"), surface,
                         *measured.get("provenance", {}).get("raw", [])])


def load_p2(result, *, verify_sources=True):
    """Load a fingerprinted P2 result for applying its exact reviewed teaching."""
    record = read_report(result)["p2_correction"]
    path = result.parent / "ends/p2_correction.json"
    _check(record, path)
    report = read_report(path)
    if report["schema"] != REPORT_SCHEMA or report["status"] != "REVIEW_REQUIRED" or report["run"] != result.parent.name:
        raise ValueError("Invalid P2 correction")
    if verify_sources:
        for source in report["sources"]:
            _check(source)
    return path, report
