"""KIRO seam estimate of a direct / local scan (no Hongik server, no robot motion).

Root (pass 1) wire tips = the groove's corner 1 (30 deg bevel x bottom, plane fits over the scanned length) at both
plate ends; passes 2.. = pass 1 + Hongik's planned wire-tip layout (template taken from a successful Hongik estimate,
seam frame per end). Written in the estimate layout the rest of the pipeline reads (<scan>/hongik_estimate:
estimate.json, kiro/pass_<k>.yaml, kiro/pass_<k>_info.yaml, calib_used.json), marked "estimator": "kiro".
"""

from datetime import datetime
import json
import math
from pathlib import Path

import numpy as np
import yaml

from construct_robot.core.groove_estimate import (DEFAULT_SPEC, DEFAULT_TOL, LENGTH_AMBIGUOUS_MM, GrooveEstimateError,
                                                   estimate_groove, estimate_groove_model, estimate_groove_outline,
                                                   fit_ends_to_length, groove_qc, plate_up)
from construct_robot.core.scan_reference import tcp_from_aim

ESTIMATE_DIR = "hongik_estimate"          # the estimate folder name every consumer reads (both estimators)
ENDS = ("start", "goal")


# Groove lengths of the KIRO specimens (operator 2026-11-06: the 200 mm specimen, the large one 380 mm). The estimate
# takes the one nearest to the scanned root line (the job file's length is one more candidate), so either specimen is
# recognised and its exact length drives the end correction and the length check.
# a root line bent more than this (warped plate, e.g. a 3G specimen) is reported: the passes are straight lines
MAX_ROOT_BEND_MM = 1.0
KNOWN_SEAM_LENGTHS_MM = (200.0, 380.0)


def specimen_length_for(measured_mm, spec):
    """The specimen seam length [mm] nearest to a scanned root-line length."""
    candidates = set(KNOWN_SEAM_LENGTHS_MM) | {float(spec["weld_length_mm"])}
    return min(candidates, key=lambda length: abs(length - float(measured_mm)))


def _teaching_dir():
    from construct_robot.application.scan_correction import scan_teaching_dir
    return scan_teaching_dir()


def default_job_path():
    """Hongik's job template (scan_l0 jobs/groove_10T_1G.yaml) or None when scan_l0 is not installed."""
    try:
        import scan_l0
    except ImportError:
        return None
    return Path(scan_l0.__file__).resolve().parent / "jobs" / "groove_10T_1G.yaml"


def specimen_spec(job_path=None):
    """The specimen design from the Hongik job YAML ("specimen", "qc_targets"): (spec, tol, job file). spec holds
    thickness_mm / bevel_angle_deg / root_gap_mm / weld_length_mm (+ length_ambiguous_mm, bevel_side); the defaults
    (the same KIRO specimen) when the file is not readable."""
    spec = dict(DEFAULT_SPEC, length_ambiguous_mm=LENGTH_AMBIGUOUS_MM)
    tol = dict(DEFAULT_TOL)
    path = Path(job_path).expanduser() if job_path else default_job_path()
    try:
        doc = yaml.safe_load(path.read_text())
    except (AttributeError, OSError, yaml.YAMLError):
        return spec, tol, None
    specimen, qc = doc.get("specimen") or {}, doc.get("qc_targets") or {}
    for key in DEFAULT_SPEC:
        if specimen.get(key) is not None:
            spec[key] = float(specimen[key])
    if specimen.get("bevel_side"):
        spec["bevel_side"] = str(specimen["bevel_side"])
    for key in tol:
        if isinstance(qc.get(key), dict) and qc[key].get("tol") is not None:
            tol[key] = float(qc[key]["tol"])
    if isinstance(qc.get("weld_length_mm"), dict) and qc["weld_length_mm"].get("ambiguous") is not None:
        spec["length_ambiguous_mm"] = float(qc["weld_length_mm"]["ambiguous"])
    return spec, tol, str(path)


def check_estimate_length(scan_dir, spec=None):
    """Refuse an estimate (either estimator) whose seam length is off the specimen's by more than the ambiguous
    limit: an end was misread, and targets / a correction from it would carry that error. Estimates without both
    ends are not checked. Returns the length [mm] or None."""
    est = json.loads((Path(scan_dir).expanduser() / ESTIMATE_DIR / "estimate.json").read_text())
    ends = est.get("ends") or {}
    if not all(isinstance(ends.get(k), dict) and ends[k].get("point_m") is not None for k in ("S", "E")):
        return None
    spec = spec or specimen_spec()[0]
    length = float(np.linalg.norm(np.subtract(ends["E"]["point_m"], ends["S"]["point_m"]))) * 1e3
    spec = dict(spec, weld_length_mm=specimen_length_for(length, spec))
    limit = float(spec.get("length_ambiguous_mm", LENGTH_AMBIGUOUS_MM))
    if abs(length - spec["weld_length_mm"]) > limit:
        raise ValueError(f"the estimate's seam is {length:.1f} mm long, the specimen {spec['weld_length_mm']:.0f} mm "
                         f"(more than {limit:.0f} mm off: a plate end was misread) - rescan passing both plate ends")
    return length


def template_path():
    return _teaching_dir() / "hongik_pass_template.yaml"


def _find(doc, key):
    if isinstance(doc, dict):
        if key in doc:
            return doc[key]
        for v in doc.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(doc, list):
        for v in doc:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def build_template_from_hongik(scan_dir, path=None):
    """Hongik's pass layout of a successful Hongik estimate: per pass and end the wire tip relative to pass 1
    (seam frame along / lateral / normal) and its TCP orientation, plus tcp_to_aim."""
    from construct_robot.application.scan_correction import load_estimate_detail
    out_dir = Path(scan_dir).expanduser() / ESTIMATE_DIR
    est = json.loads((out_dir / "estimate.json").read_text())
    if est.get("estimator") == "kiro":
        raise ValueError("the template must come from a Hongik estimate")
    detail = load_estimate_detail(scan_dir)
    frame, p1 = detail["frame"], detail["passes"][0]
    passes = {}
    for row in detail["passes"]:
        passes[int(row["k"])] = {end: {"aim_rel_seam_m": [float(v) for v in frame.to_local(row[f"aim_{end}"] - p1[f"aim_{end}"])],
                                       "orientation_xyzw": [float(v) for v in row[f"quat_{end}"]]} for end in ENDS}
    doc = {"format_version": 1, "source_scan": str(Path(scan_dir).expanduser()),
           "created": datetime.now().isoformat(timespec="seconds"),
           "tcp_to_aim_m": float(detail["passes"][0]["hongik_L_m"]), "bevel_sign_w": int(detail["bevel_sign_w"]),
           "passes": passes}
    out = Path(path or template_path())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(doc, sort_keys=False))
    return doc


def load_template(path=None):
    path = Path(path or template_path())
    if not path.is_file():
        raise ValueError(f"no Hongik pass template ({path}): run one Hongik estimate first")
    return yaml.safe_load(path.read_text())


def _pose_doc(tcp, quat):
    return {"position_m": dict(zip("xyz", (float(v) for v in tcp))),
            "orientation_xyzw": dict(zip("xyzw", (float(v) for v in quat)))}


def uphill_direction(scan_dir):
    """Weld direction ("S->E" / "E->S") that starts at the lower plate end of a standing (3G) scan: S is the end the
    scan visited first, so a scan recorded upward welds S -> E. Raises ValueError when the scan line is level."""
    meta = json.loads((Path(scan_dir).expanduser() / "scan.json").read_text())
    z = []
    for key in ("scan_start_tcp", "scan_end_tcp"):
        pose = meta[key]
        pose = pose if isinstance(pose, dict) else __import__("ast").literal_eval(pose)
        z.append(float(pose["position_m"][2]))
    rise = z[1] - z[0]
    if abs(rise) < 0.05:
        raise ValueError(f"the 3G scan line rises only {rise * 1e3:.0f} mm - not a vertical seam scan")
    return "S->E" if rise > 0 else "E->S"


MAX_MODEL_INTERIOR_DIFFERENCE_MM = 1.0   # 3G: the model root corner vs the interior one, across / normal (reported)


OUTLINE_REFERENCE_MAX_AGE_H = 24.0       # the outer-edge reference must come from this specimen: a recent scan


def outline_reference(scan_dir, max_age_h=OUTLINE_REFERENCE_MAX_AGE_H):
    """The newest earlier 3G estimate (same folder, scanned at most max_age_h before scan_dir) whose specimen model saw
    the bevel plate's outer edge: {"offset_mm", "turn_deg", "bevel_world", "root_gap_mm", "source"} or None."""
    scan_dir = Path(scan_dir).expanduser()

    def stamp(path):
        try:
            return datetime.strptime(path.name[:15], "%Y%m%d-%H%M%S")
        except ValueError:
            return None
    now = stamp(scan_dir)
    for folder in sorted(scan_dir.parent.glob("*_scan"), reverse=True):
        when = stamp(folder)
        if folder == scan_dir or when is None or now is None or when >= now:
            continue
        if (now - when).total_seconds() > max_age_h * 3600.0:
            return None
        try:
            groove = json.loads((folder / ESTIMATE_DIR / "estimate.json").read_text()).get("groove") or {}
        except (OSError, ValueError):
            continue
        edge = groove.get("bevel_plate_edge")
        if edge and groove.get("bevel_world") is not None:
            return {"offset_mm": float(edge["offset_mm"]), "turn_deg": float(edge["turn_deg"]),
                    "bevel_world": [float(v) for v in groove["bevel_world"]],
                    "root_gap_mm": groove.get("root_gap_mm"), "source": folder.name}
    return None


def surface_band_reference(scan_dir):
    """Recent measured groove supplies bevel handedness only, never its position.

    Do not chain inferred-band estimates into new references. Same calibration
    and section are required; the current scan still measures plane/band/ends.
    """
    import hashlib
    from construct_robot.core.scan_calib import same_calib
    scan_dir = Path(scan_dir)
    try:
        now = datetime.strptime(scan_dir.name[:15], "%Y%m%d-%H%M%S")
        used = json.loads((scan_dir / ESTIMATE_DIR / "calib_used.json").read_text())["used"]
    except (OSError, ValueError, KeyError):
        return None
    for folder in sorted(scan_dir.parent.glob("*_scan"), reverse=True):
        try:
            when = datetime.strptime(folder.name[:15], "%Y%m%d-%H%M%S")
            age = (now - when).total_seconds()
            if not 0 < age <= 24*3600:
                continue
            path = folder / ESTIMATE_DIR / "estimate.json"
            data = path.read_bytes()
            est = json.loads(data)
            g = est.get("groove", {})
            old = json.loads((folder / ESTIMATE_DIR / "calib_used.json").read_text())["used"]
            if g.get("method") != "specimen model" or g.get("bevel_side_source") != "groove wall" or not same_calib(used, old):
                continue
            return {"bevel_world": g["bevel_world"], "source": folder.name,
                    "estimate_sha256": hashlib.sha256(data).hexdigest(), "specimen": est.get("specimen", {})}
        except (OSError, ValueError, KeyError):
            continue
    return None


def estimate_groove_3g(points, index, origins, spec, up, log=print, scan_dir=None, optical_frames=None, allow_surface_band=False):
    """3G (standing plate, operator 2026-11-12): the groove from the specimen model (plate tops, opening edges, plate
    ends + the design section), so a hidden groove interior or a root / fill bead in it does not matter. When the
    interior is also readable (bare groove), estimate_groove runs as a check and the difference is reported; when the
    model cannot see the opening edges (e.g. filled to the top) the interior estimate is used if it reads."""
    try:
        g = estimate_groove_model(points, index, origins, spec=spec, up=up, optical_frames=optical_frames)
    except GrooveEstimateError as model_error:
        log(f"specimen model: {model_error} - trying the groove interior")
        try:
            g = estimate_groove(points, index, origins, spec=spec, up=up)
        except GrooveEstimateError as interior_error:
            # beads cover the opening: the bevel plate's outline + the outer-edge offset of an earlier scan
            reference = outline_reference(scan_dir) if scan_dir is not None else None
            try:
                if reference is None:
                    raise GrooveEstimateError("no earlier measured outer-edge reference")
                g = estimate_groove_outline(points, index, origins, reference=reference, optical_frames=optical_frames,
                                            spec=spec, up=up)
                log(f"opening covered: groove from plate outline, reference {reference['source']}")
                return g
            except GrooveEstimateError as outline_error:
                errors = f"model: {model_error}; interior: {interior_error}; outline: {outline_error}"
                if not allow_surface_band or scan_dir is None:
                    raise GrooveEstimateError(errors) from None
                from construct_robot.core.surface_band_estimate import estimate_surface_band
                ref = surface_band_reference(scan_dir)
                if ref is None:
                    raise GrooveEstimateError(errors + "; cap band: no compatible measured reference") from None
                for key in ("thickness_mm", "root_gap_mm", "bevel_angle_deg"):
                    if abs(float(ref['specimen'].get(key, float('inf'))) - float(spec[key])) > 1e-6:
                        raise GrooveEstimateError(errors + "; cap band: reference section differs") from None
                log("opening/outline unavailable - locating continuous surface band for P3 only")
                try:
                    g = estimate_surface_band(points, index, origins, reference=ref, spec=spec, up=up)
                except GrooveEstimateError as band_error:
                    raise GrooveEstimateError(errors + f"; {band_error}") from None
                g["fallback_reasons"] = errors
                log(f"cap band: {g['surface_band']['coverage']:.0%} coverage, centre RMS "
                    f"{g['surface_band']['centre_rms_mm']:.2f} mm; hidden section uses design, not measured")
                return g
        g["method"] = "groove interior (the specimen model failed)"
        return g
    edge = g.get("bevel_plate_edge")
    log("bevel plate outer edge: " + (f"{edge['offset_mm']:.2f} mm from the root line ({edge['turn_deg']:+.2f} deg, rms "
                                      f"{edge['rms_mm']:.2f}) - the reference once beads cover the opening" if edge else
                                      "not in view (a covered opening cannot be located from this scan pose)"))
    log(f"specimen model: opening {g['opening_mm']:.2f} mm (root gap {g['root_gap_mm']:.2f}) from "
        f"{g['edge_profiles']} edge profiles (rms {g['edge_rms_mm'][0]:.2f} / {g['edge_rms_mm'][1]:.2f} mm, "
        f"{min(g['edge_coverage']) * 100:.0f} % of the seam), bevel side {g['bevel_side']} ({g['bevel_side_source']}), "
        f"seam {g['scan_skew_deg']:.2f} deg off the scan line")
    try:
        interior = estimate_groove(points, index, origins, spec=spec, up=up)
    except GrooveEstimateError as error:
        g["interior_check"] = f"not readable ({error})"
        log(f"groove interior not readable (bead / hidden): {error} - the model alone")
        return g
    frame = np.c_[g["u"], g["w"], g["n"]]
    # along the seam both read the plate ends alike; the corner line across / normal is what the model replaces
    diff = {end: ((np.asarray(g[f"corner1_{end}"]) - np.asarray(interior[f"corner1_{end}"])) @ frame * 1e3)
            for end in ("S", "E")}
    across = max(abs(float(d[1])) for d in diff.values())
    normal = max(abs(float(d[2])) for d in diff.values())
    g["interior_check"] = {end: [round(float(v), 2) for v in d] for end, d in diff.items()}
    g["interior_root_gap_mm"] = interior.get("root_gap_mm")
    log(f"groove interior check: model - interior root corner (along, across, normal) S "
        f"{g['interior_check']['S']} E {g['interior_check']['E']} mm" +
        (f" - WARNING: more than {MAX_MODEL_INTERIOR_DIFFERENCE_MM:.0f} mm apart (the model is used)"
         if max(across, normal) > MAX_MODEL_INTERIOR_DIFFERENCE_MM else ""))
    return g


def run_kiro_estimate(scan_dir, *, weld_direction="E->S", calib_path=None, log=print, template=None, allow_surface_band=False):
    """Estimate one scan and write the estimate files; returns a report like run_hongik_estimate's RESULT."""
    from construct_robot.core.scan_calib import calib_matrix, rebase_optical, rebase_points, same_calib
    from construct_robot.io.scan_calib import default_calib_path, load_calib_pose, recorded_calib
    scan_dir = Path(scan_dir).expanduser()
    out = scan_dir / ESTIMATE_DIR
    (out / "kiro").mkdir(parents=True, exist_ok=True)
    (out / "estimate.json").unlink(missing_ok=True)
    data = np.load(scan_dir / "scan.npz")
    points = np.asarray(data["points_world_m"], float)
    index = np.asarray(data["points_frame_index"], int)
    T = np.asarray(data["T_world_optical"], float)
    used = load_calib_pose(calib_path or default_calib_path())
    rec = recorded_calib(scan_dir)
    rebased = rec is not None and not same_calib(rec, used)
    if rebased:
        T_new = rebase_optical(T, calib_matrix(rec["xyz"], rec["rpy"]), calib_matrix(used["xyz"], used["rpy"]))
        points = rebase_points(points, index, T, T_new)
        T = T_new
        log(f"recording re-based to the calib {used['file']}")
    (out / "calib_used.json").write_text(json.dumps({"used": used, "recorded": rec, "rebased": bool(rebased)}, indent=1))
    spec, tol, job = specimen_spec()
    log(f"KIRO estimate: {len(points)} points, {len(T)} profiles - specimen {spec['thickness_mm']:.0f}T bevel "
        f"{spec['bevel_angle_deg']:.0f} deg gap {spec['root_gap_mm']:.1f} length {spec['weld_length_mm']:.0f} mm "
        f"({job or 'defaults'}) - fitting the groove...")
    up = plate_up(T[:, :3, 2], points)
    if abs(up[2]) < 0.7:
        g = estimate_groove_3g(points, index, T[:, :3, 3], spec, up, log, scan_dir=scan_dir, optical_frames=T,
                               allow_surface_band=allow_surface_band)
    else:
        g = estimate_groove(points, index, T[:, :3, 3], spec=spec, up=up)
    spec = dict(spec, weld_length_mm=specimen_length_for(g["length_mm"], spec))
    log(f"specimen: the {spec['weld_length_mm']:.0f} mm groove (scanned root line {g['length_mm']:.1f} mm)")
    qc = groove_qc(g, spec, tol)
    log(f"groove: {g['sections']} sections, bevel side {g['bevel_side']}, scan line {g['scan_skew_deg']:.1f} deg off "
        "the seam")
    bend = g["root_line_bend_mm"]
    log(f"root line straightness: {bend['max_mm']:.2f} mm off a straight line (lateral {bend['lateral_mm']:.2f}, "
        f"height {bend['height_mm']:.2f})" + (f" - WARNING: the seam is bent; the straight passes miss its middle by "
                                             f"up to {bend['max_mm']:.1f} mm"
                                             if bend["max_mm"] > MAX_ROOT_BEND_MM else ""))
    for row in qc:
        state = "not measured" if row["ok"] is None else "OK" if row["ok"] else "OUT OF TOLERANCE"
        measured = "-" if row["measured"] is None else f"{row['measured']:.2f}"
        log(f"  {row['name']}: {measured} (design {row['design']:.1f} +/- {row['tol']:.1f}) {state}")
    length_off = g["length_mm"] - spec["weld_length_mm"]
    if abs(length_off) > spec["length_ambiguous_mm"]:
        raise GrooveEstimateError(f"seam length {g['length_mm']:.1f} mm, the specimen is {spec['weld_length_mm']:.0f} mm"
                                  ": a plate end was not read - rescan passing both plate ends")
    # the specimen length is known exactly: both ends read inward alike -> symmetric end correction
    g = fit_ends_to_length(g, spec["weld_length_mm"])
    log(f"seam length {g['length_scanned_mm']:.2f} mm scanned -> {g['length_mm']:.2f} mm "
        f"(each end {g['end_correction_mm']:+.2f} mm along the seam)")
    template = template or load_template()
    L = float(template["tcp_to_aim_m"])
    u, w, n = g["u"], g["w"], g["n"]
    bevel_sign = -1 if g["bevel_side"] == "left" else 1
    # S = the end the scan visited first; KIRO welds E -> S by default (start = E, goal = S)
    ends_point = {"S": g["corner1_S"], "E": g["corner1_E"]}
    start_end, goal_end = ("E", "S") if weld_direction == "E->S" else ("S", "E")
    root = {"start": ends_point[start_end], "goal": ends_point[goal_end]}
    passes_report = []
    for k_str, ends in sorted(template["passes"].items(), key=lambda kv: int(kv[0])):
        k = int(k_str)
        aims, poses = {}, {}
        for end in ENDS:
            rel = np.asarray(ends[end]["aim_rel_seam_m"], float)
            aim = root[end] + rel[0] * u + rel[1] * w + rel[2] * n
            q = ends[end]["orientation_xyzw"]
            aims[end] = [float(v) for v in aim]
            poses[f"current_{end}"] = _pose_doc(tcp_from_aim(aim, q, L), q)
        (out / "kiro" / f"pass_{k}.yaml").write_text(yaml.safe_dump({"pass": k, **poses}, sort_keys=False))
        info = {"derived": {"role": "root" if k == 1 else "fill" if k < len(template["passes"]) else "cap",
                            "estimator": "kiro", "frames": {"tcp_frame": "right_manipulator_ee_point",
                                                            "tcp_to_aim_point_mm": L * 1e3, "aim_point_World_m": aims}}}
        (out / "kiro" / f"pass_{k}_info.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
        passes_report.append({"pass": k, "aim_start_mm": [v * 1e3 for v in aims["start"]],
                              "aim_goal_mm": [v * 1e3 for v in aims["goal"]]})
    estimate = {"estimator": "kiro", "u": [float(v) for v in u], "n_plate": [float(v) for v in n],
                "bevel_sign_w": bevel_sign, "weld_direction": weld_direction,
                "ends": {name: {"point_m": [float(v) for v in p], "sigma_m": g["end_resolution_mm"] * 1e-3,
                                "two_sided": True} for name, p in ends_point.items()},
                "groove": {k: (v if not isinstance(v, np.ndarray) else [float(x) for x in v]) for k, v in g.items()
                           if k not in ("u", "w", "n") and not k.startswith("corner") and k not in ("S", "E")},
                "corner2": {name: [float(v) for v in g[f"corner2_{name}"]] for name in ("S", "E") if f"corner2_{name}" in g},
                "template": template.get("source_scan"), "specimen": spec, "specimen_job": job, "qc": qc}
    (out / "estimate.json").write_text(json.dumps(estimate, indent=1, default=str))
    return {"status": "OK", "estimator": "kiro", "scan_dir": str(scan_dir), "out_dir": str(out),
            "ends": {name: {"point_mm": [v * 1e3 for v in p], "sigma_mm": g["end_resolution_mm"], "two_sided": True}
                     for name, p in ends_point.items()},
            "groove": estimate["groove"], "qc": qc, "passes": passes_report, "weld_direction": weld_direction}


# ---- centred scan traverse: the laser straight down over the groove centre, the line across the seam -----------

def _mat_quat(R):
    import math
    t = np.trace(R)
    if t > 0:
        s = 0.5 / math.sqrt(t + 1.0)
        return np.array([(R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s, 0.25 / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (R[j, i] + R[i, j]) / s
    q[k] = (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def centred_scan_poses(scan_dir, margin_m=0.030, standoff_m=None):
    """Scan start / end TCP poses (C / D) from a scan's estimate: optical axis along -plate normal through the groove
    centre (root corner + half the root gap toward the 90 deg face), laser line across the seam (sign kept), the same
    standoff as that scan (or standoff_m above the groove bottom), margin_m before the S end / past the E end.
    Returns {"C": (position, quat), "D": (position, quat), "standoff_m", "length_m"}."""
    from construct_robot.core.scan_reference import quat_matrix
    scan_dir = Path(scan_dir).expanduser()
    est = json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
    meta = json.loads((scan_dir / "scan.json").read_text())
    start = meta["scan_start_tcp"]
    start = start if isinstance(start, dict) else __import__("ast").literal_eval(start)
    T = np.asarray(np.load(scan_dir / "scan.npz")["T_world_optical"], float)
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    w = np.cross(n, u)
    S, E = (np.asarray(est["ends"][k]["point_m"], float) for k in ("S", "E"))
    length = float((E - S) @ u)
    T_tcp = np.eye(4)
    T_tcp[:3, :3] = quat_matrix(start["orientation_xyzw"])
    T_tcp[:3, 3] = start["position_m"]
    T_tcp_opt = np.linalg.inv(T_tcp) @ T[0]                       # the recording starts standing at C
    standoff = float((T[0][:3, 3] - S) @ n) if standoff_m is None else float(standoff_m)
    gap = float((est.get("groove") or {}).get("root_gap_mm") or 5.0) * 1e-3
    toward_vertical = 1.0 if int(est.get("bevel_sign_w", -1)) < 0 else -1.0   # bevel on -w -> 90 deg face on +w
    x = w if T[0][:3, 0] @ w > 0 else -w
    z = -n
    R = np.c_[x, np.cross(z, x), z]
    poses = {}
    for name, a in (("C", -margin_m), ("D", length + margin_m)):
        T_opt = np.eye(4)
        T_opt[:3, :3] = R
        T_opt[:3, 3] = S + u * a + w * (toward_vertical * gap / 2.0) + n * standoff
        T_new = T_opt @ np.linalg.inv(T_tcp_opt)
        poses[name] = (T_new[:3, 3], _mat_quat(T_new[:3, :3]))
    poses.update(standoff_m=standoff, length_m=length)
    return poses


def groove_centre_probe_offset(scan_dir, k=1, up=(0.0, 0.0, 1.0)):
    """World offset [m] from pass k's START aim to the groove centre at the start end (root corner + half the root
    gap toward the 90 deg face), across the seam and perpendicular to the start touch's search axis `up` (1G World
    +Z: horizontal; 3G World +Y: in the World XZ plane): the start touch probes the flat groove bottom there.
    None for an estimate without the groove ends (not the KIRO estimator)."""
    from construct_robot.application.scan_correction import load_estimate_detail
    scan_dir = Path(scan_dir).expanduser()
    est = json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
    if est.get("estimator") != "kiro" or "ends" not in est:
        return None
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    w = np.cross(n, u)
    gap = float((est.get("groove") or {}).get("root_gap_mm") or 5.0) * 1e-3
    toward_vertical = 1.0 if int(est.get("bevel_sign_w", -1)) < 0 else -1.0
    start_end = "E" if est.get("weld_direction", "E->S") == "E->S" else "S"
    centre = np.asarray(est["ends"][start_end]["point_m"], float) + w * (toward_vertical * gap / 2.0)
    aim = next(r for r in load_estimate_detail(scan_dir)["passes"] if r["k"] == k)["aim_start"]
    up = np.asarray(up, float) / np.linalg.norm(up)
    across = w - (w @ up) * up
    across /= np.linalg.norm(across)
    return across * float((centre - aim) @ across)


# 3G fill (P2) aim (operator 2026-11-12 20:3x): the bevel face / previous bead intersection (the bead's bevel-side
# toe) from the rescan section near each plate end (core.bevel_toe). The wire centre sits TOE_WIRE_OFFSET_M wall-ward
# of the toe, on the bead surface. Unreadable section: a place inside the groove (FILL_FALLBACK_*: near the bevel root,
# 5 mm up) that the start touch then finishes.
# 0.7 mm (the wire side on the face) + 0.85 mm scan bias: operator 2026-11-12 20:48, the P2 touch correction of the
# 20:44 rescan moved P2 +0.91 / +0.80 mm toward the wall and the result was right; the real scenario has no touch
# correction (scan + Traverse only), so the scan-only aim carries that bias. Previous value 0.0007.
TOE_WIRE_OFFSET_M = 0.00155
TOE_WINDOW_M = (0.003, 0.033)              # along, from the plate end inward
FILL_FALLBACK_FROM_BEVEL_ROOT_M = 0.0015
FILL_FALLBACK_HEIGHT_M = 0.005


def estimate_points(scan_dir):
    """The scan's points in World, re-based to the calib its estimate used (calib_used.json), as the estimate saw
    them."""
    from construct_robot.core.scan_calib import calib_matrix, rebase_optical, rebase_points, same_calib
    from construct_robot.io.scan_calib import recorded_calib
    scan_dir = Path(scan_dir).expanduser()
    data = np.load(scan_dir / "scan.npz")
    points = np.asarray(data["points_world_m"], float)
    index = np.asarray(data["points_frame_index"], int)
    T = np.asarray(data["T_world_optical"], float)
    used_path = scan_dir / ESTIMATE_DIR / "calib_used.json"
    used = json.loads(used_path.read_text()).get("used") if used_path.is_file() else None
    rec = recorded_calib(scan_dir)
    if used is not None and rec is not None and not same_calib(rec, used):
        T_new = rebase_optical(T, calib_matrix(rec["xyz"], rec["rpy"]), calib_matrix(used["xyz"], used["rpy"]))
        points = rebase_points(points, index, T, T_new)
    return points


def fill_aim_3g(scan_dir, end, design_aim, points=None):
    """(wire-tip aim, info) of a 3G fill pass end: on the previous bead at the bevel face (its toe), the along-seam
    place of design_aim kept. info: method "bevel_bead_toe" | "groove_fallback", toe / aim across + height (mm from
    the wall-root corner), reason."""
    from construct_robot.core.bevel_toe import bevel_toe, section_profile, surface_height_at
    scan_dir = Path(scan_dir).expanduser()
    est = json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
    corners = est.get("corner2") or {}
    if (est.get("estimator") != "kiro" or not all(k in corners for k in ("S", "E"))
            or "root_gap_mm" not in (est.get("groove") or {})):
        return np.asarray(design_aim, float), {"method": "design_layout",
                                               "reason": "no complete KIRO wall-root corners S/E in this estimate"}
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    w = np.cross(n, u) * (1.0 if int(est.get("bevel_sign_w", 1)) > 0 else -1.0)      # toward the bevel
    start_key = "S" if str(est.get("weld_direction", "S->E")).startswith("S") else "E"
    key = start_key if end == "start" else ("E" if start_key == "S" else "S")
    other = "E" if key == "S" else "S"
    origin = np.asarray(est["corner2"][key], float)
    inward = 1.0 if float((np.asarray(est["corner2"][other], float) - origin) @ u) > 0 else -1.0
    gap = float(est["groove"]["root_gap_mm"]) * 1e-3
    along = float((np.asarray(design_aim, float) - origin) @ u)
    pts = estimate_points(scan_dir) if points is None else points
    window = tuple(sorted(inward * v for v in TOE_WINDOW_M))
    centres, heights = section_profile(pts, origin, u, w, n, window, (-0.001, gap + 0.008))
    toe, reason = bevel_toe(centres, heights, gap)
    if toe is not None:
        across = toe[0] - TOE_WIRE_OFFSET_M
        height = surface_height_at(centres, heights, across)       # the wire tip on the bead surface there
        height = toe[1] if height is None else height
        method = "bevel_bead_toe"
    else:
        across, height, method = gap + FILL_FALLBACK_FROM_BEVEL_ROOT_M, FILL_FALLBACK_HEIGHT_M, "groove_fallback"
    aim = origin + u * along + w * across + n * height
    info = {"method": method, "reason": reason, "aim_across_mm": across * 1e3, "aim_height_mm": height * 1e3,
            "gap_mm": gap * 1e3}
    if toe is not None:
        info.update(toe_across_mm=toe[0] * 1e3, toe_height_mm=toe[1] * 1e3)
    return aim, info


# 3G cap (P3) aim: operator 2026-11-13 requested the weave centre at the opening centre,
# replacing the previous 75% position toward the bevel. Wire
# tip CAP_ABOVE_TOP_M above the plate top (taught 10.95 / 11.00 mm above the root floor = top + 1.0). The groove may be
# full: its place comes from the estimate (specimen outline when the opening is covered). Along the seam each end
# moves inward past a defect at the plate end (the 21:44 P2 start: 2-4.5 mm low for ~12 mm; the end crater) - to
# where the surface under the aim is back at the pass's own level (taught start 14.3 mm in, end 5.4 mm in).
CAP_ACROSS_OPENING_FRACTION = 0.5
CAP_ABOVE_TOP_M = 0.001
CAP_SOUND_TOLERANCE_M = 0.0006         # surface no more than this below the seam's median level = sound
CAP_SOUND_RUN_M = 0.003                # ... over this along-seam run
CAP_MAX_END_INSET_M = 0.025            # never more than this inward (beyond: the design end, logged)
CAP_SOUND_EXTRA_M = 0.001              # start this far past the first sound bin
CAP_MIN_END_INSET_M = 0.0015           # at least this far inside the plate end (the wire inside; replaces the
                                       # four_pass_adjustment end shifts for the cap)


def _groove_end_frame(est, end):
    """(origin wall-root corner, u, w toward the bevel, n, inward sign along u, seam length) at a pass end."""
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    w = np.cross(n, u) * (1.0 if int(est.get("bevel_sign_w", 1)) > 0 else -1.0)
    gap = float(est["groove"]["root_gap_mm"]) * 1e-3

    def corner(key):
        if all(k in (est.get("corner2") or {}) for k in ("S", "E")):
            return np.asarray(est["corner2"][key], float)
        return np.asarray(est["ends"][key]["point_m"], float) - w * gap
    start_key = "S" if str(est.get("weld_direction", "S->E")).startswith("S") else "E"
    key = start_key if end == "start" else ("E" if start_key == "S" else "S")
    origin, other = corner(key), corner("E" if key == "S" else "S")
    inward = 1.0 if float((other - origin) @ u) > 0 else -1.0
    return origin, u, w, n, inward, abs(float((other - origin) @ u))


def cap_aim_3g(scan_dir, end, design_aim, points=None):
    """(wire-tip aim, info) of the 3G cap end: across = CAP_ACROSS_OPENING_FRACTION of the opening from the wall, CAP_
    ABOVE_TOP_M above the plate top, along = the design end moved inward past an end defect of the surface."""
    scan_dir = Path(scan_dir).expanduser()
    est = json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
    if est.get("estimator") != "kiro" or "root_gap_mm" not in (est.get("groove") or {}):
        return np.asarray(design_aim, float), {"method": "design_layout",
                                               "reason": "no KIRO groove in this estimate"}
    origin, u, w, n, inward, length = _groove_end_frame(est, end)
    gap = float(est["groove"]["root_gap_mm"]) * 1e-3
    depth = float(est["groove"].get("depth_mm") or 10.0) * 1e-3
    bevel = math.radians(float(est["groove"].get("bevel_deg_from_vertical") or 30.0))
    opening = gap + depth * math.tan(bevel)
    across = CAP_ACROSS_OPENING_FRACTION * opening
    height = depth + CAP_ABOVE_TOP_M
    along_design = max(CAP_MIN_END_INSET_M,
                       float((np.asarray(design_aim, float) - origin) @ u) * inward)   # inward distance
    along, reason = along_design, "design end"
    pts = estimate_points(scan_dir) if points is None else points
    if len(pts):
        X = (np.asarray(pts, float) - origin) @ np.c_[u, w, n]
        X[:, 0] *= inward
        near = np.abs(X[:, 1] - across) < 0.001
        # Select this strip once, not once per 1 mm bin over the entire cloud.
        # Keep the original point order and bin/median rules unchanged.
        strip = X[near]
        bins = np.arange(0.0, length, 0.001)
        level = np.full(len(bins), np.nan)
        index = np.floor(strip[:, 0] / 0.001).astype(int)
        for i in range(len(bins)):
            h = strip[index == i, 2]
            if len(h) >= 5:
                level[i] = float(np.median(h))
        middle = (bins > 0.03) & (bins < length - 0.03) & np.isfinite(level)
        if middle.sum() > 20:
            bulk = float(np.median(level[middle]))
            run = int(round(CAP_SOUND_RUN_M / 0.001))
            # only an under-filled (low) surface is a defect; a convex end of the bead below is not
            sound = np.isfinite(level) & (level >= bulk - CAP_SOUND_TOLERANCE_M)
            first = next((i for i in range(len(bins) - run) if sound[i:i + run].all()), None)
            if first is not None:
                # This value is also written into pass YAML metadata: keep a
                # Python float (SafeDumper cannot represent numpy.float64).
                inset = float(bins[first]) + CAP_SOUND_EXTRA_M
                if inset > CAP_MAX_END_INSET_M:
                    reason = f"end defect reaches {inset * 1e3:.0f} mm in (limit {CAP_MAX_END_INSET_M * 1e3:.0f}): design end"
                elif inset > along_design:
                    along, reason = inset, f"moved {(inset - along_design) * 1e3:.1f} mm inward past an end defect"
                else:
                    reason = "sound surface at the end"
        else:
            reason = "surface under the aim unreadable: design end"
    aim = origin + u * (inward * along) + w * across + n * height
    return aim, {"method": "cap_rule", "reason": reason, "aim_across_mm": across * 1e3, "aim_height_mm": height * 1e3,
                 "end_inset_mm": along * 1e3, "opening_mm": opening * 1e3}


def to_groove_centre(scan_dir, point, bevel_bias_m=0.0, from_bevel_corner_m=None):
    """`point` moved across the seam (in the plate plane) onto the groove centre line (root corner line + half the
    root gap toward the 90 deg face), then bevel_bias_m back toward the bevel - or, with from_bevel_corner_m, onto
    the line that far from the bevel root corner toward the 90 deg face (independent of the scanned gap, which the
    90 deg face can hide in 3G); its along-seam position and height are kept. None for an estimate without the
    groove ends (not the KIRO estimator)."""
    scan_dir = Path(scan_dir).expanduser()
    est = json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
    if est.get("estimator") != "kiro" or "ends" not in est:
        return None
    u, n = np.asarray(est["u"], float), np.asarray(est["n_plate"], float)
    w = np.cross(n, u)
    gap = float((est.get("groove") or {}).get("root_gap_mm") or 5.0) * 1e-3
    toward_vertical = 1.0 if int(est.get("bevel_sign_w", -1)) < 0 else -1.0
    across = gap / 2.0 - float(bevel_bias_m) if from_bevel_corner_m is None else float(from_bevel_corner_m)
    centre = np.asarray(est["ends"]["S"]["point_m"], float) + w * (toward_vertical * across)
    point = np.asarray(point, float)
    return point + w * float((centre - point) @ w)
