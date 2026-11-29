"""KIRO seam estimate of a direct / local scan (no Hongik server, no robot motion).

Root (pass 1) wire tips = the groove's corner 1 (30 deg bevel x bottom, plane fits over the scanned length) at both
plate ends; passes 2.. = pass 1 + Hongik's planned wire-tip layout (template taken from a successful Hongik estimate,
seam frame per end). Written in the estimate layout the rest of the pipeline reads (<scan>/hongik_estimate:
estimate.json, kiro/pass_<k>.yaml, kiro/pass_<k>_info.yaml, calib_used.json), marked "estimator": "kiro".
"""

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from construct_robot.core.groove_estimate import (DEFAULT_SPEC, DEFAULT_TOL, LENGTH_AMBIGUOUS_MM,
                                                   GrooveEstimateError, bare_plate_surface, estimate_groove,
                                                   estimate_groove_model, estimate_groove_outline, fit_ends_to_length,
                                                   groove_qc, plate_up, register_length_at_weld_start)
from construct_robot.core.scan_reference import SeamFrame, tcp_from_aim, torch_axis, world_bevel_axis
from construct_robot.io.scan_cloud import recorded_world_points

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
    design_length = (est.get("specimen") or {}).get("weld_length_mm") if flat_plate_metadata(scan_dir) else None
    spec = dict(spec, weld_length_mm=design_length if design_length is not None else specimen_length_for(length, spec))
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


def estimate_groove_3g(points, index, origins, spec, up, log=print, scan_dir=None, optical_frames=None,
                       allow_surface_band=False, locked_bevel_world=None):
    """3G (standing plate, operator 2026-11-12): the groove from the specimen model (plate tops, opening edges, plate
    ends + the design section), so a hidden groove interior or a root / fill bead in it does not matter. When the
    interior is also readable (bare groove), estimate_groove runs as a check and the difference is reported; when the
    model cannot see the opening edges (e.g. filled to the top) the interior estimate is used if it reads."""
    try:
        g = estimate_groove_model(points, index, origins, spec=spec, up=up, optical_frames=optical_frames,
                                  locked_bevel_world=locked_bevel_world)
    except GrooveEstimateError as model_error:
        log(f"specimen model: {model_error} - trying the groove interior")
        try:
            g = estimate_groove(points, index, origins, spec=spec, up=up, locked_bevel_world=locked_bevel_world)
        except GrooveEstimateError as interior_error:
            # beads cover the opening: the bevel plate's outline + the outer-edge offset of an earlier scan
            reference = outline_reference(scan_dir) if scan_dir is not None else None
            try:
                if reference is None:
                    raise GrooveEstimateError("no earlier measured outer-edge reference")
                if locked_bevel_world is not None and float(locked_bevel_world @ reference["bevel_world"]) <= 0.0:
                    raise GrooveEstimateError("the outer-edge reference is on the opposite side of the locked bevel")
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
                if locked_bevel_world is not None and float(locked_bevel_world @ ref["bevel_world"]) <= 0.0:
                    raise GrooveEstimateError(errors + "; cap band: reference bevel is on the opposite side") from None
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
        interior = estimate_groove(points, index, origins, spec=spec, up=up, locked_bevel_world=locked_bevel_world)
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


def _bevel_world(estimate):
    frame = SeamFrame.from_estimate(estimate["u"], estimate["n_plate"])
    return float(estimate["bevel_sign_w"]) * frame.w


def estimate_post_weld(points, index, optical, spec, up, previous_scan, *, cap_pass=None, log=print,
                       locked_bevel_world=None, recover_exposed_lip=False):
    """Register the existing specimen design to the features visible after this pass."""
    previous, raw = {}, None
    if previous_scan is not None:
        previous_scan = Path(previous_scan).expanduser()
        raw = (previous_scan / ESTIMATE_DIR / "estimate.json").read_bytes()
        previous = json.loads(raw)
    if previous_scan is None and (locked_bevel_world is None or cap_pass is not None):
        raise ValueError("홈 입구 스캔에는 베벨 방향을 지정하세요. 캡 스캔에는 이전 스캔이 필요합니다.")
    previous_design = previous.get("specimen") or {}
    spec = {**spec, **{key: float(previous_design[key]) for key in ("thickness_mm", "root_gap_mm", "bevel_angle_deg")
                      if key in previous_design}}
    bevel_world = _bevel_world(previous) if locked_bevel_world is None else locked_bevel_world
    origins = optical[:, :3, 3]

    def fit_section(normal, *, recover=False):
        if cap_pass is None:
            return estimate_groove_model(points, index, origins, spec=spec, up=normal, optical_frames=optical,
                                         reference_bevel_world=bevel_world, locked_bevel_world=locked_bevel_world,
                                         use_design_section=True, recover_exposed_lip=recover)
        from construct_robot.core.surface_band_estimate import estimate_surface_band

        reference = {"bevel_world": bevel_world.tolist(), "source": previous_scan.name,
                     "estimate_sha256": hashlib.sha256(raw).hexdigest()}
        return estimate_surface_band(points, index, origins, reference=reference, spec=spec, up=normal, cap_pass=cap_pass)

    try:
        g = fit_section(up)
    except GrooveEstimateError as initial_error:
        if abs(up[2]) <= 0.7 or cap_pass not in (None, 4):
            raise
        # With a tilted 1G coupon, a horizontal seed can follow the fixture past the plate ends.
        fitted_up = plate_up(optical[:, :3, 2], points, fit_horizontal=True)
        if np.allclose(fitted_up, up) and not recover_exposed_lip:
            raise
        log(f"post-weld fit retry with a measured plate normal: {initial_error}")
        try:
            g = fit_section(fitted_up, recover=recover_exposed_lip)
        except GrooveEstimateError as retry_error:
            raise GrooveEstimateError(f"{initial_error}; measured plate normal retry: {retry_error}") from None
        g["plate_plane_initialization"] = "measured_normal_retry"
    if cap_pass is None:
        feature = g.get("registration_anchor", "opening_edges")
        if g["bevel_world"] @ bevel_world < 0.0:
            log(f"post-weld bevel side changed to {g['bevel_side']} · groove wall votes {g['bevel_side_votes']}")
        if fit := g.get("exposed_lip_fit"):
            log(f"P3 정합 기준 · {'베벨' if feature == 'bevel_top' else '수직벽'} 윗모서리 · "
                f"RMS {fit['rms_mm']:.2f} mm · 길이 커버리지 {fit['coverage']:.0%}")
        else:
            log(f"post-weld registration on plate-top edges: {min(g['edge_coverage']):.0%} coverage · "
                f"design opening {g['opening_mm']:.2f} mm")
    else:
        feature = "bead_edges"
        log(f"post-weld P{cap_pass} bead edges: {g['surface_band']['median_width_mm']:.2f} mm · "
            f"{g['surface_band']['coverage']:.0%} coverage")
    if previous_scan is not None:
        g["post_weld_reference_scan"] = str(previous_scan.resolve())
    g["post_weld_feature"] = feature
    if length := previous_design.get("weld_length_mm"):
        g["reference_weld_length_mm"] = float(length)
    return g


BARE_PLATE_STAGES = ("plate_reference_initial", "plate_reference_correction", "plate_initial", "plate_correction")


# After a weld the goal end of one plate top can stay unread (bead / melted corner / spatter at the end; operator
# 2026-11-29: after P1 367.9 mm with the two plates' goal ends 15.5 mm apart, after P2 359.5 mm with 33 mm apart while
# the bevel plate still read 376 mm). The passes are placed from the weld START, so such a scan is used when the START
# end is sound and the plate read farther at the GOAL end is within the length tolerance of the design.
POST_WELD_GOAL_END_SHORTFALL_MM = 40.0     # never more than this short on the mean of the two plates
POST_WELD_START_END_STAGGER_MM = 2.0


def post_weld_goal_end_short(groove, length_off_mm, weld_direction, tolerance_mm=LENGTH_AMBIGUOUS_MM):
    """True when a post-weld plate scan is short only at its GOAL end: START ends of both plates agree, and the plate
    read farther at the goal is within tolerance_mm of the design (length_off_mm: the two plates' mean - design)."""
    sides = groove.get("end_side_difference_mm")
    if sides is None or weld_direction not in ("S->E", "E->S") or not -POST_WELD_GOAL_END_SHORTFALL_MM <= length_off_mm < 0:
        return False
    sides = np.abs(np.asarray(sides, float))
    start, goal = (1, 0) if weld_direction == "E->S" else (0, 1)
    if not (sides.shape == (2,) and np.isfinite(sides).all() and sides[start] <= POST_WELD_START_END_STAGGER_MM
            and sides[goal] > sides[start]):
        return False
    longer_plate_off = length_off_mm + .5 * (sides[goal] + sides[start])
    return bool(abs(longer_plate_off) <= tolerance_mm)


def plate_length_mm(value, *, reference=None):
    try:
        length = float(value)
    except (ValueError, TypeError):
        length = float("nan")
    if not math.isfinite(length) or length <= 0:
        raise ValueError("시편 설계 길이(mm)에 양수를 입력하세요.")
    if reference is not None and length != reference:
        raise ValueError(f"현재 기준은 {reference:g} mm입니다. {length:g} mm 시편의 기준 스캔을 먼저 저장하세요.")
    return length


def flat_plate_metadata(scan_dir):
    meta = Path(scan_dir) / "scan.json"
    if not meta.is_file():
        return {}
    scan = json.loads(meta.read_text())
    stage = scan.get("purpose") or ""
    return scan if scan.get("task") == "1G" and stage.startswith("plate_") else {}


def is_bare_plate_scan(scan_dir):
    return flat_plate_metadata(scan_dir).get("purpose") in BARE_PLATE_STAGES


def run_kiro_estimate(scan_dir, *, weld_direction="E->S", calib_path=None, log=print, template=None,
                      allow_surface_band=False, check_coverage=False, post_weld_reference=None, cap_pass=None,
                      bevel_reference=None, bevel_direction=None, post_weld_opening=False):
    """Estimate one scan and write the estimate files; returns a report like run_hongik_estimate's RESULT."""
    from construct_robot.core.scan_calib import calib_matrix, rebase_optical, rebase_points, same_calib
    from construct_robot.io.scan_calib import default_calib_path, load_calib_pose, recorded_calib
    if bevel_reference is not None and bevel_direction is not None:
        raise ValueError("provide one bevel direction source")
    locked_bevel_world = world_bevel_axis(bevel_direction) if bevel_direction is not None else None
    if post_weld_opening and (locked_bevel_world is None or cap_pass is not None):
        raise ValueError("용접 후 홈 입구 스캔에는 World 베벨 방향을 지정하세요.")
    post_weld = post_weld_opening or post_weld_reference is not None
    scan_dir = Path(scan_dir).expanduser()
    out = scan_dir / ESTIMATE_DIR
    spec, tol, job = specimen_spec()
    timings = {}
    load_start = perf_counter()
    up = None
    surface = None
    plate_meta = flat_plate_metadata(scan_dir)
    plate_stage = plate_meta.get("purpose")
    if "weld_length_mm" in plate_meta:
        spec = dict(spec, weld_length_mm=plate_length_mm(plate_meta["weld_length_mm"]))
    bare_plate = not post_weld and plate_stage in BARE_PLATE_STAGES
    with np.load(scan_dir / "scan.npz") as data:
        index = np.asarray(data["points_frame_index"], int)
        T = np.asarray(data["T_world_optical"], float)
        points = np.asarray(recorded_world_points(data, index=index, poses=T), float)
        timings["load"] = perf_counter() - load_start
        if check_coverage:
            from construct_robot.application.direct_scan import check_recorded_scan_coverage
            started = perf_counter()
            if len(points) >= 3:
                up = plate_up(T[:, :3, 2], points)
                if bare_plate:
                    surface = bare_plate_surface(points, index, T, spec)
            # After welding, the opening/outline fit checks both plate ends without needing the bare root floor.
            if not post_weld or up is None:
                covered, hint = check_recorded_scan_coverage(points, index, T, data, depth_mm=spec["thickness_mm"],
                                                             up=up, plate_surface=surface)
                if not covered:
                    raise GrooveEstimateError(f"스캔 데이터 확인 실패 · {hint}")
            timings["coverage"] = perf_counter() - started
    (out / "kiro").mkdir(parents=True, exist_ok=True)
    (out / "estimate.json").unlink(missing_ok=True)
    fit_start = perf_counter()
    used = load_calib_pose(calib_path or default_calib_path())
    rec = recorded_calib(scan_dir)
    rebased = rec is not None and not same_calib(rec, used)
    if rebased:
        T_new = rebase_optical(T, calib_matrix(rec["xyz"], rec["rpy"]), calib_matrix(used["xyz"], used["rpy"]))
        points = rebase_points(points, index, T, T_new)
        T = T_new
        up = None
        log(f"recording re-based to the calib {used['file']}")
    (out / "calib_used.json").write_text(json.dumps({"used": used, "recorded": rec, "rebased": bool(rebased)}, indent=1))
    log(f"KIRO estimate: {len(points)} points, {len(T)} profiles - specimen {spec['thickness_mm']:.0f}T bevel "
        f"{spec['bevel_angle_deg']:.0f} deg gap {spec['root_gap_mm']:.1f} length {spec['weld_length_mm']:.0f} mm "
        f"({job or 'defaults'}) - fitting the groove...")
    if bare_plate and (surface is None or rebased):
        surface = bare_plate_surface(points, index, T, spec)
    if surface is not None:
        up = surface[1]
    elif up is None:
        up = plate_up(T[:, :3, 2], points)
    if bevel_reference is not None:
        bevel_reference = Path(bevel_reference).expanduser().resolve()
        locked_bevel_world = _bevel_world(json.loads((bevel_reference / ESTIMATE_DIR / "estimate.json").read_text()))
    if post_weld:
        p3_rescan = plate_stage in ("plate_after_p2_initial", "plate_after_p2_correction")
        g = estimate_post_weld(points, index, T, spec, up, post_weld_reference, cap_pass=cap_pass, log=log,
                               locked_bevel_world=locked_bevel_world, recover_exposed_lip=p3_rescan)
        spec = dict(spec, thickness_mm=g["depth_mm"], root_gap_mm=g["root_gap_mm"],
                    bevel_angle_deg=g["bevel_deg_from_vertical"])
    elif cap_pass is not None:
        raise ValueError("a cap rescan requires a previous estimate of this specimen")
    elif bare_plate:
        centre, normal = surface
        top = {"plate_top_point_world_m": centre.tolist(), "plate_top_normal_world": normal.tolist()}
        try:
            g = _opening_edge_model(points, index, T, spec, normal, top, locked_bevel_world)
        except GrooveEstimateError as error:
            raise GrooveEstimateError(f"평판 상면·윗모서리 정합 실패 · {error}") from error
        g.update(top)
    elif abs(up[2]) < 0.7:
        g = estimate_groove_3g(points, index, T[:, :3, 3], spec, up, log, scan_dir=scan_dir, optical_frames=T,
                               allow_surface_band=allow_surface_band, locked_bevel_world=locked_bevel_world)
    else:
        g = estimate_groove(points, index, T[:, :3, 3], spec=spec, up=up, locked_bevel_world=locked_bevel_world)
    if bevel_reference is not None:
        g["bevel_reference_scan"] = str(bevel_reference)
        log(f"bevel side locked to {g['bevel_side']} from {bevel_reference.name}")
    if bevel_direction is not None:
        g["bevel_direction_world"] = bevel_direction
        log(f"bevel side locked to World {bevel_direction} ({g['bevel_side']} in the scan frame)")
    if locked_bevel_world is not None:
        if g.get("bevel_side_conflict"):
            log(f"WARNING: groove-wall votes disagree with the locked bevel side: {g['bevel_side_votes']}")
    nominal_length = g.get("reference_weld_length_mm")
    if nominal_length is not None and "weld_length_mm" in plate_meta and nominal_length != spec["weld_length_mm"]:
        raise GrooveEstimateError("기준 스캔과 입력한 설계 길이가 다릅니다. 새 기준 스캔을 저장하세요.")
    if nominal_length is None:
        nominal_length = spec["weld_length_mm"] if plate_stage else specimen_length_for(g["length_mm"], spec)
    spec = dict(spec, weld_length_mm=nominal_length)
    observed = "상면에서 관측한 길이" if bare_plate else "scanned root line"
    log(f"specimen: the {spec['weld_length_mm']:.0f} mm groove ({observed} {g['length_mm']:.1f} mm)")
    qc = groove_qc(g, spec, tol)
    log(f"groove: {g['sections']} sections, bevel side {g['bevel_side']}, scan line {g['scan_skew_deg']:.1f} deg off "
        "the seam")
    bend = g["root_line_bend_mm"]
    line_name = "plate opening edges" if bare_plate else "root line"
    log(f"{line_name} straightness: {bend['max_mm']:.2f} mm off a straight line (lateral {bend['lateral_mm']:.2f}, "
        f"height {bend['height_mm']:.2f})" + (f" - WARNING: the seam is bent; the straight passes miss its middle by "
                                             f"up to {bend['max_mm']:.1f} mm"
                                             if bend["max_mm"] > MAX_ROOT_BEND_MM else ""))
    for row in qc:
        state = "not measured" if row["ok"] is None else "OK" if row["ok"] else "OUT OF TOLERANCE"
        measured = "-" if row["measured"] is None else f"{row['measured']:.2f}"
        log(f"  {row['name']}: {measured} (design {row['design']:.1f} +/- {row['tol']:.1f}) {state}")
    length_off = g["length_mm"] - spec["weld_length_mm"]
    if abs(length_off) > spec["length_ambiguous_mm"]:
        # The first pass only places C/D. The correction scan checks specimen length before generating any weld poses.
        if plate_stage and plate_stage.endswith("_initial"):
            # Also after a weld (operator 2026-11-29: after_p1_initial read 367.7 mm, a bead end not read): the
            # initial scan only places C/D; the correction scan below still refuses a length off by more than this.
            log(f"1차 스캔 길이 차이 {length_off:+.1f} mm · 보정 스캔 위치를 잡고 보정 스캔에서 양끝을 다시 확인합니다.")
        elif plate_stage and post_weld and post_weld_goal_end_short(g, length_off, weld_direction,
                                                                     spec["length_ambiguous_mm"]):
            log(f"WARNING: 용접 후 골 쪽 끝이 {-length_off:.1f} mm 짧게 읽힘 (두 판 끝 차이 "
                f"{np.round(g['end_side_difference_mm'], 1).tolist()} mm) · 시작 끝 정상 · 시작점 기준 설계 길이로 진행")
        elif bare_plate:
            raise GrooveEstimateError(f"{observed} {g['length_mm']:.1f} mm · 설계 {spec['weld_length_mm']:.0f} mm · "
                                      "양쪽 상면의 끝과 입력한 설계 길이를 확인하세요.")
        else:
            raise GrooveEstimateError(f"seam length {g['length_mm']:.1f} mm, the specimen is {spec['weld_length_mm']:.0f} mm"
                                      ": a plate end was not read - rescan passing both plate ends")
    if plate_stage:
        g = register_length_at_weld_start(g, spec["weld_length_mm"], weld_direction)
        log(f"평판 설계 길이 {g['length_mm']:.2f} mm · 용접 START 정합 · 관측 겹침 {g['material_length_mm']:.2f} mm")
    else:
        limit = spec["length_ambiguous_mm"] if post_weld else 3.
        g = fit_ends_to_length(g, spec["weld_length_mm"], max_correction_mm=limit)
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
    timings["fit"] = perf_counter() - fit_start
    return {"status": "OK", "estimator": "kiro", "scan_dir": str(scan_dir), "out_dir": str(out),
            "ends": {name: {"point_mm": [v * 1e3 for v in p], "sigma_mm": g["end_resolution_mm"], "two_sided": True}
                     for name, p in ends_point.items()},
            "groove": estimate["groove"], "qc": qc, "passes": passes_report, "weld_direction": weld_direction,
            "timings_s": timings}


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


def _estimated_cloud(scan_dir):
    """Recorded points and optical frames in the calibration used by the estimate."""
    from construct_robot.core.scan_calib import calib_matrix, rebase_optical, rebase_points, same_calib
    from construct_robot.io.scan_calib import recorded_calib
    scan_dir = Path(scan_dir).expanduser()
    with np.load(scan_dir / "scan.npz") as data:
        index = np.asarray(data["points_frame_index"], int)
        T = np.asarray(data["T_world_optical"], float)
        points = np.asarray(recorded_world_points(data, index=index, poses=T), float)
    used_path = scan_dir / ESTIMATE_DIR / "calib_used.json"
    used = json.loads(used_path.read_text()).get("used") if used_path.is_file() else None
    rec = recorded_calib(scan_dir)
    if used is not None and rec is not None and not same_calib(rec, used):
        T_new = rebase_optical(T, calib_matrix(rec["xyz"], rec["rpy"]), calib_matrix(used["xyz"], used["rpy"]))
        points = rebase_points(points, index, T, T_new)
        T = T_new
    return points, index, T


def estimate_points(scan_dir):
    """The World points as seen by the estimate."""
    return _estimated_cloud(scan_dir)[0]


def start_registered_plate_estimate(est):
    """Reconstruct the start datum of an archived KIRO plate estimate without changing its recording or hash."""
    g = est.get("groove") or {}
    if (g.get("length_registration") == "weld_start" or est.get("estimator") != "kiro"
            or "end_side_difference_mm" not in g or "length_scanned_mm" not in g):
        return est
    spec = est.get("specimen") or {}
    length = spec.get("weld_length_mm")
    if length is None or abs(g["length_scanned_mm"] - length) > spec.get("length_ambiguous_mm", LENGTH_AMBIGUOUS_MM):
        raise GrooveEstimateError("저장된 평판의 설계 길이와 관측 길이를 확인하세요.")
    ends = est["ends"]
    geometry = {**g, "u": est["u"], **{key: ends[key]["point_m"] for key in ("S", "E")},
                **{f"corner2_{key}": p for key, p in (est.get("corner2") or {}).items()}}
    placed = register_length_at_weld_start(geometry, length, est["weld_direction"])
    groove = {k: v for k, v in placed.items() if k not in ("S", "E", "u", "corner2_S", "corner2_E")}
    return {**est, "groove": groove, "ends": {key: {**end, "point_m": placed[key]} for key, end in ends.items()},
            "corner2": {key: placed[f"corner2_{key}"] for key in (est.get("corner2") or {})}}


def registered_plate_estimate(scan_dir, section):
    """Use the registered design section for targets while retaining observed landmarks for end clearance."""
    est = json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    if section.material_length_m is not None:
        est = start_registered_plate_estimate(est)
    reversed_travel = est.get("weld_direction") == "E->S"
    keys = ("E", "S") if reversed_travel else ("S", "E")
    travel, bevel, normal = section.scan_axes.T
    u = -travel if reversed_travel else travel
    gap = section.nominal_gap_m
    square_roots = section.world([[0., 0., 0.], [section.length, 0., 0.]])
    bevel_roots = square_roots + gap * bevel
    groove = {**(est.get("groove") or {}), "section_source": "specimen_design",
              "root_gap_mm": gap * 1e3, "depth_mm": section.nominal_depth_m * 1e3,
              "opening_mm": section.nominal_opening_m * 1e3,
              "bevel_deg_from_vertical": math.degrees(math.atan2(section.nominal_bevel_width_m,
                                                               section.nominal_depth_m))}
    return {**est, "u": u, "n_plate": normal, "bevel_sign_w": 1 if np.cross(normal, u) @ bevel > 0. else -1,
            "ends": {key: {"point_m": point} for key, point in zip(keys, bevel_roots, strict=True)},
            "corner2": dict(zip(keys, square_roots, strict=True)), "groove": groove}


def _opening_edge_model(points, index, optical, spec, normal, groove, bevel_world):
    fixed_top = "plate_top_normal_world" in groove
    return estimate_groove_model(
        points, index, optical[:, :3, 3], spec=spec, up=groove.get("plate_top_normal_world", normal), optical_frames=optical,
        reference_opening_mm=groove.get("opening_mm"), locked_bevel_world=bevel_world,
        plate_top_point=groove.get("plate_top_point_world_m"), fixed_top_plane=fixed_top, use_design_section=fixed_top,
    )


def measured_plate_top_section(scan_dir, bevel_direction):
    """The square lip in welding order and the plane fitted to both bare shoulders."""
    est = json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    groove = est["groove"]
    normal = groove.get("plate_top_normal_world")
    if normal is None and (Path(scan_dir) / "scan.npz").is_file():
        # Replay old correction scans without changing their authenticated estimates.
        points, index, optical = _estimated_cloud(scan_dir)
        centre, normal = bare_plate_surface(points, index, optical, est["specimen"])
        surface = dict(groove, plate_top_point_world_m=centre, plate_top_normal_world=normal)
        edge = _opening_edge_model(points, index, optical, est["specimen"], normal, surface, world_bevel_axis(bevel_direction))
        corners = edge["opening_landmarks_world_m"]["square_top"]
        lip = [corners[key] for key in est["weld_direction"].split("->")]
    else:
        square = measured_opening_landmarks(scan_dir, bevel_direction)["square_top"]
        lip = [square[end] for end in ENDS]
        if normal is None:
            normal = est["n_plate"]
    return {"square_top_m": lip, "normal_world": np.asarray(normal).tolist()}


def measured_opening_landmarks(scan_dir, bevel_direction):
    """Measured plate-top corners for touch teaching, with START/GOAL in welding order."""
    est = json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    bevel_world = world_bevel_axis(bevel_direction)
    if est.get("estimator") != "kiro" or float(_bevel_world(est) @ bevel_world) <= 0.0:
        raise ValueError("선택한 베벨 방향과 일치하는 평판 스캔이 필요합니다.")
    groove = est["groove"]
    corners = groove.get("opening_landmarks_world_m")
    if reason := groove.get("opening_landmark_error"):
        raise GrooveEstimateError(reason)
    if sources := groove.get("landmark_sources"):
        # A design-projected position is valid for the section and for end clearance.
        # Only actual observations may become landmarks for a new contact calibration.
        corners = {name: vertices for name, vertices in corners.items() if sources[name] == "exposed_face"}
        if "square_top" not in corners:
            raise ValueError("이 스캔은 베벨 윗모서리로 정합했습니다. 수직벽 터치 기준은 수직벽이 보이는 스캔을 사용하세요.")
    if corners is None:
        if groove.get("post_weld_feature") == "bead_edges":
            raise ValueError("이 스캔은 비드 가장자리로 정합했습니다. 홈 입구의 윗모서리가 보이는 스캔을 선택하세요.")
        points, index, optical = _estimated_cloud(scan_dir)
        section = _opening_edge_model(points, index, optical, est.get("specimen"), est["n_plate"], groove, bevel_world)
        corners = section["opening_landmarks_world_m"]
        if groove.get("length_registration") != "weld_start":
            # Preserve how legacy references tied their contacts to the archived fit.
            u = SeamFrame.from_estimate(est["u"], est["n_plate"]).u
            shift = {key: float((np.asarray(est["ends"][key]["point_m"]) - section[f"corner1_{key}"]) @ u) * u
                     for key in ("S", "E")}
            corners = {feature: {key: (np.asarray(point) + shift[key]).tolist() for key, point in ends.items()}
                       for feature, ends in corners.items()}
    scan_ends = ("E", "S") if est["weld_direction"] == "E->S" else ("S", "E")
    return {feature: {end: vertices[key] for end, key in zip(ENDS, scan_ends, strict=True)}
            for feature, vertices in corners.items()}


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


BEAD_HEIGHT_MAX_SHIFT_M = 0.001
BEAD_HEIGHT_PROBE_HALF_WIDTH_M = 0.0005
BEAD_HEIGHT_PROBE_STATIONS_M = (0.003, 0.008, 0.013, 0.018, 0.023)
PLATE_WIRE_RADIUS_M = 0.0006  # 1.2 mm flat-specimen wire


def _overlap_inset(groove, end, design_length):
    """Distance inward from a design endpoint to the observed material, with the weld START fixed."""
    if end == "goal" and "material_length_mm" in groove:
        return max(0., design_length - groove["material_length_mm"] * .001)
    return 0.


def _plate_fill_end_section(points, wall_top, basis, station):
    if not len(points):
        return np.empty((0, 3))
    along = basis[:, 0]
    travel = np.einsum("ij,j->i", points, along) - wall_top @ along
    return (points[np.abs(travel - station) <= PLATE_WIRE_RADIUS_M] - wall_top) @ basis


def _plate_fill_end_height(local, across, gap, depth):
    """Measure the bead around the end's wire footprint on the groove side of the square wall."""
    bead = ((local[:, 1] >= max(PLATE_WIRE_RADIUS_M / 2, across - PLATE_WIRE_RADIUS_M / 2))
            & (local[:, 1] <= min(gap, across + PLATE_WIRE_RADIUS_M))
            & (local[:, 2] > -depth + .0005) & (local[:, 2] < -.0005))
    surface = local[bead]
    samples = len(surface)
    if samples < 8 or np.ptp(surface[:, 0]) < PLATE_WIRE_RADIUS_M / 2:
        return None, samples
    lower, middle, upper = np.percentile(surface[:, 2], (25, 50, 75))
    if upper - lower > 2 * BEAD_HEIGHT_MAX_SHIFT_M:
        return None, samples
    return float(middle + depth), samples


def _plate_square_wall_intrusion(local, below):
    """Positive wall offset near the tip, requiring a spread of returns along and up the face."""
    radius = PLATE_WIRE_RADIUS_M
    if below <= radius / 2:
        return None
    wall = local[(np.abs(local[:, 1]) <= radius) & (np.abs(local[:, 2] + below) <= radius / 2)]
    if len(wall) < 8 or min(np.ptp(wall[:, 0]), np.ptp(wall[:, 2])) < radius / 2:
        return None
    return max(0.0, float(np.percentile(wall[:, 1], 90)))


def plate_square_wall_aim(scan_dir, end, aim, quat, *, bead_points=None, end_inset_m=0.0, estimate=None):
    """Fit the nominal P2 goal to the measured material at this end of a flat coupon."""
    est = estimate if estimate is not None else json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    groove = est.get("groove") or {}
    gap = float(groove.get("root_gap_mm") or 0.0)
    depth = float(groove.get("depth_mm") or 0.0) * 1e-3
    if est.get("estimator") != "kiro" or "ends" not in est or gap <= 0 or depth <= 0:
        return aim, None

    start_key, goal_key = ("E", "S") if est.get("weld_direction") == "E->S" else ("S", "E")
    key = start_key if end == "start" else goal_key
    other_key = goal_key if end == "start" else start_key
    frame = SeamFrame.from_estimate(est["u"], est["n_plate"])
    n = frame.n
    w = frame.w * int(est.get("bevel_sign_w") or 1)
    root = np.asarray(est["ends"][key]["point_m"], float)
    other = np.asarray(est["ends"][other_key]["point_m"], float)
    inward = frame.u if (other - root) @ frame.u > 0.0 else -frame.u
    corners = groove.get("opening_landmarks_world_m") or {}
    observed_square = corners.get("square_top", {}).get(key)
    observed_bevel = corners.get("bevel_top", {}).get(key)
    fixed_section = groove.get("section_source") == "specimen_design"
    wall_top = None if fixed_section else observed_square
    if wall_top is None:
        wall = (est.get("corner2") or {}).get(key)
        wall = root - w * (gap * 1e-3) if wall is None else np.asarray(wall, float)
        wall_top = wall + depth * n
    wall_top = np.asarray(wall_top, float)
    # The two plates can end at different stations. Keep the wire inside their overlap.
    end_observations = ((observed_square, observed_bevel) if fixed_section else
                        (observed_bevel if observed_bevel is not None else root,))
    material_end = max([0.0] + [float((np.asarray(point) - wall_top) @ inward) for point in end_observations
                               if point is not None])
    extension = 0.0
    if bead_points is not None:
        # A fill pass uses the observed overlap when the estimate extended the ends to the design length.
        extension = max(0.0, float(groove.get("end_correction_mm") or 0.0)) * 1e-3
        material_end += extension
        material_end = max(material_end, _overlap_inset(groove, end, float((other - root) @ inward)))
    nominal_station = float((aim - wall_top) @ inward)
    station = max(nominal_station, material_end + max(PLATE_WIRE_RADIUS_M, end_inset_m))
    nominal_height = float((aim - root) @ n)
    across = float((aim - wall_top) @ w)
    # A tilted wire also needs room at the lip while advancing to the point below it.
    outward = -torch_axis(quat)
    incline = float(outward @ n)
    lean = max(0.0, -float(outward @ w) / incline) if incline > 0.0 else 0.0
    nominal_across = max(across, PLATE_WIRE_RADIUS_M + max(0.0, depth - nominal_height) * lean)
    shift = 0.0
    trim = None
    if bead_points is not None:
        local_section = _plate_fill_end_section(bead_points, wall_top, np.c_[inward, w, n], station)
        nominal_intrusion = _plate_square_wall_intrusion(local_section, depth - nominal_height)
        if nominal_intrusion is not None:
            nominal_across = max(nominal_across, PLATE_WIRE_RADIUS_M + nominal_intrusion)
        width = float((root - wall_top) @ w)
        measured, samples = _plate_fill_end_height(local_section, nominal_across, width, depth)
        if measured is None:
            trim = {"method": "nominal", "normal_shift_mm": 0.0,
                    "reason": "bead surface not resolved at this endpoint", "samples": samples}
        else:
            error = measured - nominal_height
            shift = float(np.clip(error, -BEAD_HEIGHT_MAX_SHIFT_M, BEAD_HEIGHT_MAX_SHIFT_M))
            trim = {"method": "end_bead_height_trim", "normal_shift_mm": shift * 1e3,
                    "nominal_surface_height_mm": nominal_height * 1e3, "bead_surface_height_mm": measured * 1e3,
                    "unapplied_height_mm": (error - shift) * 1e3, "samples": samples}
        trim.update(probe_inset_from_material_end_mm=(station - material_end) * 1e3,
                    probe_from_square_wall_mm=nominal_across * 1e3)
    below = depth - nominal_height - shift
    lip_clearance = PLATE_WIRE_RADIUS_M + max(0.0, below) * lean
    wall_intrusion = _plate_square_wall_intrusion(local_section, below) if bead_points is not None else None
    if wall_intrusion is not None:
        lip_clearance = max(lip_clearance, PLATE_WIRE_RADIUS_M + wall_intrusion)
    side_shift = max(0.0, lip_clearance - across)
    height_shift = float((wall_top - root) @ n) - depth
    along_shift = station - nominal_station
    target = aim + n * (height_shift + shift) + w * side_shift + inward * along_shift
    info = {"depth_below_opening_mm": below * 1e3, "inset_from_square_wall_mm": (across + side_shift) * 1e3,
            "across_shift_mm": side_shift * 1e3, "opening_plane_shift_mm": height_shift * 1e3,
            "along_shift_mm": along_shift * 1e3, "inset_from_material_end_mm": (station - material_end) * 1e3,
            "design_length_extension_mm": extension * 1e3}
    if wall_intrusion is not None:
        info["observed_wall_intrusion_mm"] = wall_intrusion * 1e3
    if trim is not None:
        info["bead_trim"] = trim
    return target, info


def _plate_end_measurement(est, points, end, number, inset_m, from_design_end=False):
    """from_design_end: inset_m from the registered design end (1G design-length passes; operator 2026-11-29: spatter
    on a plate top near the goal shortened the observed overlap by 16 mm and moved the station 21 mm off the goal)."""
    from construct_robot.core.plate_bead_section import cap_edges, square_wall_toe

    origin, u, w, n, inward, length = _groove_end_frame(est, end)
    groove = est["groove"]
    if groove.get("material_length_mm") is None:
        return None
    axis = inward * u
    station = inset_m if from_design_end else _overlap_inset(groove, end, length) + inset_m
    radius = PLATE_WIRE_RADIUS_M
    along = np.einsum("ij,j->i", points, axis) - origin @ axis
    nearby = points[(along >= station - radius) & (along <= station + 3 * radius)]
    local = (nearby - (origin + station * axis)) @ np.c_[axis, w, n] * 1000.
    footprint = local[np.abs(local[:, 0]) <= radius * 1000.]
    depth = float(groove["depth_mm"])
    gap = float(groove["root_gap_mm"])
    if number == 2:
        toe = square_wall_toe(footprint, depth, gap, radius * 1000.)
        if toe is None:
            return None
        (across, height), lip = toe
        at_top = footprint * .001
        at_top[:, 2] -= depth * .001
        intrusion = _plate_square_wall_intrusion(at_top, (depth - height) * .001)
        detail = {"toe_across_mm": float(across), "toe_height_mm": float(height), "wall_lip_mm": lip}
        if intrusion is not None:
            detail["observed_wall_intrusion_mm"] = float(intrusion * 1000.)
    else:
        opening = gap + depth * math.tan(math.radians(groove["bevel_deg_from_vertical"]))
        edges = cap_edges(footprint, opening, depth)
        guide_strip = local[local[:, 0] > radius * 1000.]
        guide = cap_edges(guide_strip, opening, depth)
        if edges is None and guide is not None:
            # End-face reflections can interrupt the third bin. The adjacent strip
            # and the independent scan must still corroborate both shoulders.
            edges = cap_edges(footprint, opening, depth, min_run=2)
        elif edges is not None and guide is None:
            guide = cap_edges(guide_strip, opening, depth, adjacent=True)
        if edges is None or guide is None or np.max(np.abs(edges - guide)) > 2 * radius * 1000. + .5:
            return None
        across, height = float(np.mean(edges)), depth
        detail = {"square_edge_mm": float(edges[0]), "bevel_edge_mm": float(edges[1]),
                  "centre_across_mm": across}
    world = origin + station * axis + (across * w + height * n) * .001
    return world, detail


INITIAL_END_FEATURES = "initial_end_features.yaml"


def plate_evidence_source(scan):
    path = Path(scan) / ESTIMATE_DIR / "estimate.json"
    return {"scan": str(Path(scan).resolve()), "estimate_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def plate_rescan_initial(est, number, expected=None, *, correction_scan=None):
    """Use the first capture of this scan pair for independent endpoint confirmation."""
    initial = est["groove"].get("post_weld_reference_scan")
    if not initial or (expected is not None and Path(initial).resolve() != Path(expected).resolve()):
        return None
    if flat_plate_metadata(initial).get("purpose") != f"plate_after_p{number - 1}_initial":
        return None
    previous = start_registered_plate_estimate(json.loads((Path(initial) / ESTIMATE_DIR / "estimate.json").read_text()))
    evidence = Path(correction_scan) / ESTIMATE_DIR / INITIAL_END_FEATURES if correction_scan else None
    if evidence and evidence.is_file():
        doc = yaml.safe_load(evidence.read_text())
        if (doc["pass"] != number or doc["initial"] != plate_evidence_source(initial)
                or doc["correction"] != plate_evidence_source(correction_scan)):
            raise ValueError("1차 끝점 추론 결과와 보정 스캔의 정합 기록이 다릅니다.")
        return previous, doc["ends"]
    return (previous, estimate_points(initial)) if (Path(initial) / "scan.npz").is_file() else None


def plate_feature_inset(est, end, number, aim, from_design_end=False):
    origin, u, _, _, inward, length = _groove_end_frame(est, end)
    material_end = 0. if from_design_end else _overlap_inset(est["groove"], end, length)
    min_inset = PLATE_WIRE_RADIUS_M if number == 2 else CAP_MIN_END_INSET_M
    return max(min_inset, float((aim - origin) @ u) * inward - material_end)


# 1G design-length ends: the wire station can sit where the laser has no plate (it reads each end ~2 mm short) or
# where spatter hides the wall lip (operator 2026-11-29: goal toe unresolved 0.6..12 mm, 4.9 / 6.6 mm high at 13 / 14 mm
# next to the spatter, 2.7..3.6 mm from 21 mm). The sections up to PLATE_END_SEARCH_M inward that BOTH scans resolve
# are pooled: outliers over PLATE_END_SECTION_SPREAD_M from the median are dropped, at least PLATE_END_MIN_SECTIONS must
# remain, and their mean is carried back to the wire station (the station itself is unchanged).
PLATE_END_SEARCH_M = 0.040
PLATE_END_SEARCH_STEP_M = 0.001
PLATE_END_MIN_SECTIONS = 3
PLATE_END_SECTION_SPREAD_M = 2 * PLATE_WIRE_RADIUS_M
PLATE_END_MIN_SPAN_M = 0.005          # the pooled sections must span this along the seam (not one local blob)
PLATE_FILL_END_SEARCH_M = 0.060       # P3: its bead-bevel toe is sparse over the last ~40 mm of each end


def plate_design_end_insets(inset, search_m=None):
    """The sections tried for a design-end measurement: the wire station, then inward in PLATE_END_SEARCH_STEP_M."""
    steps = int(round((PLATE_END_SEARCH_M if search_m is None else search_m) / PLATE_END_SEARCH_STEP_M))
    return [float(inset + i * PLATE_END_SEARCH_STEP_M) for i in range(steps + 1)]


def _near_end(est, points, end, first_m, last_m):
    """The points between first_m and last_m inward from the design end (fewer points for repeated sections)."""
    origin, u, _, _, inward, _ = _groove_end_frame(est, end)
    along = (np.asarray(points) - origin) @ (inward * u)
    return np.asarray(points)[(along >= first_m - .002) & (along <= last_m + .003)]


def plate_rescan_end_feature(est, points, initial, end, number, aim, from_design_end=False):
    origin, u, w, n, inward, _ = _groove_end_frame(est, end)
    inset = plate_feature_inset(est, end, number, aim, from_design_end)
    info = {"method": "measured_square_wall_toe" if number == 2 else "measured_end_band",
            ("inset_from_design_end_mm" if from_design_end else "inset_from_material_end_mm"): inset * 1000.}
    if initial is None:
        return {**info, "target_review_required": f"P{number} {end} · 같은 재스캔의 1차 단면을 확인하세요."}
    info["initial_scan"] = est["groove"]["post_weld_reference_scan"]
    stations = plate_design_end_insets(inset) if from_design_end else [inset]
    if from_design_end:
        points = _near_end(est, points, end, stations[0], stations[-1])
        if not isinstance(initial[1], dict):
            initial = (initial[0], _near_end(initial[0], initial[1], end, stations[0], stations[-1]))
    def first_at(station):
        if isinstance(initial[1], dict):
            return next((row["measurement"] for row in initial[1][end]
                         if abs(row["inset_m"] - station) < 1e-9
                         and bool(row.get("from_design_end", False)) == bool(from_design_end)), None)
        return _plate_end_measurement(*initial, end, number, station, from_design_end)

    current = first = None
    if not from_design_end:
        current, first = _plate_end_measurement(est, points, end, number, inset), first_at(inset)
    else:
        pairs = []
        for station in stations:
            here = _plate_end_measurement(est, points, end, number, station, True)
            there = first_at(station) if here is not None else None
            if here is not None and there is not None:
                back = (station - inset) * inward * u          # carried back to the wire station along the seam
                pairs.append((station, np.asarray(here[0]) - back, here[1], np.asarray(there[0]) - back, there[1]))
        if pairs and abs(pairs[0][0] - inset) < 1e-9:
            pairs = pairs[:1] * PLATE_END_MIN_SECTIONS        # resolved at the wire station itself: that section only
        elif pairs:
            section = np.array([p[1] @ np.c_[w, n] for p in pairs])
            keep = np.linalg.norm(section - np.median(section, axis=0), axis=1) <= PLATE_END_SECTION_SPREAD_M
            pairs = [p for p, ok in zip(pairs, keep) if ok]
        if pairs and np.ptp([p[0] for p in pairs]) < PLATE_END_MIN_SPAN_M and len({p[0] for p in pairs}) > 1:
            return {**info, "target_review_required": f"P{number} {end} · 일치하는 경계 단면이 "
                                                      f"{np.ptp([p[0] for p in pairs]) * 1e3:.1f} mm 구간에만 있습니다."}
        if len(pairs) >= PLATE_END_MIN_SECTIONS:
            def pooled(points_, details_):
                mean = {k: float(np.mean([d[k] for d in details_])) for k in details_[0]
                        if all(isinstance(d.get(k), (int, float)) for d in details_)}
                return np.mean(points_, axis=0), mean
            current = pooled([p[1] for p in pairs], [p[2] for p in pairs])
            first = pooled([p[3] for p in pairs], [p[4] for p in pairs])
            info.update(measured_sections_from_design_end_mm=sorted({round(p[0] * 1000., 1) for p in pairs}))
        elif pairs:
            return {**info, "target_review_required": f"P{number} {end} · 와이어 위치부터 {PLATE_END_SEARCH_M * 1e3:.0f} mm "
                                                      f"안쪽에서 일치하는 경계 단면이 {len(pairs)}개뿐입니다."}
    if current is None or first is None:
        missing = "보정" if current is None else "1차"
        where = f" (와이어 위치부터 {PLATE_END_SEARCH_M * 1e3:.0f} mm 안쪽까지)" if from_design_end else ""
        return {**info, "target_review_required": f"P{number} {end} · {missing} 스캔의 와이어 위치에서 경계를 확인하세요{where}."}
    point, details = current
    delta = (point - first[0]) @ np.c_[w, n] * 1000.
    info.update(details, pair_across_mm=float(delta[0]), pair_height_mm=float(delta[1]))
    # P4 centres are on the flanking plate plane. P2 also needs agreement on the toe height.
    difference = np.linalg.norm(delta) if number == 2 else abs(delta[0])
    if number == 4:
        # A similar midpoint alone cannot corroborate two different bead widths.
        first_edges = first[1]
        first_width = first_edges["bevel_edge_mm"] - first_edges["square_edge_mm"]
        width = details["bevel_edge_mm"] - details["square_edge_mm"]
        first_w = _groove_end_frame(initial[0], end)[2]
        max_edge_delta = abs(delta[0]) + abs(width - first_width * (first_w @ w)) / 2.
        info["pair_max_edge_delta_mm"] = float(max_edge_delta)
        if max_edge_delta > 2. * PLATE_WIRE_RADIUS_M * 1000. + .5:
            return {**info, "target_review_required": f"P4 {end} · 두 스캔의 비드 가장자리 차이 {max_edge_delta:.2f} mm"}
    if difference > 2. * PLATE_WIRE_RADIUS_M * 1000.:
        info["target_review_required"] = f"P{number} {end} · 1차와 보정 스캔의 경계 차이 {difference:.2f} mm"
    else:
        info["feature_world_m"] = point.tolist()
    return info


def apply_plate_end_feature(est, end, aim, quat, info, max_adjustment_mm):
    """Place the wire in the measured section, keeping its tilt and radius clear of the square wall."""
    if "feature_world_m" not in info:
        return aim
    origin, u, w, n, _, _ = _groove_end_frame(est, end)
    point = np.asarray(info["feature_world_m"])
    delta = point - aim
    across_shift = float(delta @ w)
    height_shift = 0.
    if "toe_height_mm" in info:
        height_shift = float(delta @ n)
        outward = -torch_axis(quat)
        incline = float(outward @ n)
        lean = max(0., -float(outward @ w) / incline) if incline > 0. else 0.
        below = (float(est["groove"]["depth_mm"]) - info["toe_height_mm"]) * .001
        target_across = max(float((aim - origin) @ w),
                            PLATE_WIRE_RADIUS_M + max(info["toe_across_mm"], info.get("observed_wall_intrusion_mm", 0.)) * .001,
                            PLATE_WIRE_RADIUS_M + max(0., info["wall_lip_mm"] * .001) + below * lean)
        across_shift = target_across - float((aim - origin) @ w)
        info["wire_across_mm"] = target_across * 1000.
    info.update(across_shift_mm=across_shift * 1000., normal_shift_mm=height_shift * 1000.)
    if math.hypot(across_shift, height_shift) * 1000. > max_adjustment_mm:
        info["target_review_required"] = f"{end} · 측정 경계와 설계 목표 사이의 보정량을 확인하세요."
        return aim
    return aim + float(delta @ u) * u + across_shift * w + height_shift * n


def plate_fill_toe_aim(est, end, aim, points, max_adjustment_mm, from_design_end=False):
    """Correct the 1G P3 design aim in the registered section, before applying its saved wire-touch transform.
    from_design_end (1G design-length passes): the wire station is kept as given (aim, from the design end), and
    when the bead-bevel toe is not resolved there the sections up to PLATE_END_SEARCH_M inward are pooled as for the
    P2 toe (operator 2026-11-29: after P2 the P3 toe was found in 116 of 190 sections mid-seam, but only 3 in the last
    40 mm at the goal and from 15 mm at the start)."""
    from construct_robot.core.bevel_toe import BIN_M, footprint_fill_toe, measured_fill_toe, section_profile

    origin, u, w, n, inward, length = _groove_end_frame(est, end)
    axis = inward * u
    groove = est["groove"]
    info = {"method": "measured_fill_toe"}
    material = groove.get("material_length_mm")
    if material is None:
        return aim, {**info, "target_review_required": f"P3 {end} · 양쪽 판의 길이 방향 겹침을 확인하세요."}
    # The design ends remain 200 mm apart. Express both measured overlap ends in
    # the same local inward convention, then keep the wire inside that overlap.
    material_inset = 0. if from_design_end else _overlap_inset(groove, end, length)
    nominal_station, across, height = (aim - origin) @ np.c_[axis, w, n]
    station = max(nominal_station, material_inset + PLATE_WIRE_RADIUS_M)
    gap = float(groove["root_gap_mm"]) * .001
    bevel_deg = float(groove["bevel_deg_from_vertical"])
    opening = gap + float(groove["depth_mm"]) * .001 * math.tan(math.radians(bevel_deg))
    radius = PLATE_WIRE_RADIUS_M
    along_all = points @ axis - origin @ axis
    span = (0., opening + .001)

    def toe_at(at):
        lip = at + radius
        near = points[(along_all >= at - radius) & (along_all <= lip + .004)]
        bins, inner = section_profile(near, origin, axis, w, n, (lip, lip + .004), span)
        guide = measured_fill_toe(bins, inner, gap, bevel_deg)
        bins, face = section_profile(near, origin, axis, w, n, (at - radius, lip), span, min_points=8)
        found = footprint_fill_toe(bins, face, guide, radius)
        if found is None:
            return None, 0
        local = (near - origin) @ np.c_[axis, w, n]
        hits = local[(np.abs(local[:, 0] - at) <= radius) & (np.abs(local[:, 1] - found[0]) < BIN_M / 2), 2]
        if len(hits) < 8 or np.ptp(np.percentile(hits, [25, 75])) > 2. * radius:
            return None, len(hits)
        return np.asarray(found, float), len(hits)

    toe, samples = toe_at(station)
    if toe is None and from_design_end:
        found = []
        for at in plate_design_end_insets(station, PLATE_FILL_END_SEARCH_M)[1:]:
            section, count = toe_at(at)
            if section is not None:
                found.append((at, section, count))
        if found:
            toes = np.array([f[1] for f in found])
            keep = np.linalg.norm(toes - np.median(toes, axis=0), axis=1) <= PLATE_END_SECTION_SPREAD_M
            found = [f for f, ok in zip(found, keep) if ok]
        if len(found) >= PLATE_END_MIN_SECTIONS and np.ptp([f[0] for f in found]) >= PLATE_END_MIN_SPAN_M:
            toe = np.mean([f[1] for f in found], axis=0)
            samples = int(sum(f[2] for f in found))
            info["measured_sections_from_design_end_mm"] = [round(f[0] * 1000., 1) for f in found]
    if toe is None:
        where = f" (와이어 위치부터 {PLATE_FILL_END_SEARCH_M * 1e3:.0f} mm 안쪽까지)" if from_design_end else ""
        return aim, {**info, "target_review_required": f"P3 {end} · 와이어 위치와 인접 단면의 비드–베벨 경계를 확인하세요{where}."}
    shift = toe - [across, height]
    if np.linalg.norm(shift) * 1000. > max_adjustment_mm:
        return aim, {**info, "target_review_required": f"P3 {end} · 경계점의 산포와 설계 대비 보정량을 확인하세요."}
    info.update(across_mm=float(toe[0] * 1000.), height_mm=float(toe[1] * 1000.),
                across_shift_mm=float(shift[0] * 1000.), normal_shift_mm=float(shift[1] * 1000.),
                station_inset_mm=float(station * 1000.), footprint_samples=int(samples))
    return origin + station * axis + toe[0] * w + toe[1] * n, info


def adjust_plate_aim_to_bead(scan_dir, end, aim, points, *, cap=False, estimate=None):
    """Trim an existing plate target along the plate normal using the nearby bead surface."""
    aim = np.asarray(aim, float)
    est = estimate if estimate is not None else json.loads((Path(scan_dir) / ESTIMATE_DIR / "estimate.json").read_text())
    groove = est.get("groove", {})
    design = {"method": "nominal", "normal_shift_mm": 0.0}
    if est.get("estimator") != "kiro" or "root_gap_mm" not in groove or not len(points):
        return aim, {**design, "reason": "no measured bead strip"}

    origin, u, w, n, inward, length = _groove_end_frame(est, end)
    _, across, height = (aim - origin) @ np.c_[u, w, n]
    depth = float(groove.get("depth_mm") or 10.0) * 1e-3
    surface_height = depth if cap else float(height)
    gap = float(groove["root_gap_mm"]) * 1e-3
    bevel = math.radians(float(groove.get("bevel_deg_from_vertical") or 30.0))
    half_width = BEAD_HEIGHT_PROBE_HALF_WIDTH_M
    far_side = gap + surface_height * math.tan(bevel)
    if far_side <= 2 * half_width:
        return aim, {**design, "reason": "no room for a bead strip inside the groove"}
    across = float(np.clip(across, half_width, far_side - half_width))

    stations = np.asarray(BEAD_HEIGHT_PROBE_STATIONS_M) + _overlap_inset(groove, end, length)
    points = np.asarray(points, float)
    along_axis = u * inward
    along = np.einsum("ij,j->i", points, along_axis) - origin @ along_axis
    end_points = points[(along >= stations[0]) & (along < stations[-1])]
    local = (end_points - origin) @ np.c_[u * inward, w, n]
    near = ((np.abs(local[:, 1] - across) < half_width)
            & (np.abs(local[:, 2] - surface_height) <= 0.002))
    if not cap:
        near &= (local[:, 2] > 0.0005) & (local[:, 2] < depth - 0.0005)
    strip = local[near]
    heights = []
    for lo, hi in zip(stations, stations[1:]):
        section = strip[(strip[:, 0] >= lo) & (strip[:, 0] < hi), 2]
        if len(section) >= 8:
            heights.append(float(np.median(section)))
    if len(heights) < 3 or np.ptp(heights) > 0.001:
        return aim, {**design, "reason": "nearby bead height not consistent across the end strip"}

    measured = float(np.median(heights))
    shift = float(np.clip(measured - surface_height, -BEAD_HEIGHT_MAX_SHIFT_M, BEAD_HEIGHT_MAX_SHIFT_M))
    return aim + n * shift, {"method": "bead_height_trim", "normal_shift_mm": shift * 1e3,
                             "nominal_surface_height_mm": surface_height * 1e3,
                             "bead_surface_height_mm": measured * 1e3, "samples": len(heights)}


def cap_aim_3g(scan_dir, end, design_aim, points=None, *, estimate=None):
    """Cap aim above the plate, centered on the measured band when available, with end defect checks."""
    scan_dir = Path(scan_dir).expanduser()
    est = estimate if estimate is not None else json.loads((scan_dir / ESTIMATE_DIR / "estimate.json").read_text())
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
    material_inset = _overlap_inset(est["groove"], end, length)
    along_design = max(material_inset + CAP_MIN_END_INSET_M,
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
    info = {"method": "cap_rule", "reason": reason, "aim_across_mm": across * 1e3, "aim_height_mm": height * 1e3,
            "end_inset_mm": along * 1e3, "opening_mm": opening * 1e3}
    if band := est["groove"].get("surface_band"):
        info.update(alignment_source="measured_bead_edges", bead_width_mm=band["median_width_mm"])
    return aim, info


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
