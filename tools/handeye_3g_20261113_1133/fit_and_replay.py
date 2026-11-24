"""Offline 3G translation-only refit from P1 I/J; no ROS clients or motion.

Fits the residual of the complete current target pipeline, so existing target
adjustments are not counted twice. World Y and hand-eye rotation are held.
Outputs a candidate only; does not replace any operating calibration/scan.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import shutil
import sys
import time

import numpy as np
import yaml

from construct_robot.application import kiro_estimate as ke, scan_four_pass as fp
from construct_robot.application import pass_postures as pp, scan_correction as sc
from construct_robot.core.scan_calib import calib_matrix, handeye_translation_fix, laser_rotation
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.scan_calib import load_calib_pose, write_handeye_calib
from construct_robot.io.teaching_yaml import read_pass_teaching_reference

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CFG = ROOT / "construct_description/config"
SCAN = Path("/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-113100_scan")
EVIDENCE = OUT / "evidence"
RESUME = "--resume" in sys.argv
if EVIDENCE.exists() and not RESUME:
    raise SystemExit("Evidence already exists; do not overwrite or cumulatively refit.")
EVIDENCE.mkdir(exist_ok=RESUME)
manifest = json.loads((EVIDENCE / "manifest.json").read_text()) if RESUME else {}


def snapshot(source, relative):
    target = EVIDENCE / relative
    if RESUME:
        expected = manifest[relative]["sha256"]
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Archived input changed: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    manifest[relative] = {"source": str(source), "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    return target


for name in ("eoat_kiro_handeye_3g.yaml", "eoat_kiro_handeye.yaml", "wire_tip_offset.yaml",
             "four_pass_adjustment_3g.yaml", "fill_aim_reference_3g.yaml", "cap_aim_reference_3g.yaml",
             "pass_orientations.yaml", "pass_orientations_3g.yaml", "hongik_pass_template.yaml"):
    snapshot(CFG / "scan_teaching" / name, "scan_teaching/" + name)
for name, state in (("I.yaml", "start"), ("J.yaml", "end")):
    snapshot(CFG / f"welding_3g/right_manipulator_weld_{state}_state.yaml", name)
for name in pp.POSTURE_NAMES_3G.values():
    source = pp.posture_file("3G", name)
    if source:
        snapshot(source, "postures/" + source.name)
snapshot(SCAN / "scan.json", "scan.json")
for source in (SCAN / "hongik_estimate").rglob("*"):
    if source.is_file():
        snapshot(source, "original_estimate/" + str(source.relative_to(SCAN / "hongik_estimate")))
for k in fp.PASSES:
    snapshot(Path("/home/irs/ros2_ws/weld_feedback/3g") / f"scan_four_pass_{SCAN.name}_3G/pass_{k}.yaml",
             f"original_passes/pass_{k}.yaml")
manifest["scan.npz"] = {"source": str(SCAN / "scan.npz"),
    "sha256": hashlib.sha256((SCAN / "scan.npz").read_bytes()).hexdigest(),
    "storage": "read-only input to replay, symlink to original"}
(EVIDENCE / "manifest.json").write_text(json.dumps(manifest, indent=2))


def scan_copy(label):
    result = OUT / label / SCAN.name
    result.mkdir(parents=True, exist_ok=RESUME)
    if not (result / "scan.json").exists():
        shutil.copy2(EVIDENCE / "scan.json", result / "scan.json")
    if not (result / "scan.npz").exists():
        (result / "scan.npz").symlink_to(SCAN / "scan.npz")
    return result


def angle(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


timings = {}
with ExitStack() as stack:
    stack.enter_context(patch.object(sc, "scan_teaching_dir", lambda: EVIDENCE / "scan_teaching"))
    stack.enter_context(patch.object(fp, "scan_teaching_dir", lambda: EVIDENCE / "scan_teaching"))
    stack.enter_context(patch.object(pp, "posture_directory", lambda _: EVIDENCE / "postures"))
    stack.enter_context(patch.object(fp, "history_dir", lambda s: OUT / "history" / Path(s).parent.name))
    orientations = fp.load_pass_orientations(weld_position="3G")
    spec, tol, job = ke.specimen_spec()
    (EVIDENCE / "specimen_inputs.json").write_text(json.dumps({"spec": spec, "tol": tol, "job": job}, indent=2))
    stack.enter_context(patch.object(ke, "specimen_spec", lambda: (spec, tol, job)))
    base_path = EVIDENCE / "scan_teaching/eoat_kiro_handeye_3g.yaml"
    baseline = scan_copy("baseline")
    t = time.perf_counter()
    baseline_reused = RESUME and (baseline / "hongik_estimate/estimate.json").is_file()
    if not baseline_reused:
        ke.run_kiro_estimate(baseline, weld_direction="S->E", calib_path=base_path, log=lambda s: print(s, flush=True))
    before = fp.four_pass_targets(baseline, None, orientations, position="3G")
    timings["baseline_estimate_targets_s"] = time.perf_counter() - t
    detail = sc.load_estimate_detail(baseline)
    wire = detail["passes"][0]["L_m"]
    taught, predicted, teaching = {}, {}, {}
    for end, name in (("start", "I.yaml"), ("goal", "J.yaml")):
        doc = yaml.safe_load((EVIDENCE / name).read_text())
        teaching[end] = doc
        assert doc["capture_provenance"]["capture_source"] == "measured_joint_fk"
        pose = doc["tcp_pose_world"]
        taught[end] = aim_from_tcp([pose["position_m"][a] for a in "xyz"],
                                  [pose["orientation_xyzw"][a] for a in "xyzw"], wire)
        predicted[end] = aim_from_tcp(*before[1][end], wire)
    est = json.loads((baseline / "hongik_estimate/estimate.json").read_text())
    raw_est = json.loads((EVIDENCE / "original_estimate/estimate.json").read_text())
    baseline_difference = {end: ((np.array(est["ends"][end]["point_m"]) -
                                 np.array(raw_est["ends"][end]["point_m"])) * 1e3).tolist() for end in ("S", "E")}
    base = load_calib_pose(base_path)
    rec = json.loads((EVIDENCE / "scan.json").read_text())["calib"]
    with np.load(SCAN / "scan.npz") as data:
        R_wl, spread = laser_rotation(data["T_world_optical"], calib_matrix(rec["xyz"], rec["rpy"]))
    deltas = [taught[end] - predicted[end] for end in fp.ENDS]
    # Match X/Z. Y remains the production start-touch (Traverse) measurement.
    projected = [delta * np.array([1., 0., 1.]) for delta in deltas]
    fix = handeye_translation_fix([(R_wl, delta) for delta in projected])
    candidate = OUT / "eoat_kiro_handeye_3g_candidate.yaml"
    write_handeye_calib(base_path, np.asarray(base["xyz"]) + fix["mean_m"], [
        "3G P1 I/J operational translation refit 2026-11-13 11:33; source scan 20261113-113100_scan.",
        "Fit residual after current root aim, wire model and all target adjustments; existing adjustments kept.",
        f"Mean World X/Z residual (Y held): {(np.mean(projected, axis=0) * 1e3).tolist()} mm.",
        "Rotation unchanged: two taught ends do not identify a general 6-DOF hand-eye transform.",
        "This includes robot/wire/teaching/estimator errors; same-data fit is not independent accuracy validation.",
        f"Evidence and replay: {OUT}; original 1G file and raw scans preserved.",
    ], out_path=candidate)
    replay = scan_copy("calibrated")
    t = time.perf_counter()
    candidate_reused = RESUME and (replay / "hongik_estimate/estimate.json").is_file()
    if not candidate_reused:
        ke.run_kiro_estimate(replay, weld_direction="S->E", calib_path=candidate, log=lambda s: print(s, flush=True))
    seed = teaching["start"]["joint_state"]
    folder, after = fp.write_four_pass_teaching(replay, None, orientations, position="3G",
        out_dir=OUT / "four_pass_3G", ik_seed=(seed["names"], seed["positions_rad"]))
    timings["candidate_estimate_targets_write_s"] = time.perf_counter() - t
    rows = {}
    for end in fp.ENDS:
        corrected = aim_from_tcp(*after[1][end], wire)
        rows[end] = {"taught_wire_world_m": taught[end].tolist(),
                     "before_wire_world_m": predicted[end].tolist(),
                     "after_wire_world_m": corrected.tolist(),
                     "taught_minus_before_mm": ((taught[end] - predicted[end]) * 1e3).tolist(),
                     "taught_minus_after_mm": ((taught[end] - corrected) * 1e3).tolist()}
    for k in fp.PASSES:
        assert read_pass_teaching_reference(folder / f"pass_{k}.yaml", k)["requires_ik"]
        for end in fp.ENDS:
            if before[k].get("posture_3g") is not None:
                np.testing.assert_array_equal(before[k][end][1], after[k][end][1])
    u_taught = taught["goal"] - taught["start"]
    u_taught /= np.linalg.norm(u_taught)
    report = {"reference_scan": str(SCAN), "candidate": str(candidate), "applied": False,
        "fit_scope": "3G current P1 wire-target XZ residual; Y held; hand-eye rpy unchanged",
        "validation": "offline raw replay; I/J are fitting data, not held-out ground truth; no robot motion or IK",
        "baseline_replay_endpoint_change_mm": baseline_difference,
        "scan_seam_u": est["u"], "taught_seam_u": u_taught.tolist(),
        "scan_teaching_direction_difference_deg": angle(est["u"], u_taught),
        "scan_seam_from_vertical_deg": angle(est["u"], [0, 0, 1]),
        "taught_seam_from_vertical_deg": angle(u_taught, [0, 0, 1]),
        "scan_normal_from_Y_deg": angle(est["n_plate"], [0, 1, 0]),
        "scan_normal_world": est["n_plate"], "bevel_toward_world": est["groove"]["bevel_world"],
        "scan_orientation_spread_deg": spread, "laser_translation_delta_mm": (fix["mean_m"] * 1e3).tolist(),
        "world_translation_delta_mm": (R_wl @ fix["mean_m"] * 1e3).tolist(),
        "base_xyz_m": base["xyz"], "candidate_xyz_m": load_calib_pose(candidate)["xyz"],
        "wire_model_m": np.asarray(wire).tolist(), "target_adjustment": before[1]["target_adjustment"],
        "endpoint_comparison": rows, "generated_pass_folder": str(folder), "timing_s": timings,
        "timing_note": {"baseline_estimate_reused": baseline_reused, "candidate_estimate_reused": candidate_reused,
                        "reused_estimate_runtime_excluded": True},
        "robot_motion_s": 0, "pass_target_changes_mm": {
            str(k): {end: ((after[k][end][0] - before[k][end][0]) * 1e3).tolist() for end in fp.ENDS}
            for k in fp.PASSES}}
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"comparison": rows, "timing_s": timings}, ensure_ascii=False, indent=2), flush=True)
