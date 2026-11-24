"""Offline six-landmark 3G operational hand-eye translation refit; no ROS I/O.

I/J = wall TOP, O/K = bevel/root, P/L = bevel TOP. These captures came
from Welding shortcuts, not the older Scan landmark file (I/J = wall ROOT).
Preserve the active wire model, rotation, length policy and target adjustments.
Subtract the existing common target correction before fitting its residual,
so that the same correction is not applied twice. End insets are work policy,
not physical landmark observations, and are excluded from calibration fitting.
This identifies a local operational offset, not a universal physical hand-eye.
"""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import csv
import hashlib
import json
import shutil
import time

import numpy as np
import yaml

from construct_robot.application import kiro_estimate as ke, scan_four_pass as fp
from construct_robot.application import scan_correction as sc, pass_postures as pp
from construct_robot.core.scan_calib import calib_matrix, laser_rotation, handeye_translation_fix
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.scan_calib import load_calib_pose, write_handeye_calib
from construct_robot.io.teaching_yaml import read_pass_teaching_reference

OUT = Path(__file__).resolve().parent
EVIDENCE = OUT / "evidence"
KEYS = "IOPJKL"
# This session: IOP lower S, JKL upper E, confirmed from measured heights.
END_BY_KEY = {key: "S" if key in "IOP" else "E" for key in KEYS}
SCAN = Path("/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-185255_scan")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def angle(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1))))


def features(est):
    """Raw scan geometry, without wire radius, target trims or endpoint insets."""
    n, w = np.asarray(est["n_plate"]), np.asarray(est["groove"]["bevel_world"])
    depth = est["groove"]["depth_mm"] * 1e-3
    lateral = depth * np.tan(np.radians(est["groove"]["bevel_deg_from_vertical"]))
    rows = []
    for key in KEYS:
        end = END_BY_KEY[key]
        root, wall = np.asarray(est["ends"][end]["point_m"]), np.asarray(est["corner2"][end])
        rows.append(wall + depth * n if key in "IJ" else root if key in "OK" else root + depth * n + lateral * w)
    return np.array(rows)


def statistics(residual):
    mm = np.asarray(residual) * 1e3
    return {"rms_3d_mm": float(np.sqrt(np.mean(np.sum(mm * mm, axis=1)))),
            "max_3d_mm": float(np.max(np.linalg.norm(mm, axis=1))),
            "max_abs_xyz_mm": np.max(np.abs(mm), axis=0).tolist()}


def main():
    manifest = json.loads((EVIDENCE / "manifest.json").read_text())
    for name, row in manifest.items():
        path = Path(row["source"]) if name == "scan.npz" else EVIDENCE / name
        assert digest(path) == row["sha256"], f"Evidence changed: {path}"
    original = json.loads((EVIDENCE / "original_estimate/estimate.json").read_text())
    cfg = EVIDENCE / "scan_teaching"
    base_path = cfg / "eoat_kiro_handeye_3g.yaml"
    base = load_calib_pose(base_path)
    meta = json.loads((EVIDENCE / "scan.json").read_text())
    with np.load(SCAN / "scan.npz") as raw:
        R_wl, spread = laser_rotation(raw["T_world_optical"], calib_matrix(meta["calib"]["xyz"], meta["calib"]["rpy"]))
    with ExitStack() as stack:
        stack.enter_context(patch.object(sc, "scan_teaching_dir", lambda: cfg))
        stack.enter_context(patch.object(fp, "scan_teaching_dir", lambda: cfg))
        stack.enter_context(patch.object(pp, "posture_directory", lambda _: EVIDENCE / "postures"))
        stack.enter_context(patch.object(fp, "history_dir", lambda _: OUT / "history"))
        detail = sc.load_estimate_detail(SCAN)
        wire = detail["passes"][0]["L_m"]
        teaching, observed = {}, []
        for key in KEYS:
            doc = yaml.safe_load((EVIDENCE / f"{key}.yaml").read_text())
            assert doc["capture_provenance"]["capture_source"] == "measured_joint_fk"
            teaching[key] = doc
            p = doc["tcp_pose_world"]
            observed.append(aim_from_tcp([p["position_m"][a] for a in "xyz"],
                                        [p["orientation_xyzw"][a] for a in "xyzw"], wire))
        observed = np.array(observed)
        assert observed[:3, 2].max() < observed[3:, 2].min(), "Upper/lower correspondence changed"
        assert original["ends"]["E"]["point_m"][2] > original["ends"]["S"]["point_m"][2]
        adjustment = yaml.safe_load((cfg / "four_pass_adjustment_3g.yaml").read_text())
        common = np.asarray(adjustment["tcp_shift_world_mm"]) * 1e-3
        insets = np.array([adjustment["start_shift_world_mm"]] * 3 + [adjustment["goal_shift_world_mm"]] * 3) * 1e-3
        raw_features = features(original)
        before = raw_features + common
        residual = observed - before
        fix = handeye_translation_fix([(R_wl, r) for r in residual])
        print(json.dumps({"initial_before": statistics(residual), "initial_translation_only": statistics(residual - residual.mean(0)), "additional_world_translation_mm": (residual.mean(0)*1e3).tolist()}, indent=2), flush=True)
        candidate = OUT / "eoat_kiro_handeye_3g_candidate.yaml"
        write_handeye_calib(base_path, np.asarray(base["xyz"]) + fix["mean_m"], [
            "3G six-landmark operational translation refit 2026-11-13 18:56-18:58.",
            "Reference scan 20261113-185255_scan; I/J wall TOP, O/K bevel-root, P/L bevel TOP (measured FK + active wire vector).",
            "IOP = lower/S; JKL = upper/E. Mapped by measured height, not keyboard start/goal slot names.",
            "Existing four_pass_adjustment_3g common TCP shift subtracted before fitting; keep that file unchanged.",
            "Work endpoint insets excluded from physical landmark fit and retained unchanged in generated paths.",
            f"Additional World translation [mm]: {(residual.mean(axis=0) * 1e3).tolist()}.",
            "rpy unchanged. Local effective correction includes wire/robot/teaching error; not universal 6-DOF calibration.",
            "No extra wire-radius compensation; no forced correspondence of the old Scan I/J wall-root landmarks.",
            f"Frozen inputs and raw replay: {OUT}; fit residual is not independent physical validation.",
        ], out_path=candidate)
        replay = OUT / "replay" / SCAN.name
        replay.mkdir(parents=True, exist_ok=False)
        shutil.copy2(EVIDENCE / "scan.json", replay / "scan.json")
        (replay / "scan.npz").symlink_to(SCAN / "scan.npz")
        spec, tol, job = ke.specimen_spec()
        (OUT / "specimen_inputs.json").write_text(json.dumps({"spec": spec, "tol": tol, "job": job}, indent=2))
        stack.enter_context(patch.object(ke, "specimen_spec", lambda: (spec, tol, job)))
        orientations = fp.load_pass_orientations(weld_position="3G")
        before_targets = fp.four_pass_targets(SCAN, None, orientations, position="3G")
        t0 = time.perf_counter()
        ke.run_kiro_estimate(replay, weld_direction="S->E", calib_path=candidate, log=lambda msg: print(msg, flush=True))
        estimate_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        seed = teaching["I"]["joint_state"]
        folder, after_targets = fp.write_four_pass_teaching(replay, None, orientations, position="3G",
            out_dir=OUT / "four_pass_3G", ik_seed=(seed["names"], seed["positions_rad"]))
        targets_s = time.perf_counter() - t0
        after_est = json.loads((replay / "hongik_estimate/estimate.json").read_text())
        after = features(after_est) + common
        after_residual = observed - after
        # Full replay must reproduce the local translation to within 0.05 mm,
        # with no estimator/geometry switch. This is a software check, not a robot accuracy claim.
        np.testing.assert_allclose(after - before, np.broadcast_to(residual.mean(0), before.shape), atol=5e-5, rtol=0)
        assert after_est["groove"]["method"] == original["groove"]["method"]
        for key in ("length_mm", "root_gap_mm", "depth_mm"):
            assert abs(after_est["groove"][key] - original["groove"][key]) < 0.01
        for k in fp.PASSES:
            assert read_pass_teaching_reference(folder / f"pass_{k}.yaml", k)["requires_ik"]
            if before_targets[k].get("posture_3g") is not None:
                for end in fp.ENDS:
                    np.testing.assert_array_equal(before_targets[k][end][1], after_targets[k][end][1])
        # Rigid fit comparison only: do not turn a short-section teaching error into sensor rotation.
        A, B = before - before.mean(0), observed - observed.mean(0)
        U, s, Vt = np.linalg.svd(A.T @ B)
        rot = Vt.T @ np.diag([1., 1., np.linalg.det(Vt.T @ U.T)]) @ U.T
        rigid_residual = B - A @ rot.T
        pair_vectors = observed[3:] - observed[:3]
        pair_unit = pair_vectors / np.linalg.norm(pair_vectors, axis=1)[:, None]
        taught_u = pair_unit.mean(0); taught_u /= np.linalg.norm(taught_u)
        section = np.column_stack((original["groove"]["bevel_world"], original["n_plate"], original["u"]))
        holdout = {}
        for label, indices in {"wall_top_IJ": [0, 3], "bevel_root_OK": [1, 4], "bevel_top_PL": [2, 5]}.items():
            train = [i for i in range(6) if i not in indices]
            holdout[label] = statistics(residual[indices] - residual[train].mean(0))
        rows = {}
        for i, key in enumerate(KEYS):
            rows[key] = {"feature": "wall_top" if key in "IJ" else "bevel_root" if key in "OK" else "bevel_top",
                "end": "goal" if END_BY_KEY[key] == "E" else "start", "scan_end": END_BY_KEY[key], "wire_world_m": observed[i].tolist(),
                "raw_scan_world_m": raw_features[i].tolist(), "raw_scan_after_world_m": (after[i]-common).tolist(),
                "operational_before_world_m": before[i].tolist(), "operational_after_world_m": after[i].tolist(),
                "residual_before_mm": (residual[i]*1e3).tolist(), "residual_after_mm": (after_residual[i]*1e3).tolist(),
                "residual_after_across_normal_along_mm": (after_residual[i] @ section * 1e3).tolist(),
                "residual_to_work_inset_mm": ((after_residual[i]-insets[i])*1e3).tolist()}
        report = {"applied": False, "source_scan": str(SCAN), "candidate": str(candidate),
            "scope": "3G operational translation after existing common target correction; rpy unchanged",
            "landmark_convention": "I/J wall TOP; O/K bevel-root; P/L bevel TOP; not the older Scan landmark convention",
            "endpoint_mapping": END_BY_KEY, "wire_model_m": np.asarray(wire).tolist(), "existing_target_adjustment_preserved": adjustment,
            "additional_world_translation_mm": (residual.mean(0)*1e3).tolist(),
            "additional_laser_translation_mm": (fix["mean_m"]*1e3).tolist(),
            "base_xyz_m": base["xyz"], "candidate_xyz_m": load_calib_pose(candidate)["xyz"],
            "raw_geometry_mean_teaching_difference_mm": ((observed-raw_features).mean(0)*1e3).tolist(),
            "before": statistics(residual), "after": statistics(after_residual),
            "after_with_existing_work_insets": statistics(after_residual-insets),
            "rigid_fit_comparison_only": {**statistics(rigid_residual), "rotation_deg": angle([1,0,0], rot @ [1,0,0]),
                "full_rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(rot)-1)/2, -1, 1)))),
                "singular_values": s.tolist(), "applied": False},
            "leave_one_feature_pair_out": holdout, "landmarks": rows,
            "scan_seam_u": original["u"], "teaching_mean_seam_u": taught_u.tolist(),
            "scan_teaching_seam_angle_deg": angle(original["u"], taught_u),
            "scan_from_vertical_deg": angle(original["u"], [0,0,1]),
            "teaching_from_vertical_deg": angle(taught_u,[0,0,1]),
            "scan_normal_world": original["n_plate"], "bevel_toward_world": original["groove"]["bevel_world"],
            "scan_normal_from_Y_deg": angle(original["n_plate"],[0,1,0]),
            "taught_pair_distances_mm": dict(zip(["IJ", "OK", "PL"], (np.linalg.norm(pair_vectors,axis=1)*1e3).tolist())),
            "scan_attitude_spread_deg": spread, "replay_scan": str(replay), "four_pass_folder": str(folder),
            "target_delta_mm": {str(k): {end: ((after_targets[k][end][0]-before_targets[k][end][0])*1e3).tolist()
                                             for end in fp.ENDS} for k in fp.PASSES},
            "validation": "frozen raw replay and parser checks; no IK, robot motion, or independent physical validation",
            "duration_s": {"estimate": estimate_s, "targets_and_write": targets_s}}
        (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        with (OUT / "landmark_residuals.csv").open("w") as stream:
            writer = csv.writer(stream); writer.writerow(["key", "feature", "dx_mm", "dy_mm", "dz_mm", "across_mm", "normal_mm", "along_mm"])
            for key, row in rows.items():
                writer.writerow([key,row["feature"],*row["residual_after_mm"],*row["residual_after_across_normal_along_mm"]])
        print(json.dumps({k:report[k] for k in ("candidate_xyz_m", "additional_world_translation_mm", "before", "after", "after_with_existing_work_insets", "scan_teaching_seam_angle_deg", "duration_s")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
