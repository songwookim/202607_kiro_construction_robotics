"""H-beam 3G reference ("near ground truth") weld places (operator 2026-11-23).

The operator welded H-beam 3G root (P1) and cap (P2) on 11-23 from taught I/O/P/J/K/L and the wire touched the
groove 1.6 / 1.1 mm before the taught START: those postures, their relative positions and the touched points are
taken as close to the truth. Taking the specimen out and putting it back moves it a little, so a later scan-based
position correction uses them as a prior, not as fixed values: compare() reports how far a scanned seam is from them
and fuse() blends the two by their uncertainties (the reference counts less the farther the scan is; beyond the gate
the reference is not used and the reason is given).

The places are kept in World and in the H-beam model frame (hongik_hbeam_link, with the placement in use when they
were taught), so after a re-seat plus a new placement calibration reference_points(world_from_model=...) moves them
with the beam. Pure data + math; nothing here moves the robot.
"""

import math
from pathlib import Path

import numpy as np
import yaml

from construct_robot.io.teaching_yaml import teaching_config_dir

SCHEMA = "construct_robot.hbeam_reference_truth/1"
REFERENCE_SIGMA_MM = 2.0     # specimen out / in (operator: "시편 빼고 끼우는 과정에서 에러가 있을 수 있음")
GATE_MM = 10.0               # a scan farther than this from the reference: the reference is not used
POINTS = ("start", "end", "contact")


def reference_path(position="3G"):
    return teaching_config_dir() / f"hbeam_reference_truth_{position.lower()}.yaml"


def load_reference(position="3G", path=None):
    path = Path(path or reference_path(position))
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if doc.get("schema") != SCHEMA or doc.get("welding_position") != position:
        raise ValueError(f"{path.name}: not an H-beam {position} reference")
    return doc


def reference_points(doc, k, world_from_model=None):
    """{"start", "end", "contact": World xyz (m) as np arrays} of pass k. world_from_model (4x4): the beam's
    current placement - the points follow the beam from their model-frame coordinates."""
    row = doc["passes"][int(k)]
    out = {}
    for name in POINTS:
        if world_from_model is not None and row.get("model_m", {}).get(name) is not None:
            out[name] = (np.asarray(world_from_model, float) @ np.r_[row["model_m"][name], 1.0])[:3]
        else:
            out[name] = np.asarray(row["world_m"][name], float)
    return out


def _seam_axes(start, end):
    d = np.asarray(end, float) - np.asarray(start, float)
    return d / np.linalg.norm(d)


def compare(doc, k, start_world, end_world, world_from_model=None):
    """Scanned START / END (World m) against pass k's reference: per point the distance and the part along the seam
    (mm), the seam direction change (deg), and reasons when beyond GATE_MM."""
    ref = reference_points(doc, k, world_from_model)
    axis = _seam_axes(ref["start"], ref["end"])
    result, reasons = {}, []
    for name, scanned in (("start", start_world), ("end", end_world)):
        delta = (np.asarray(scanned, float) - ref[name]) * 1e3
        along = float(delta @ axis)
        result[name] = {"delta_mm": delta.tolist(), "distance_mm": float(np.linalg.norm(delta)),
                        "along_mm": along, "across_mm": float(np.linalg.norm(delta - along * axis))}
        if result[name]["distance_mm"] > GATE_MM:
            reasons.append(f"P{k} {name} {result[name]['distance_mm']:.1f} mm from the reference (> {GATE_MM:g} mm)")
    scanned_axis = _seam_axes(start_world, end_world)
    result["direction_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(scanned_axis @ axis)))))
    result["reasons"] = reasons
    return result


def fuse(doc, k, start_world, end_world, scan_sigma_mm, world_from_model=None, reference_sigma_mm=REFERENCE_SIGMA_MM):
    """Inverse-variance blend of the scanned START / END with pass k's reference (World m). A point beyond GATE_MM
    keeps the scan value (the reference is not used for it). Returns {"start", "end", "weight_reference",
    "used_reference": {point: bool}, "comparison"}."""
    if not scan_sigma_mm > 0 or not reference_sigma_mm > 0:
        raise ValueError("sigmas must be positive")
    comparison = compare(doc, k, start_world, end_world, world_from_model)
    ref = reference_points(doc, k, world_from_model)
    w = scan_sigma_mm ** 2 / (scan_sigma_mm ** 2 + reference_sigma_mm ** 2)       # the reference's weight
    out, used = {}, {}
    for name, scanned in (("start", start_world), ("end", end_world)):
        scanned = np.asarray(scanned, float)
        used[name] = comparison[name]["distance_mm"] <= GATE_MM
        out[name] = (1 - w) * scanned + w * ref[name] if used[name] else scanned
    return {**out, "weight_reference": w, "used_reference": used, "comparison": comparison}
