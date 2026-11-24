"""Next-pass targets from the post-weld rescan (Scan + 4 Passes, local 1G scan; no robot motion).

After pass k (and its torch clean) the cycle rescans the groove. Pass k+1's START / GOAL then follow:
  1. the specimen as it is now: the rescan is registered to the initial scan on the features welding never changes
     (core.specimen_fit - plate tops, groove-opening edges, plate ends); every pose of the pass moves rigidly with it
     (heat distortion, a knock);
  2. the deposit: at each end the wire tip is set on the measured groove surface (core.bead_surface) at its design
     lateral position - height only, along the plate normal. The penetration / bead height of the earlier passes
     sets it, and START and GOAL get their own heights (a bead that grows along the seam tilts the next pass).
The start touch still runs and has the last word on the height at START; with a good rescan it moves ~0 mm.
Any failure leaves the initial-scan targets in place (the cycle continues with the start touch alone) and is
reported; a measurement outside the gates below is a failure.
"""

from pathlib import Path

import numpy as np

from construct_robot.core.bead_surface import (
    BeadSurfaceError, frame_coordinates, groove_interior, landing_height, surface_profile,
)
from construct_robot.core.scan_reference import rotate_quat
from construct_robot.core.specimen_fit import SpecimenFitError, register_rescan, specimen_frame

MAX_ROTATION_DEG = 3.0          # the specimen turned more than this between passes: not a heat distortion
MAX_TRANSLATION_M = 0.008       # the registration's widest search
MAX_HEIGHT_CHANGE_M = 0.006     # wire tip height change from the initial target at one end
START_SIDE = ("start", "start_wait", "weld_wait")
GOAL_SIDE = ("goal", "goal_wait", "weld_finish")
_GROOVES = {}


class RescanTargetError(ValueError):
    pass


def reference_scan(scan_dir):
    """(points, frame_index, groove) of the initial scan, re-based to the current hand-eye calib (groove cached)."""
    from construct_robot.application.kiro_estimate import specimen_spec
    from construct_robot.application.wire_tip_pivot import _rebased_scan
    from construct_robot.core.groove_estimate import estimate_groove, plate_up
    points, index, T, used, _R = _rebased_scan(scan_dir)
    key = (str(Path(scan_dir).expanduser().resolve()), tuple(used["xyz"]), tuple(used["rpy"]))
    if key not in _GROOVES:
        spec, _tol, _job = specimen_spec()
        _GROOVES.clear()
        _GROOVES[key] = estimate_groove(points, index, T[:, :3, 3], spec=spec, up=plate_up(T[:, :3, 2], points))
    return points, index, _GROOVES[key]


def _moved(R, t, p):
    return R @ np.asarray(p, float) + t


def end_heights(frame, ref_Y, new_Y, aim):
    """Surface landing of one end's aim (World, reference specimen pose): dict in mm, dh_m = height change."""
    y = frame_coordinates(np.asarray(aim, float)[None, :], frame)[0]
    centres, bare = surface_profile(ref_Y, y[0], frame)
    _c, now = surface_profile(new_Y, y[0], frame)
    interior = groove_interior(centres, bare, frame["depth"])
    h_now, lat_used = landing_height(centres, now, interior, y[1])
    h_bare, _ = landing_height(centres, bare, interior, y[1])
    deposit = np.nanmax(np.where(interior, now - bare, np.nan))
    return {"along_mm": y[0] * 1e3, "aim_lateral_mm": y[1] * 1e3, "lateral_used_mm": lat_used * 1e3,
            "aim_height_mm": y[2] * 1e3, "surface_mm": h_now * 1e3, "bare_mm": h_bare * 1e3,
            "deposit_max_mm": float(deposit) * 1e3, "dh_m": h_now - y[2]}


def update_pass_row(row, R, t, normal_world, dh):
    """The four-pass target row moved by (R, t), each end's poses raised along the moved plate normal by
    dh[start | goal] (m). Orientations turn with R."""
    n = R @ np.asarray(normal_world, float)
    out = dict(row)
    for side, keys in (("start", START_SIDE), ("goal", GOAL_SIDE)):
        for key in keys:
            tcp, q = row[key]
            out[key] = ((_moved(R, t, tcp) + n * dh[side]).tolist(), rotate_quat(R, q).tolist())
        aim = row.get(f"aim_{side}")
        if aim is not None:
            out[f"aim_{side}"] = (_moved(R, t, aim) + n * dh[side]).tolist()
    geometry = row.get("weave_geometry")
    if geometry:
        out["weave_geometry"] = dict(geometry, **{k: (R @ np.asarray(geometry[k], float)).tolist()
                                                  for k in ("normal_world", "transverse_vector_world") if k in geometry})
    out["rescan_applied"] = True
    return out


def rescan_pass_update(ref_scan_dir, rescan_dir, row):
    """(new row, report) of one pass from the rescan after the previous pass. Raises RescanTargetError."""
    try:
        ref_points, ref_index, groove = reference_scan(ref_scan_dir)
        from construct_robot.application.wire_tip_pivot import _rebased_scan
        points, index, _T, _used, _R = _rebased_scan(rescan_dir)
        R, t, registration = register_rescan(ref_points, ref_index, groove, points, index)
    except (OSError, KeyError, ValueError, SpecimenFitError) as error:
        raise RescanTargetError(f"rescan registration failed: {error}") from error
    # t is about the World origin (metres away); the move that matters is the root's at both plate ends
    moved_m = max(np.linalg.norm(registration[k]) for k in ("root_S_move_mm", "root_E_move_mm")) * 1e-3
    registration["root_move_max_mm"] = moved_m * 1e3
    if registration["rotation_deg"] > MAX_ROTATION_DEG or moved_m > MAX_TRANSLATION_M:
        raise RescanTargetError(f"specimen moved {moved_m * 1e3:.1f} mm / {registration['rotation_deg']:.2f}"
                                f" deg since the initial scan (limit {MAX_TRANSLATION_M * 1e3:.0f} mm / "
                                f"{MAX_ROTATION_DEG:.0f} deg)")
    frame = specimen_frame(groove)
    ref_Y = frame_coordinates(ref_points, frame)
    new_Y = frame_coordinates((points - t) @ R, frame)          # the rescan back in the reference pose
    ends, dh = {}, {}
    for side in ("start", "goal"):
        aim = row.get(f"aim_{side}")
        if aim is None:
            raise RescanTargetError(f"the pass target has no {side} wire tip")
        try:
            ends[side] = end_heights(frame, ref_Y, new_Y, aim)
        except BeadSurfaceError as error:
            raise RescanTargetError(f"{side}: {error}") from error
        dh[side] = ends[side].pop("dh_m")
        if abs(dh[side]) > MAX_HEIGHT_CHANGE_M:
            raise RescanTargetError(f"{side}: surface {ends[side]['surface_mm']:.1f} mm vs target "
                                    f"{ends[side]['aim_height_mm']:.1f} mm ({dh[side] * 1e3:+.1f} mm, limit "
                                    f"{MAX_HEIGHT_CHANGE_M * 1e3:.0f} mm)")
        ends[side]["height_change_mm"] = dh[side] * 1e3
    normal = np.asarray(groove["n"], float)
    report = {"rescan": str(rescan_dir), "reference_scan": str(ref_scan_dir),
              "registration": {k: registration[k] for k in ("rotation_deg", "translation_mm", "residual_mm",
                                                            "root_move_max_mm")},
              "root_move_mm": {k: registration[k] for k in ("root_S_move_mm", "root_E_move_mm")},
              "ends": ends}
    return update_pass_row(row, R, t, normal, dh), report


def summary(pass_number, report):
    """One log line."""
    e = report["ends"]
    reg = report["registration"]
    return (f"P{pass_number} from the rescan · specimen moved {reg['root_move_max_mm']:.2f} mm / "
            f"{reg['rotation_deg']:.2f} deg · START surface {e['start']['surface_mm']:.1f} mm "
            f"({e['start']['height_change_mm']:+.1f}) · GOAL surface {e['goal']['surface_mm']:.1f} mm "
            f"({e['goal']['height_change_mm']:+.1f}) · deposit max {e['start']['deposit_max_mm']:.1f} / "
            f"{e['goal']['deposit_max_mm']:.1f} mm")


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value)
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    return value


def prepare_next_pass(scan_step, rescan_dir):
    """Sequence worker, after a post-weld rescan of the Scan + 4 Passes cycle: store the next pass's new targets in
    scan_step["rescan_update"] (sequence_executor rebuilds that pass from it). Returns (applied, one log line);
    on any failure nothing is stored and the pass keeps its initial-scan targets."""
    info = scan_step.get("next_pass")
    if not info:
        return False, ""
    k = int(info["pass_number"])
    scan_step.pop("rescan_update", None)
    try:
        if not rescan_dir:
            raise RescanTargetError("the rescan saved no folder")
        row, report = rescan_pass_update(info["reference_scan"], rescan_dir, info["targets"])
    except RescanTargetError as error:
        scan_step["rescan_report"] = {"applied": False, "error": str(error), "rescan": str(rescan_dir)}
        return False, f"P{k} keeps the initial-scan targets (start touch still sets the height): {error}"
    scan_step["rescan_update"] = row
    scan_step["rescan_report"] = dict(_plain(report), applied=True)
    return True, summary(k, report)
