"""Protect the column recess and exclude its magnet returns from 3G placement."""

from itertools import product
import json
from pathlib import Path
from tempfile import mkdtemp
import warnings

import numpy as np
import yaml


DESIGN_ID = "hbeam_final_20261106"
POCKET_ID = "hbeam_column_magnet_pocket"
OPTICAL_KEEPOUT_STATUS = "hbeam_optical_keepout=v1"


def column_recess_bounds(model):
    pieces = {piece["id"]: np.asarray(piece["vertices_m"], float) for piece in model["pieces"]}
    near = pieces["COLUMN_725_flange_lo"]
    far = pieces["COLUMN_725_flange_hi"]
    web = pieces["COLUMN_725_web"]
    low = np.array([near[:, 0].max(), near[:, 1].min(), min(near[:, 2].min(), far[:, 2].min())])
    high = np.array([far[:, 0].min(), web[:, 1].min(), max(near[:, 2].max(), far[:, 2].max())])
    if not np.all(np.isfinite([low, high])) or np.any(low >= high):
        raise ValueError("Invalid front recess in the H-beam design model")
    return low, high


def column_recess_vertices(model, measured_pose, scan_pose):
    low, high = column_recess_bounds(model)
    corners = np.array(list(product(*zip(low, high))))
    measured_in_scan = np.linalg.solve(scan_pose, measured_pose)
    measured_corners = corners @ measured_in_scan[:3, :3].T + measured_in_scan[:3, 3]
    all_corners = np.vstack((corners, measured_corners))
    return list(product(*zip(all_corners.min(axis=0).tolist(), all_corners.max(axis=0).tolist())))


def exclude_magnet_returns(teach, model, placement, profiles):
    """Trim the dominant near surface inside the recess, leaving the joint rays available to the fit."""
    low, high = column_recess_bounds(model)
    tolerance = 3 * float(model["fabrication_tolerance"]["value_m"])
    if not 0 < tolerance < high[1] - low[1]:
        raise ValueError("Invalid fabrication tolerance for the H-beam recess")
    transform = placement["T"]
    result, removed = dict(profiles), {}
    for name in ("start", "end"):
        x_frames, z_frames = profiles[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            x, z = np.nanmedian(x_frames, axis=0), np.nanmedian(z_frames, axis=0)
        optical = np.asarray(teach[name]["teach_point"]["T_base_opt"], float)
        local = np.column_stack((x, np.zeros_like(x), z)) * .001
        base = local @ optical[:3, :3].T + optical[:3, 3]
        points = (base - transform[:3, 3]) @ transform[:3, :3]
        depth = points[:, 1]
        inside = np.all((low <= points) & (points <= high), axis=1) & (depth < high[1] - tolerance)
        distances = np.sort(depth[inside])
        if distances.size < 3:
            continue
        ends = np.searchsorted(distances, distances + tolerance, side="right")
        sizes = ends - np.arange(distances.size)
        first = int(np.argmax(sizes))
        if sizes[first] * 2 <= distances.size:
            continue
        centre = np.median(distances[first:ends[first]])
        exclude = inside & (np.abs(depth - centre) <= tolerance)
        result[name] = tuple(np.where(exclude[None, :], np.nan, array) for array in (x_frames, z_frames))
        removed[name] = {"columns": int(np.count_nonzero(exclude)), "depth_model_mm": float(centre * 1000)}
    return result, removed


def protect_column_recess(setup_file, out_root, context, joint_input, placement_file):
    """Build an assembly for scanning that covers the recess in both measured placements."""
    from hongik_scan_ros.kiro_case import design_model_path
    from scan_l0.hbeam_teach_placement import load_placement
    from scan_l0.kiro_joint_spec import load_design_model

    setup_path = Path(setup_file).expanduser().resolve()
    setup = yaml.safe_load(setup_path.read_text())
    if not (setup.get("assembly") or {}).get("design_model"):
        return setup_file
    model = load_design_model(design_model_path(setup, setup_path, context))["doc"]
    if model.get("id") != DESIGN_ID:
        return setup_file
    measured_pose = load_placement(placement_file)["T"]
    vertices = column_recess_vertices(model, measured_pose, joint_input["T_base_model"])
    model["pieces"] = [part for part in model["pieces"] if part["id"] != POCKET_ID]
    model["pieces"].append({"id": POCKET_ID, "part": "COLUMN_725", "tag": "fixture", "vertices_m": vertices})

    out = Path(out_root).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    record = Path(mkdtemp(prefix=".web_scan_", dir=out))
    model_path = record / "design_with_column_recess.json"
    model_path.write_text(json.dumps(model, indent=2) + "\n")
    setup["assembly"]["design_model"] = str(model_path)
    setup["assembly"]["source"] += "; the front column recess is reserved for movable magnets in 3G scans"
    captured_setup = record / "setup.yaml"
    captured_setup.write_text(yaml.safe_dump(setup, sort_keys=False, allow_unicode=True))
    return str(captured_setup)


def exclude_keepout_from_optics(request, output):
    """Let end estimation render the physical CAD alongside the original joint spec."""
    spec = request.get("joint_spec")
    if not spec:
        return
    path = Path(spec["path"])
    scene_path = path.with_name("assembly_scene.json")
    if not scene_path.is_file():
        return
    scene = json.loads(scene_path.read_text())
    physical = [piece for piece in scene["pieces"] if piece["id"] != POCKET_ID]
    if len(physical) == len(scene["pieces"]):
        return
    destination = output / "optical_geometry"
    destination.mkdir(exist_ok=True)
    spec_copy = destination / path.name
    spec_copy.write_bytes(path.read_bytes())
    scene["pieces"] = physical
    scene["id"] += "_optical"
    (destination / scene_path.name).write_text(json.dumps(scene, indent=2) + "\n")
    request["joint_spec"] = {**spec, "path": str(spec_copy)}
