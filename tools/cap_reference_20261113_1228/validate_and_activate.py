"""Fit/validate the archived operator P3 I/J, then activate P3 only; no ROS calls.

The old global target adjustment is subtracted before fitting so generation
applies it exactly once. Preserve the cap posture and every other pass.
"""
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import numpy as np
import yaml

from construct_robot.application import scan_four_pass as fp
from construct_robot.application.scan_correction import load_estimate_detail, history_dir
from construct_robot.application.kiro_estimate import _groove_end_frame
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.teaching_yaml import atomic_yaml, read_pass_teaching_reference

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CFG = ROOT / "construct_description/config/scan_teaching"
EV = OUT / "evidence"
MANIFEST = json.loads((OUT / "manifest.json").read_text())
CANDIDATE = OUT / "cap_aim_reference_3g.yaml"
REF = CFG / "cap_aim_reference_3g.yaml"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs():
    for row in MANIFEST.values():
        if digest(Path(row["source"])) != row["sha256"]:
            raise RuntimeError(f"Input changed since capture: {row['source']}")


if (OUT / "activation_report.json").exists():
    raise SystemExit("Already activated; do not overwrite this evidence")
check_inputs()
reference = fp.load_cap_reference(CANDIDATE)
scan = Path(reference["reference_scan"])
est = json.loads((EV / "estimate.json").read_text())
tip_model = next(p["L_m"] for p in load_estimate_detail(scan)["passes"] if p["k"] == 3)
orientations = fp.load_pass_orientations(weld_position="3G")
before = fp.four_pass_targets(scan, None, orientations, position="3G")
with patch.object(fp, "load_cap_reference", lambda: reference):
    after = fp.four_pass_targets(scan, None, orientations, position="3G")
    with patch.object(fp, "history_dir", lambda _: OUT / "candidate_history"):
        candidate_folder, selected = fp.write_four_pass_teaching(
            scan, None, orientations, position="3G", passes=(3,), out_dir=OUT / "generated")

for k in (1, 2, 4):
    for name in fp.START_SIDE_POSES + fp.GOAL_SIDE_POSES:
        for a, b in zip(before[k][name], after[k][name]):
            np.testing.assert_array_equal(a, b)

folder = fp.four_pass_dir(scan, "3G")
current_pass = folder / "pass_3.yaml"
old_doc = yaml.safe_load(current_pass.read_text())
if (old_doc.get("generated_from") or {}).get("touch_correction") or old_doc.get("correction_history"):
    raise RuntimeError("Current P3 has additional correction history; reconcile before replacing")
old_pass_bytes = current_pass.read_bytes()
(EV / "operating_pass_3_before.yaml").write_bytes(old_pass_bytes)
preserve = {p: digest(p) for p in folder.glob("pass_*.yaml") if p.name != "pass_3.yaml"}
rows = {}
shift = fp.load_target_adjustment("3G")["tcp_shift_world_m"]
for end, label, slot in (("start", "I_start.yaml", "weld_start"), ("goal", "J_goal.yaml", "weld_end")):
    taught = yaml.safe_load((EV / label).read_text())["tcp_pose_world"]
    target = aim_from_tcp([taught["position_m"][a] for a in "xyz"],
                          [taught["orientation_xyzw"][a] for a in "xyzw"], tip_model)
    origin, u, w, n, inward, _ = _groove_end_frame(est, end)
    local = np.linalg.solve(np.c_[u * inward, w, n], target - shift - origin) * 1000
    opening = selected[3]["cap_aim_3g"][end]["opening_mm"]
    rule = reference["ends"][end]
    np.testing.assert_allclose([rule["inset_mm"], rule["opening_fraction"], rule["above_top_mm"]],
                               [local[0], local[1] / opening, local[2] - est["groove"]["depth_mm"]], atol=1e-12)
    tip = aim_from_tcp(*selected[3][end], tip_model)
    np.testing.assert_allclose(tip, target, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(selected[3][end][1], before[3][end][1])
    previous = old_doc["poses"][slot]["tcp_pose_world"]
    old_tip = aim_from_tcp([previous["position_m"][a] for a in "xyz"],
                           [previous["orientation_xyzw"][a] for a in "xyzw"], tip_model)
    rows[end] = {"fit_residual_mm": ((tip - target) * 1000).tolist(),
                 "change_from_operating_pass_tip_world_mm": ((tip - old_tip) * 1000).tolist(),
                 "old_operating_rule": old_doc["generated_from"]["cap_aim_3g"][end], "new_rule": rule}

generated = candidate_folder / "pass_3.yaml"
parsed = read_pass_teaching_reference(generated, 3)
assert parsed["requires_ik"] and not parsed.get("target_review_required")
check_inputs()
assert current_pass.read_bytes() == old_pass_bytes
archive = history_dir(scan) / "four_pass_3G/pass_3.yaml"
if archive.is_file():
    (EV / "archived_pass_3_before.yaml").write_bytes(archive.read_bytes())
atomic_yaml(REF, yaml.safe_load(CANDIDATE.read_text()))
atomic_yaml(current_pass, yaml.safe_load(generated.read_text()))
atomic_yaml(archive, yaml.safe_load(generated.read_text()))
assert fp.load_cap_reference()["id"] == reference["id"]
assert digest(current_pass) == digest(archive)
assert all(digest(p) == h for p, h in preserve.items())
assert all(digest(Path(row["source"])) == row["sha256"] for name, row in MANIFEST.items()
           if name != "previous_cap_reference.yaml")
report = {"reference_id": reference["id"], "scan": str(scan), "config": str(REF), "pass": str(current_pass),
          "ends": rows, "other_passes_unchanged": True, "cap_orientation_unchanged": True,
          "requires_ik_on_load": True, "robot_motion": False,
          "validation": "Fits archived I/J, not an independent physical accuracy test. Reload P3. "
                        "Restart the GUI to use the current code on subsequent scans."}
(OUT / "activation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps(report, ensure_ascii=False, indent=2))
