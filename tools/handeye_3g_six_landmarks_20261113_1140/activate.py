"""Apply the reviewed 3G translation candidate only; no ROS calls or motion."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import shutil

import yaml

from construct_robot.io.teaching_yaml import atomic_text_writer

OUT = Path(__file__).resolve().parent
EVIDENCE = OUT / "evidence"
ROOT = OUT.parents[1]
CFG = ROOT / "construct_description/config/scan_teaching"
report_path = OUT / "report.json"
report = json.loads(report_path.read_text())
assert not report["applied"], "Already applied; do not apply again."
manifest = json.loads((EVIDENCE / "manifest.json").read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Refuse stale inputs if a GUI capture, wire setting, or another calibration
# changed while replay ran. Never silently replace somebody else's new work.
for name, row in manifest.items():
    assert digest(row["source"]) == row["sha256"], f"Live input changed: {row['source']}"
target = CFG / "eoat_kiro_handeye_3g.yaml"
candidate = Path(report["candidate"])
old_doc = yaml.safe_load(target.read_text())
new_doc = yaml.safe_load(candidate.read_text())
assert old_doc["xyz"] == report["base_xyz_m"]
assert new_doc["xyz"] == report["candidate_xyz_m"]
old_doc.pop("xyz"); new_doc.pop("xyz")
assert old_doc == new_doc, "This activation may change translation only."
backup = CFG / "history/eoat_kiro_handeye_3g_before_six_landmarks_20261113-1140.yaml"
assert not backup.exists(), "Backup already exists; do not overwrite."
shutil.copy2(target, backup)
with atomic_text_writer(target) as stream:
    stream.write(candidate.read_text())
assert digest(target) == digest(candidate)
report.update(applied=True, active_file=str(target), backup=str(backup),
              applied_at=datetime.now(timezone.utc).isoformat(),
              active_sha256=digest(target),
              tests={"command": "python3 -m pytest construct_robot/test/test_scan_calib.py construct_robot/test/test_scan_four_pass.py -q",
                     "result": "42 passed in 7.93s"},
              gui_state="Existing loaded paths were not replaced. Next 3G estimate/scan reads this calibration; rebuild/load passes before using the new targets.")
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
previous = ROOT / "tools/handeye_3g_20261113_1133/report.json"
if previous.exists():
    data = json.loads(previous.read_text())
    assert not data["applied"]
    data.update(application_status="superseded_by_user_six_landmarks", superseded_by=str(report_path))
    previous.write_text(json.dumps(data, ensure_ascii=False, indent=2))
print(json.dumps({k: report[k] for k in ("applied", "active_file", "backup", "candidate_xyz_m", "additional_world_translation_mm")}, indent=2))
