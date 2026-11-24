"""Centre the already generated P3 laterally; preserve its heights and end insets. No ROS I/O."""
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import hashlib, json
import numpy as np
import yaml
from construct_robot.application import scan_four_pass as fp
from construct_robot.application.kiro_estimate import _groove_end_frame
from construct_robot.application.scan_correction import history_dir, load_estimate_detail
from construct_robot.core.scan_reference import aim_from_tcp
from construct_robot.io.teaching_yaml import atomic_yaml, read_pass_teaching_reference

out = Path(__file__).resolve().parent
scan = Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-164517_scan')
folder = fp.four_pass_dir(scan, '3G')
target = folder / 'pass_3.yaml'
archive = history_dir(scan) / 'four_pass_3G/pass_3.yaml'
assert not (out / 'current_pass_report.json').exists()
before_bytes = target.read_bytes()
before = yaml.safe_load(before_bytes)
assert before['requires_ik']
assert not before.get('correction_history')
assert not before['generated_from'].get('touch_correction')
assert not before['generated_from'].get('endpoint_adjustments_world_m')
(out / 'before/current_pass_3.yaml').write_bytes(before_bytes)
archive_bytes = archive.read_bytes() if archive.exists() else None
if archive_bytes is not None:
    (out / 'before/archived_pass_3.yaml').write_bytes(archive_bytes)
preserved = {p: p.read_bytes() for p in folder.glob('pass_*.yaml') if p != target}
est_bytes = (scan / 'hongik_estimate/estimate.json').read_bytes()
est = json.loads(est_bytes)
wire = load_estimate_detail(scan)['passes'][2]['L_m']
shift = fp.load_target_adjustment('3G')['tcp_shift_world_m']
doc = deepcopy(before)
rows = {}
for end, names, weld in [('start', ('weld_start', 'weld_start_wait', 'weld_wait'), 'weld_start'),
                         ('goal', ('weld_end', 'weld_goal_wait', 'weld_finish'), 'weld_end')]:
    info = doc['generated_from']['cap_aim_3g'][end]
    assert info['method'] == 'cap_rule', 'Review pre-existing taught/manual adjustments before changing this file'
    origin, u, w, n, inward, _ = _groove_end_frame(est, end)
    delta = w * (0.5 * info['opening_mm'] - info['aim_across_mm']) * 1e-3
    for name in names:
        pose = doc['poses'][name]['tcp_pose_world']
        p = np.array([pose['position_m'][a] for a in 'xyz']) + delta
        pose['position_m'] = dict(zip('xyz', map(float, p)))
        assert pose['orientation_xyzw'] == before['poses'][name]['tcp_pose_world']['orientation_xyzw']
    old_info = deepcopy(info)
    info['aim_across_mm'] = 0.5 * info['opening_mm']
    info['operator_centre_override'] = {'opening_fraction': 0.5, 'previous_across_mm': old_info['aim_across_mm'],
                                      'height_and_inset_preserved': True}
    pose = doc['poses'][weld]['tcp_pose_world']
    tip = aim_from_tcp([pose['position_m'][a] for a in 'xyz'],
                      [pose['orientation_xyzw'][a] for a in 'xyzw'], wire)
    local = np.linalg.solve(np.c_[u * inward, w, n], tip - shift - origin) * 1000
    np.testing.assert_allclose(local, [info['end_inset_mm'], info['opening_mm']/2., info['aim_height_mm']], atol=1e-8)
    rows[end] = {'delta_world_mm': (delta*1000).tolist(), 'local_inward_across_height_mm': local.tolist(),
                 'opening_mm': info['opening_mm']}
doc['timestamp'] = datetime.now().astimezone().isoformat(timespec='seconds')
doc['generated_from']['estimate_sha256'] = hashlib.sha256(est_bytes).hexdigest()
prepared = out / 'pass_3_centred.yaml'
atomic_yaml(prepared, doc)
assert read_pass_teaching_reference(prepared, 3)['requires_ik']
assert target.read_bytes() == before_bytes
assert (archive.read_bytes() if archive.exists() else None) == archive_bytes
assert all(p.read_bytes() == content for p, content in preserved.items())
assert (scan / 'hongik_estimate/estimate.json').read_bytes() == est_bytes
atomic_yaml(target, doc)
atomic_yaml(archive, doc)
assert target.read_bytes() == archive.read_bytes()
assert all(p.read_bytes() == content for p, content in preserved.items())
report = {'pass_file': str(target), 'rows': rows, 'other_passes_preserved': True,
          'height_inset_orientation_preserved': True, 'requires_ik': True, 'robot_motion': False,
          'runtime': 'Reload P3 to use this file. Restart the GUI before a new automatic scan/generation; its process predates the updated source.'}
(out / 'current_pass_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
