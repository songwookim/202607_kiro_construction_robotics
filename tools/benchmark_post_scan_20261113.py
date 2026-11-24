"""Offline before/after replay of target calculation + pass YAML writing.

Reads the original scan; all outputs/history go to a temporary directory.
Excludes estimation, model fetch, IK solving, UI and robot movement. The baseline
restores the original cap-strip loop and the GUI's duplicate target calculation.
"""
import inspect
import json
from pathlib import Path
import statistics
import tempfile
import time
from unittest.mock import patch

import numpy as np
import yaml

from construct_robot.application import kiro_estimate as ke, scan_four_pass as fp


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b, (a, b)


def main():
    scan = Path('/home/irs/ros2_ws/scan_data/kiro_scan_3g/20261113-051444_scan')
    orientations = fp.load_pass_orientations(weld_position='3G')
    seed = orientations[1]['joints']    # identical placeholder in both arms; IK solving is excluded
    optimized = ke.cap_aim_3g
    source = inspect.getsource(optimized)
    old_source = source.replace('strip = X[near]', 'strip = None').replace(
        'np.floor(strip[:, 0] / 0.001)', 'np.floor(X[near, 0] / 0.001)').replace(
        'h = strip[index == i, 2]', 'h = X[near, 2][index == i]')
    assert old_source != source and 'h = X[near, 2][index == i]' in old_source
    namespace = dict(ke.__dict__)
    exec(old_source, namespace)
    baseline = namespace['cap_aim_3g']
    timings = {'before_s': [], 'after_s': []}
    reference = None
    with tempfile.TemporaryDirectory(prefix='post_scan_benchmark_') as temp:
        root = Path(temp)
        with patch.object(fp, 'history_dir', return_value=root / 'history'):
            for trial in range(3):
                # Alternate order to reduce cache/load bias.
                for name in (('before_s', 'after_s') if trial % 2 == 0 else ('after_s', 'before_s')):
                    with patch.object(ke, 'cap_aim_3g', baseline if name == 'before_s' else optimized):
                        started = time.perf_counter()
                        if name == 'before_s':
                            fp.four_pass_targets(scan, None, orientations, position='3G')
                            kwargs = {'ik_seed': seed}
                        else:
                            kwargs = {'resolve_ik_seed': lambda targets: seed}
                        folder, targets = fp.write_four_pass_teaching(
                            scan, None, orientations, position='3G', out_dir=root / name, **kwargs)
                        timings[name].append(time.perf_counter() - started)
                    documents = []
                    for k in fp.PASSES:
                        doc = yaml.safe_load((folder / f'pass_{k}.yaml').read_text())
                        doc.pop('timestamp')
                        documents.append(doc)
                    if reference is None:
                        reference = targets, documents
                    equal(reference[0], targets)
                    equal(reference[1], documents)
                    print(name, timings[name][-1], 'exact_output_match=True', flush=True)
    before, after = (statistics.median(timings[k]) for k in ('before_s', 'after_s'))
    print(json.dumps(dict(scan=str(scan), points=2205394, **timings,
                          median_before_s=before, median_after_s=after,
                          reduction_percent=100 * (1-after/before), exact_output_match=True,
                          robot_motion_s=0), indent=2))


if __name__ == '__main__':
    main()
