"""KIRO seam estimate of a recorded scan (separate process; no ROS, no robot motion).

    python3 -m construct_robot.nodes.kiro_scan_estimate <scan_dir> [--weld-direction E->S] [--calib CALIB]

Writes <scan_dir>/hongik_estimate (estimate.json, kiro/pass_<k>[_info].yaml) and prints one line "RESULT <json>".
"""

import argparse
import json
import sys

from construct_robot.core.scan_reference import WORLD_BEVEL_DIRECTIONS


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scan_dir")
    ap.add_argument("--weld-direction", choices=("E->S", "S->E"), default="E->S")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--cap-surface-band", action="store_true", help="P3-only fallback for a covered groove")
    ap.add_argument("--check-coverage", action="store_true", help="validate both scan ends before fitting")
    ap.add_argument("--post-weld-reference", help="verified earlier scan of this specimen for the bevel side")
    ap.add_argument("--post-weld-opening", action="store_true", help="fit the opening of a welded specimen from its design section and selected World bevel")
    bevel = ap.add_mutually_exclusive_group()
    bevel.add_argument("--bevel-reference", help="pre-weld scan whose bevel side stays fixed")
    bevel.add_argument("--bevel-direction", choices=WORLD_BEVEL_DIRECTIONS, help="fixed bevel direction in World")
    ap.add_argument("--cap-pass", type=int, choices=(3, 4), help="use the measured bead band for this cap pass")
    a = ap.parse_args(argv)
    from construct_robot.application.kiro_estimate import run_kiro_estimate
    try:
        report = run_kiro_estimate(a.scan_dir, weld_direction=a.weld_direction, calib_path=a.calib, allow_surface_band=a.cap_surface_band,
                                   check_coverage=a.check_coverage, post_weld_reference=a.post_weld_reference, cap_pass=a.cap_pass,
                                   bevel_reference=a.bevel_reference, bevel_direction=a.bevel_direction,
                                   post_weld_opening=a.post_weld_opening,
                                   log=lambda text: print(text, file=sys.stderr, flush=True))
    except Exception as error:                     # GrooveEstimateError carries the operator's reason
        report = {"status": "REFUSED" if type(error).__name__ == "GrooveEstimateError" else "ERROR",
                  "estimator": "kiro", "message": f"{type(error).__name__}: {error}"}
    print("RESULT " + json.dumps(report, default=str), flush=True)
    return 0 if report["status"] == "OK" else 1


if __name__ == "__main__":
    sys.exit(main())
