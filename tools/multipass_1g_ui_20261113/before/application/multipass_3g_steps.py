"""3G multipass, one stage at a time (operator 2026-11-12): the pieces behind the Sequence Builder's 3G step
buttons that are not existing actions - the start touch of a pass without its weld, and a straight move out of the
groove. No arc anywhere.

Order per pass (the panel's buttons): out of the groove → scan C → D → C (rescan) → Apply P# (MULTIPASS PARAMS) →
Load Selected Pass P# → [P1: touch correction, which applies P1 itself] → start touch only → look → out.
"""

import copy
import math

# the weld scenario up to and including its start touch; DO0 (touch voltage) goes off right after it as before ARC,
# then (no ARC follows) back ON as the scenario's own last row does - operator 2026-11-12: the touch sensor stays on
START_TOUCH_ONLY_STAGES = ("weld_wait", "start_wait", "start_safe", "start_contact", "touch_output_off",
                           "touch_output_on")
RETREAT_M = 0.100                     # as the pass's weld wait: 100 mm out of the groove
UP_3G = (0.0, 1.0, 0.0)               # World +Y toward the robot = out of the standing plate (the 3G touch axis)


def start_touch_only(steps):
    """Copies of one built weld scenario's rows up to its start touch (then DO0 off and back on): the robot stops at
    the touched START - no ARC, no weld motion; the touch sensor is left ON. ValueError unless the rows are one
    scenario whose START has a touch probe."""
    ids = {step.get("weld_scenario_id") for step in steps if step.get("weld_scenario_id") is not None}
    if len(ids) != 1:
        raise ValueError(f"expected one built weld scenario, found {len(ids)}")
    contact = next((step for step in steps if step.get("weld_scenario_stage") == "start_contact"), None)
    if contact is None or not contact.get("start_touch_probe"):
        raise ValueError("the START has no touch probe: switch Traverse (START touch) on and build again")
    kept = [copy.deepcopy(step) for step in steps if step.get("weld_scenario_stage") in START_TOUCH_ONLY_STAGES]
    if [step.get("weld_scenario_stage") for step in kept][-3:] != ["start_contact", "touch_output_off",
                                                                     "touch_output_on"]:
        raise ValueError("the built scenario has no start touch followed by DO0 off / on")
    if any(step.get("type") == "digital_weld" for step in kept):
        raise ValueError("an ARC row would remain")
    for step in kept:
        step["start_touch_check_only"] = True
    return kept


# Operator 2026-11-13 04:4x - the 3G multipass auto sequence, per pass: scan C -> D -> C (groove estimate) -> Apply P# (MULTIPASS PARAMS + posture) -> 3 Load P# -> Build Weld Scenario -> Execute (ARC) -> torch
# wire cut -> D (the scan end pose); then wait there for Play before the next pass. The last pass ends at D.
# The run first moves to D.
AUTO_PASSES = (1, 2, 3)
AUTO_STAGES = ("scan", "params", "load", "build", "weld", "cut", "to_d", "wait_play")


def auto_plan(passes=AUTO_PASSES):
    """[(pass, stage), ...] of the 3G multipass auto sequence (no Play wait after the last pass)."""
    passes = tuple(int(k) for k in passes)
    if not passes or list(passes) != sorted(set(passes)) or not set(passes) <= set(AUTO_PASSES):
        raise ValueError(f"passes must be increasing, from {AUTO_PASSES}")
    # operator 2026-11-13 05:0x: the run starts at D (joint move) before the first scan
    return [(passes[0], "to_d")] + [(k, stage) for k in passes for stage in AUTO_STAGES
                                    if not (stage == "wait_play" and k == passes[-1])]


def newest_estimated_scan(scan_root):
    """Only the newest recording may supply targets, even if its estimate is not ready yet."""
    from pathlib import Path
    scans = sorted((p for p in Path(scan_root).expanduser().glob("*_scan") if p.is_dir()),
                   key=lambda p: p.name)
    if not scans:
        return None, "3G 스캔 없음 - 먼저 1 스캔"
    scan = scans[-1]
    if not (scan / "scan.json").is_file():
        return None, f"최신 스캔 {scan.name} 저장 중 또는 저장 실패 - 이전 스캔은 사용하지 않음"
    if not (scan / "hongik_estimate" / "estimate.json").is_file():
        return None, (f"최신 스캔 {scan.name}의 추정이 아직 없음 (추정 중이거나 실패) - 'KIRO estimate: OK' 확인, "
                      "실패했으면 다시 1 스캔")
    return scan, None


def newest_scan_pass_folder(scan_root, folder_for_scan, passes=(1, 2, 3, 4)):
    """Check an already generated set without falling back to an older scan."""
    from pathlib import Path
    scan, why = newest_estimated_scan(scan_root)
    if scan is None:
        return None, why
    folder = Path(folder_for_scan(scan))
    missing = [k for k in passes if not (folder / f"pass_{k}.yaml").is_file()]
    if missing:
        return None, f"최신 스캔 {scan.name}의 패스 생성 중 또는 미생성: {missing} (이전 스캔 결과는 불러오지 않음)"
    return folder, None


def retreat_target(current, distance_m=RETREAT_M, up=UP_3G):
    """The TCP `distance_m` straight out along `up` from `current` (orientation kept). Moves away from the plate
    only: ValueError for a distance outside (0, 0.2] m or a direction that is not World +Y within 30 deg."""
    up = [float(v) for v in up]
    norm = math.sqrt(sum(v * v for v in up))
    if not math.isfinite(norm) or norm < 0.5:
        raise ValueError("invalid retreat direction")
    up = [v / norm for v in up]
    if up[1] < math.cos(math.radians(30.0)):
        raise ValueError("the retreat must point toward the robot (World +Y)")
    if not 0.0 < float(distance_m) <= 0.2:
        raise ValueError("retreat distance must be in (0, 200] mm")
    target = copy.deepcopy(current)
    target.position.x += up[0] * distance_m
    target.position.y += up[1] * distance_m
    target.position.z += up[2] * distance_m
    return target
