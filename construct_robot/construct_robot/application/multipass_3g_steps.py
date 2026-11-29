"""1G/3G multipass, one stage at a time: the pieces behind the Sequence Builder's step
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


def auto_plan(passes=None, position="3G"):
    """[(pass, stage), ...] for 1G P1–P4 or 3G P1–P3; no final Play wait."""
    from construct_robot.application.scan_cycle_params import passes_for
    if position not in ("1G", "3G"):
        raise ValueError("position must be 1G or 3G")
    allowed = passes_for(position)
    passes = tuple(int(k) for k in (allowed if passes is None else passes))
    if not passes or list(passes) != sorted(set(passes)) or not set(passes) <= set(allowed):
        raise ValueError(f"passes must be increasing, from {allowed}")
    # operator 2026-11-13 05:0x: the run starts at D (joint move) before the first scan
    return [(passes[0], "to_d")] + [(k, stage) for k in passes for stage in AUTO_STAGES
                                    if not (stage == "wait_play" and k == passes[-1])]


def auto_rows(position="3G"):
    """The stage list the Sequence Builder's multipass tab shows (operator 2026-11-25 "hbeam 시퀀스 탭처럼"): the
    whole run P1 -> last pass, row 0 the first move to D."""
    return auto_plan(position=position)


def run_rows(rows, row, only=False):
    """Row indices of `rows` (auto_rows) a run started at `row` goes through: to the end, or `only` that stage.
    A weld row starts at its Build (the weld executes what Build made); a Play wait cannot run alone and a run
    started on it begins with the next pass's scan."""
    if not 0 <= int(row) < len(rows):
        raise ValueError("no such stage")
    row = int(row)
    stage = rows[row][1]
    if stage == "wait_play":
        if only:
            raise ValueError("Play 대기는 단독으로 실행할 수 없음")
        row += 1
    elif stage == "weld":
        row -= 1
        if only:
            return [row, row + 1]
    return [row] if only else list(range(row, len(rows)))


def pass_rows(rows, plan):
    """auto_plan(range(k, last)) mapped onto `rows`: its first move to D is the D move that ends the pass before
    (row 0 for P1), every other entry the same (pass, stage) row."""
    k = plan[0][0]
    first = 0 if rows[0] == plan[0] else rows.index((k - 1, "to_d"), 1)
    return [first] + [rows.index(entry, 1) for entry in plan[1:]]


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


def retreat_target(current, distance_m=RETREAT_M, up=None, position="3G"):
    """The TCP `distance_m` straight out along `up` from `current` (orientation kept). Moves away from the plate
    only: distance must be in (0, 0.2] m and direction within 30 deg of +Y (3G) or +Z (1G)."""
    if position not in ("1G", "3G"):
        raise ValueError("position must be 1G or 3G")
    axis = 1 if position == "3G" else 2
    up = [float(v) for v in (up if up is not None else (UP_3G if axis == 1 else (0, 0, 1)))]
    norm = math.sqrt(sum(v * v for v in up))
    if len(up) != 3 or not math.isfinite(norm) or norm < 0.5:
        raise ValueError("invalid retreat direction")
    up = [v / norm for v in up]
    if up[axis] < math.cos(math.radians(30.0)):
        raise ValueError("the retreat must point toward the robot (World +Y)" if axis == 1
                         else "the retreat must point above the plate (World +Z)")
    if not 0.0 < float(distance_m) <= 0.2:
        raise ValueError("retreat distance must be in (0, 200] mm")
    target = copy.deepcopy(current)
    target.position.x += up[0] * distance_m
    target.position.y += up[1] * distance_m
    target.position.z += up[2] * distance_m
    return target
