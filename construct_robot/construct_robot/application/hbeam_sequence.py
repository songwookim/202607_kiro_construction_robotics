"""H-beam sequence: 1G two passes on the top flange, then 3G two passes on the web (operator 2026-11-23, order
2026-11-24).

  3G ref -> 1G ref -> 1G scan -> 1G ref -> init -> 1G P1 weld -> init -> 1G ref -> cut -> 1G ref
  -> 1G scan -> 1G ref -> init -> 1G P2 weld -> init -> 1G ref -> cut -> 1G ref
  -> 3G ref -> 3G scan -> 3G ref -> init -> 3G P1 weld -> init -> 3G ref -> 1G ref -> cut -> 1G ref -> 3G ref
  -> 3G scan -> 3G ref -> init -> 3G P2 weld -> init -> 3G ref -> 1G ref -> cut -> 1G ref -> 3G ref

Every scan returns to its scan reference posture before the Initial pose (operator 2026-11-24).

ref = the saved H-beam scan reference posture (joint move); init = the welding task's taught "1 · Initial pose"
(robot_start); cut = the H-beam torch cleaner, cut only (it starts at the 1G reference itself, then '01. start').
A weld stage = select the Welding task -> H-BEAM PARAMS Apply P# (the pass conditions and its taught weld poses)
-> wait for the joint IK -> Build Weld Scenario (taught START / GOAL, Traverse touch) -> Execute (ARC).
A scan stage = the Hongik H-beam scan of that joint (top flange / web; the operator approves the motion as in the
H-beam sensing tab) followed by its end estimate. The scans run every pass but never move the weld: the passes weld
at their taught places, P1 / P2 at the relative places taught for them (hbeam_reference_truth is a prior for later).
Pure data; the GUI runner (gui/hbeam_sequence_panel.py) executes it.
"""

import math

from dataclasses import dataclass


@dataclass(frozen=True)
class Stage:
    kind: str            # to_ref | scan | init | weld | cut
    position: str        # 1G | 3G
    k: int = 0           # pass number (weld)

    @property
    def text(self):
        return {"to_ref": f"{self.position} 스캔 기준 자세로 이동", "scan": f"{self.position} 스캔 + 끝점 계산",
                "init": f"{self.position} Initial pose (init) 이동",
                "weld": f"{self.position} P{self.k} 용접 (ARC)", "cut": f"와이어 커팅 ({self.position})"}[self.kind]


def _ref(position):
    return Stage("to_ref", position)


def _cut(position):
    """Torch cut only from the 1G scan reference; from the 3G web via the 3G reference both ways."""
    via = [_ref("3G")] if position == "3G" else []
    return [*via, _ref("1G"), Stage("cut", position), _ref("1G"), *via]


def _weld_pass(position, k):
    init = Stage("init", position)
    return [_ref(position), Stage("scan", position), _ref(position), init, Stage("weld", position, k), init,
            _ref(position), *_cut(position)]


def _without_repeats(stages):
    """A stage right after the same stage is dropped (one pass ends at the reference the next starts at)."""
    out = []
    for stage in stages:
        if not out or out[-1] != stage or stage.kind != "to_ref":
            out.append(stage)
    return tuple(out)


STAGES = _without_repeats([_ref("3G"), *_weld_pass("1G", 1), *_weld_pass("1G", 2),
                           _ref("3G"), *_weld_pass("3G", 1), *_weld_pass("3G", 2)])

# a weld stage runs these actions in order; the others are one action each
WELD_ACTIONS = ("select", "apply", "build", "execute")
CUT_ACTIONS = ("select", "build_cut", "execute")
SCAN_ACTIONS = ("select", "scan", "estimate")
INIT_ACTIONS = ("select", "init")


def actions(stage):
    return {"weld": WELD_ACTIONS, "cut": CUT_ACTIONS, "scan": SCAN_ACTIONS,
            "init": INIT_ACTIONS}.get(stage.kind, ("move",))


def plan(first=0, last=None, stages=STAGES):
    """[(stage index, action), ...] from stage `first` to `last` (inclusive, 0-based)."""
    last = len(stages) - 1 if last is None else int(last)
    first = int(first)
    if not 0 <= first <= last < len(stages):
        raise ValueError(f"stages must be within 1..{len(stages)} and in order")
    return [(i, action) for i in range(first, last + 1) for action in actions(stages[i])]


def scan_pass(index, stages=STAGES):
    """The weld immediately following this scan in the operator's sequence."""
    scan = stages[index]
    weld = next((row for row in stages[index + 1:] if row.kind in ("scan", "weld")), None)
    if scan.kind != "scan" or weld is None or weld.kind != "weld" or weld.position != scan.position:
        raise ValueError("스캔에 대응하는 용접 패스를 찾을 수 없습니다.")
    return weld.k


def summary(stages=STAGES):
    return " → ".join(stage.text for stage in stages)


MOTION_ACTIONS = ("move", "init")


def motion_run(plan, index, current_position=None, stages=STAGES):
    """Plan entry indices from `index` that are one continuous motion: the move / init entries in a row (operator
    2026-11-24: no stop at the postures in between). An init needs its task selected: one later in the run joins it
    only when its task is the selected one (current_position) - its 'select' entry is then part of the run."""
    run = [index]
    while run[-1] + 1 < len(plan):
        i, action = plan[run[-1] + 1]
        if action == "move":
            run.append(run[-1] + 1)
        elif (action == "select" and stages[i].kind == "init" and stages[i].position == current_position
              and run[-1] + 2 < len(plan) and plan[run[-1] + 2] == (i, "init")):
            run.extend((run[-1] + 1, run[-1] + 2))
        else:
            break
    return run


def cut_after(plan, index, stages=STAGES):
    """Stage index of a wire cut whose entries start at plan[index], else None."""
    if index < len(plan) and stages[plan[index][0]].kind == "cut" and plan[index][1] == CUT_ACTIONS[0]:
        return plan[index][0]
    return None


def without_cut_lead_in(steps):
    """The H-beam cut-only rows without their lead-in (the 1G reference and '01. start' joint moves) - the sequence's
    motion before the cut already ended at '01. start'. Rows renumbered from the first slot."""
    rows = [dict(step) for step in steps]
    index = next((i for i, step in enumerate(rows) if step.get("type") == "named_pose"
                  and step.get("pose_label") == "Cleaner start"), None)
    if index is None or any(step.get("type") != "named_pose" for step in rows[:index]):
        return rows
    first = min((int(step.get("parallel_slot", 1)) for step in rows), default=1)
    rest = rows[index + 1:]
    for offset, step in enumerate(rest):
        step["parallel_slot"] = first + offset
    return rest


FAKE_ARC_SPEED_FACTOR = 2.0       # operator 2026-11-27: "2배속", FAKE ARC motion tests only
# 2026-11-27 09:20: the first 2배속 run (GUI 33 % -> 67 %) aborted the blended init -> 1G ref -> cleaner start joint move
# ("State tolerances failed for joint 5: Position Error 0.150012 / Tolerance 0.15"): the real wrist lags its command by
# a roughly constant time, so the lag grows with speed and the ~140 deg wrist turn crossed the 0.15 rad path tolerance.
# Joint moves of a 2배속 run therefore go at most this velocity scale (never slower than the GUI value).
FAKE_ARC_JOINT_SCALE_MAX = 0.5


def faster_joint_scale(scale, factor=FAKE_ARC_SPEED_FACTOR):
    """A joint move's velocity scale in a 2배속 run: x factor, at most FAKE_ARC_JOINT_SCALE_MAX unless already above."""
    scale = float(scale)
    return min(scale * float(factor), max(scale, FAKE_ARC_JOINT_SCALE_MAX))


def faster_rows(steps, factor=FAKE_ARC_SPEED_FACTOR):
    """Copies of built rows for a FAKE ARC motion test at `factor` x speed: every robot motion's velocity_scale x
    factor (Cartesian at most 1.0, joint moves faster_joint_scale) and the weld scenario's TCP speeds (weld travel, approach / exit lines) x factor. Touch-guarded
    rows (the start-wait approach, the start touch / H-beam entry and its searches) keep their speeds; IO rows and
    timings unchanged. The caller makes sure the ARC is fake."""
    factor = float(factor)
    if not factor >= 1.0:
        raise ValueError("speed factor must be >= 1")
    rows = []
    for step in steps:
        row = dict(step)
        if row.get("type") in ("named_pose", "motion") and not row.get("touch_guard"):
            if row.get("velocity_scale"):
                row["velocity_scale"] = (faster_joint_scale(row["velocity_scale"], factor) if row["type"] == "named_pose"
                                         else min(1.0, float(row["velocity_scale"]) * factor))
            if row.get("weld_scenario_id") is not None and row.get("tcp_speed_m_s"):
                row["tcp_speed_m_s"] = float(row["tcp_speed_m_s"]) * factor
        row["fake_arc_speed_factor"] = factor      # run_sequence refuses these rows without FAKE ARC
        rows.append(row)
    return rows


JOINT_LIMIT_RAD = 2.0 * math.pi - 0.01      # RB20 arm joints +-360 deg (a little margin)


def nearest_joint_angle(value, reference):
    """Keep the equivalent angle nearest the reference within the arm's limits."""
    if abs(value - reference) <= math.pi:
        return value
    choices = (value + turns * 2.0 * math.pi for turns in (-2, -1, 0, 1, 2))
    return min((v for v in choices if abs(v) <= JOINT_LIMIT_RAD or v == value),
               key=lambda v: (abs(v - reference), v != value))


def init_move_step(taught_pose, velocity_scale, robot_q=None):
    """Sequence row: joint move to the welding task's taught Initial pose (robot_start). taught_pose = (group,
    names, positions, tcp). A joint more than half a turn from the robot's (robot_q {name: rad}) is taken whole
    turns over (the nearest within the limits) - the same TCP, without winding the wrist a turn (the H-beam weld postures sit a turn away from the
    Initial pose taught on the older specimens); never past the joint limits."""
    if taught_pose is None:
        raise ValueError("Initial pose (robot_start) is not taught for this task (M key / Load)")
    group, names, positions, _tcp = taught_pose
    if group != "right_manipulator":
        raise ValueError("Initial pose must belong to the right arm")
    q = []
    for name, value in zip(names, positions):
        value = float(value)
        if robot_q and robot_q.get(name) is not None:
            value = nearest_joint_angle(value, float(robot_q[name]))
        q.append(value)
    # its own pose name: "robot_start" would arm the teaching-pose touch guard (and skip the % speed retime) -
    # the init move runs like the scan reference moves
    return {"type": "named_pose", "pose_name": "hbeam_sequence_init", "pose_label": "H-beam sequence · Initial pose",
            "planning_group": group, "joint_names": tuple(names), "positions": tuple(q),
            "tcp_pose": None, "resolve_tcp_from_joints": True, "use_joint_planning": True,
            "velocity_scale": max(0.01, min(1.0, float(velocity_scale))), "touch_guard": False,
            "continue_after_touch": False}
