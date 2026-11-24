"""ScanBackForth (r5 lab tool L-1; arch v2 §2.10, path v3 lab tools L-1 / settlement E9): ONE straight back-and-forth of the line
profiler along the rough seam line at ONE fixed tool orientation - raw legs only, handed to an offline worker (r5 run_offline later).
Nothing is estimated, judged or re-planned here: no prior core run, no Teach1G inheritance, no position or speed gate (the speed is a
covariate of the device store, not a gate).

Optional requested_acquisition in the existing job document supplies a retained
controller optical route with its source identity. That route is freshly
checked below, without choosing another view/direction or trimming it. The
original taught points still place the cell world; source-plane axis distance
and world-relative working height remain separate geometric quantities.

Inputs (design information + the operator's rough points; nothing measured is an input):
  the rough points    job.start / job.end of the job document = the two hit points taught by hand (arm-end button; hongik_teach_rough)
                      or given in the goal - the seam line the laser hit follows (S = start, E = end).
  the job / design    the job file's scan fields (standoff_m, pitch_deg, incidence_tilt_deg, profile_fps, lead_in_m / lead_out_m = the
                      data span beyond each rough point, safe_clearance_m = the retreat above the first end, speed_mps unless the goal
                      gives one) and its specimen block (thickness, backing, plate widths, gap, weld length - the MoveIt scene).
  the robot model     the platform's robot_description: every IK / follow / joint path below is inside its joint limits (the driver's
                      own; user 2026-10-24: no absolute joint window - every joint restriction is relative to the taught initial
                      posture, the cable_twist row of eoat_description config/robot_constraints.yaml). No other wrist rule exists here.

Plan (the scene is the cell world of the job geometry, scan_l0.cell_world.CellWorld - no position branch: gravity and the placement
are its inputs. The placement (cell_world.job_placement, LAB-B6 2026-10-23): the face the specimen rests on - the box face pointing
most along gravity with the taught points, checked against the design's placement statement (the job document's placement block, from
the design record via the job template: lab_single_bevel_10T_1G the backing's bottom, ..._3G the c = 0 end faces on the table) - and
the plate normal the placement leaves free (on its back: fixed by gravity; standing on an end face: the plate face measured when the
points were taught, teach.normal). A placement that does not fit, or a standing specimen without a measured plate face, is REFUSED
with the reason before anything is planned):
  the tool pose       ONE flange rotation for both legs: the sensor frame of the job's view (path_gen.sensor_frames: standoff, pitch,
                      incidence along the seam, incidence ACROSS the seam) for one of the two tool yaws (progression sign +-1). The
                      second leg runs back along the same line with the SAME tool pose (user 2026-10-22: a reversed travel keeps the
                      tool pose - drag becomes push - instead of turning the tool); the laser hit's offset from the optical origin is a
                      property of that pose, so both legs cover the same hit span. The view's lean along the seam (pitch, tilt) is
                      about the tool's own axes, so it turns with the tool yaw - unless the job declares an ABSOLUTE view
                      (job.view_toward: a seam end or a base direction; exec-sbfviews 2026-11-02, the H-beam bottom flange seen only
                      obliquely from its open end): then the stated angles are the view of the tool whose progression axis points
                      that way and every candidate keeps that very optical axis (the other tool yaw with the angles mirrored about its
                      own axes - _view_angles), so both tool yaws, both first ends and both legs look along the declared direction.
  the line            the laser hit on the rough line from where the plate end can be - the design length the rough points do not
                      span (design weld length - |S - E|, the cell world's prior: which end is unknown, so on both sides; 0 at an end
                      resting on the support; S2 2026-10-24: S was taught 59 mm inside its end) - plus the data span before the
                      first end, to that allowance plus the data span beyond the other (the job's lead_in_m / lead_out_m, or the
                      derived end-image span when longer - scan_l0.end_image_span, exec-overscan: r5's finite-sheet end window at
                      the view + the yawed stripe's along-seam extent on the plate tops + one frame spacing, so each leg's image of
                      each end is complete), plus the speed ramp v^2 / 2a at both ends
                      (path_gen.pass_overscan): the hit crosses the data span at cruise speed; the whole allowance when an arm
                      configuration follows it (reach, the robot model's rows: D2, cable_twist relative to the taught reference),
                      else the largest that does (bisection to the legs' profile spacing) - as far
                      as the support allows: an end whose span would take a tool point (keypoints, the tool body) below the support +
                      the limit L is cut there (pass_overscan's table floor - the REAL support: a standing specimen is installed
                      floated, its floor = its lower end minus the setup cell file's installation height, never the lower end itself
                      and never assumed: without the height a standing specimen is refused, setup unresolved) and the run records each end's coverage (the
                      planned and the scanned span beyond it, negative = the hit stops short of the end; the allowance and the data at
                      cruise speed beyond the farthest place the plate end can be - plan.extent). A line with no seam left
                      in it is not a candidate.
  the incidence       the incidence across the seam (job.incidence_across_deg, the view turned about the seam line): the job's (0 =
                      the plate normal's view) when an arm configuration admits it; else REFUSED unless the job lets the planner
                      change the view (job.incidence_across_planner true - a session's fixed view is never changed silently, LAB-B6
                      review 2026-10-23); then the PLANNER chooses it - per sensor mounting and tool yaw the smallest change that
                      admits one: the two limits of that yaw's range first (no fixed laser tilt cap, user 2026-11-02: per side the
                      farthest incidence the sensor rows - window, fan surfaces, sight line - and the line's envelope admit, inside
                      the domain where the optical axis of that mounting at that tool yaw faces the plate; _across_range), then
                      bisection toward the requested one down to the platform's orientation tolerance (goal_pose_tol_deg). The SIDE
                      (a change up or down from the requested incidence) is decided by the DESIGN SECTION: what each side sees of it
                      at the same change (scan_core.section_view: joint faces seen, then the log of the angle each subtends at the
                      optical origin - under the worse of the two bevel-side hypotheses: the side is never a design input
                      or prior, user 2026-11-03, and no scan has observed it before the capture); a tie (a mirror-symmetric
                      section) goes to the incidence closest to the requested one, then the least joint motion.
                      OPEN ITEM (the search is not complete): feasibility is taken to grow toward the limits (the last joint and the
                      arm's reach do on the lab robot model) - a range whose limits admit nothing is reported with its reasons, not
                      searched inside, and a side whose admitting set is not one interval may hide a closer incidence.
  the standoff        NOT given (user 2026-11-02 decision A; scan_l0.capture_standoff): per candidate (its tool rotation, its line)
                      the admissible standoff set is derived from the declared scene and the sensor's window - every declared
                      surface in the laser fan over the descent, both legs and the retreat beyond the guard's near limit
                      (policy standoff_min = G0's threshold) + e, the deepest groove (the rough line - the hit face) within the
                      valid window's far end - e, the sight line to the groove opening crossing no declared solid (exact over
                      the convex solids: vertex enumeration) - and the standoff = the largest smallest margin, every row as the
                      tool / hit displacement before it fails: the sensor rows, the clearance of the swept convex tool model to
                      the platform's MoveIt scene as applied, and - when they bind at that standoff - the arm configuration's
                      joint-limit and cable_twist rows (the best configuration continued along the standoff, each joint's lever);
                      on a plain plate the sensor rows' peak, the middle of the window. A run-time override of job.standoff_m (the
                      operator's --standoff-mm) is a fixed standoff, checked against the admissible set. No admissible standoff:
                      the candidate is refused with the rule and the solid that close the window.
  the pitch           the view's lean along the seam (exec-pitch 2026-11-04): ONE value for the whole back-and-forth (one tool pose
                      for both legs). The capture standoff's rows include the END rows (capture_standoff.end_rows): each seam end
                      observed - its end face seen from the optical origin, or the laser axis behind the data beyond the farthest
                      place the plate end can be meets one declared surface inside the valid window (a floated 3G lower end: the
                      support's top) - kept in the admissible set when the view admits them. Among the pitches whose view keeps
                      them with a positive smallest margin (sensor, clearance, D2) for a tool yaw the D2 row admits (the job's
                      pitch one input of the same order, no precedence - exec-pitchconf2: a fixed pitch is a data-fitted
                      constant) the smallest end-face / top confounding along the seam (exec-pitchconf 2026-11-04:
                      end_image_span - the face returns within one range sd of the plate-top height, sigma_r |D . u| of the rays
                      that light an end's face; the floated 3G's -40.1 deg read S +1.07 mm through its end face), the larger
                      smallest margin as the tie-break (grid at the fan half-angle over |pitch| + |tilt| < 90, local optima
                      refined to the orientation tolerance); none: the job's, recorded (_pitch_choice). Both legs
                      cross both ends, so the rule is applied with BOTH ends first (exec-overscan 2026-11-04: a floated 3G at the
                      job's pitch saw its lower end in leg 2 only - leg 1 had no surface behind it inside the window - and r5's
                      common time was then identified from one end). Per leg (exec-legpitch 2026-11-04, the INITIAL capture
                      only) only when NO pitch keeps both ends (recorded: each_leg_both_ends false): the same rule per end with
                      that end alone; the two choices differ (a floated 3G: the top end seen at the job's pitch,
                      the lower end only by the support's return at a steeper one) -> each leg its own end's pitch (leg 1 the first
                      end's, leg 2 the other's), an attitude change at the far end between them (bf_turn: a straight move, the same
                      envelope / rows / follow / MoveIt checks as the legs), each leg's raw and the initial_capture_command carrying
                      that leg's own commanded view. An exact route (requested_acquisition) keeps its own single view.
  the assembly-aware views  a declared assembly and the planner allowed (job.incidence_across_planner; user 2026-11-02 decision B):
                      when the requested view admits no arm configuration, per tool yaw the candidate views = the requested one +
                      a grid over (incidence across the seam, incidence tilt along it) inside the job's limits at the sensor fan's
                      half-angle, screened by the view merit (an admissible standoff first, then the smallest margin of the
                      sensor, clearance and D2 rows at the admissible interval's sensor peak), the best refined by a pattern
                      search to the platform's orientation tolerance and checked like every candidate; the admitted view of the
                      larger merit is planned (then the least joint motion). Without a declared assembly the requested view and
                      the incidence search below are unchanged.
  the candidates      2 tool yaws x 2 first ends; each: the retreat pose (safe_clearance_m along the plate normal off the first end),
                      the envelope (D3: approach along the plate normal, leg 1, leg 2, retreat along it - planning.make_local_move_plan
                      with the world's plate plane / top / support), every arm configuration that follows retreat -> first end ->
                      other end -> first end inside the robot model's limits (platform reach_candidates; BOTH wrist configurations - user 2026-10-23 U-D - each with its
                      own sensor mounting from the calibration record: one line per mounting the configuration keys have,
                      scan_l0.sensor_mount; the nominal design mounting for both until the new calibration session), that the
                      robot model's tool-pose rows admit at the candidate's poses (acquisition.admit_reach_candidates: D2 'the
                      scanner above the TCP', contexts scan and transit) and that keeps every joint at least the platform's own joint
                      tolerance from its limits on the whole back-and-forth (the retreat pose included: the tracking residual the
                      platform accepts, moveit_jtc.tracking_error_max_rad - a commanded position closer to a limit can reach it with a
                      tracking excursion the platform does not stop; LAB-B6 review B-2 2026-10-23)
                      - pooled and ranked by the least joint motion from the current joints (acquisition.rank_reach_candidates). A
                      candidate that needs the last joint outside its range has no arm configuration: it is reported with the reason,
                      never turned into another pose.
  the configuration   arm_configuration (the operator's choice of the run, an experiment variable - e.g. the calibration session's
                      'each configuration'): '' / None = either wrist configuration (the ranking above decides); 'w2pos' / 'w2neg'
                      (a wrist family, scan_l0.arm_configuration.WRIST_FAMILIES) = only arm configurations of that family are planned - the
                      tool yaw and first end follow from it (on the lab robot model each tool yaw admits one wrist configuration under
                      D2). None of that key follows: REFUSED with every candidate's reason; nothing is turned or substituted.
  the joint path      the one motion function (scan_l0.move_plan.move_to) over the ranked candidates: the cell reference posture's
                      arm branch, the least joint motion first, the lift path near the work (up along the plate normal to the
                      higher end, across, down; over the obstacle tops when blocked); no sampling planner - the checked trajectory is
                      sent as checked (backend move_checked_joint). The planner's refusal is the reason (it names a joint outside the
                      robot model's limits - the arm's current joints included: no separate check of them here).
Moves (MoveIt adapter, from wherever the arm is): joint-space move to the retreat pose -> approach onto the first end along the plate
normal (positioning speed; the move keeps its name bf_descend) -> leg 1 (measurement speed, recorded) -> leg 2 back (measurement speed,
recorded) -> retreat along the plate normal (bf_retreat). Every straight move: D3 envelope, D4 MoveIt check, confirmation (confirm
mode), the start-pose check right before sending, the sensor guard watching (all straight moves stream; only the two legs are kept;
the guard knows the world's support), cancel / stop. The MoveIt scene objects (hongik/...) are removed at the end.

Output: <out_dir>/ = run_log.json (schema hongik.scan_back_forth/1: inputs, world, candidates, moves, legs, decisions, status) +
legs/<k>_<name>/raw.npz (the recorded legs in the pass legs' raw.npz format: sensor profiles, robot poses / stamps, controller states,
job / calib / config / sensor JSON + scan_back_forth_json = the leg's definition) + sensor_backup/ (the sensor's parameters before the
run, restored at the end). Dry run: the plan and the approach's joint-space path check (the world is applied to the MoveIt scene for
the checks and removed again), nothing is sent, the sensor is not opened, no folder is written.
"""
from __future__ import annotations

import dataclasses
import json
import math
import threading
import time
import traceback
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from scan_core.frames import unit
from scan_core.path_gen import PLATE_ENVELOPE_INFINITE, EnvelopeError, pass_overscan, scan_s_range, sensor_frames
from scan_core.section_view import compare_scores, origin_in_section, view_score
from scan_core.types import JobError, ScanJob, _jsonable, merge_plate_plane
from scan_core.weld_plan import WeldProcess

from . import config as C
from .acquisition import rank_reach_candidates
from .acquisition import admit_reach_candidates
from .motion_confirm import (PASS_PREROLL_S, STOP_SETTLE_S, confirm_move, confirm_needed, move_plan_text, rot_angle_deg,
                             weld_process_doc)
from .arm_configuration import WRIST_FAMILIES, configuration_key as _configuration_key, wrist_family
from .sensor_mount import mounting, mountings
from .cell_world import FACE_TEXT, CellWorld, SetupUnresolved, cell_setup_of_job, job_placement, rough_hit_of_job
from .config import attach_tool_body, job_to_dict, specimen_from_doc
from .executor import (CANCEL_OPERATOR, CANCEL_SERVER_SHUTDOWN, STATUS_ABORTED, STATUS_ERROR, STATUS_ESTOPPED, STATUS_OK,
                       STATUS_REFUSED, ScanRunResult, SensorNotStarted, StartPoseMismatch, check_leg, ensure_sensor,
                       execute_leg, gate_and_arm, prepare_leg, raw_payload, sensor_init_for_run, start_sensor_recording, stop_sensor_recording,
                       _guard_phase)
from .motion_types import PlatformUnavailable
from .planning import make_local_move_plan
from . import run_timing as _rt
from .ports import MotionError, PlatformNotReady, ScanRefused
from .safety import PolicyError, derive_policy, ignored_inputs
from .sensor_guard import GuardGeometry, GuardThresholds, SensorGuard

__all__ = ["SCHEMA", "PHASES", "STATUS_DRY_RUN", "LEG_PHASE", "BackForthResult", "ScanBackForth", "leg_name", "tool_rotation_deg"]

SCHEMA = "hongik.scan_back_forth/1"
PHASES = ("setup", "plan", "move", "confirm", "scan", "save")
STATUS_DRY_RUN = "DRY_RUN"
_SCENE_CHECK_LOCK = threading.Lock()     # the plan-time MoveIt checks of the candidates' straight moves (_scene_filter), one at a time
LEG_PHASE = "scan"                       # the two recorded legs: in-plane moves (make_local_move_plan phase)
APPROACH_PHASE = "approach_normal"       # the approach onto the first end and the retreat off it: along the plate normal (the
RETREAT_PHASE = "retreat_normal"         # envelope's / guard's phases of a move along -n / +n, whatever way gravity points)


MOTION_RECORD_SCHEMA = "hongik.scan_motion_record/1"
MOTION_RECORD_NAME = "commanded_trajectories.json"


def _envelope_clearances(st: dict) -> dict:
    """The plate-referenced clearances of one move's envelope stats (a declared plate region): the plate-plane distances of the
    optical origin / torch tip / tool body [m] and, per rule and keypoint whose points lay below the plate plane / top, how many lay
    beyond the declared solids and the least lower bound of their distance to a declared solid (PlateRegion)."""
    f = lambda v: None if v is None or not math.isfinite(float(v)) else float(v)   # noqa: E731
    return {"min_plate_plane_dist_m": {k: f(st.get(f"min_plate_dist_{k}")) for k in ("opt", "tip", "body")},
            "below_plane_points": {k: {"limit_m": v["limit_m"], "n_beyond_solids": v["n_points_beyond_solids"],
                                       "min_solid_distance_lb_m": f(v["min_solid_distance_lb_m"]), "nearest": v["nearest_piece"]}
                                   for k, v in (st.get("plate_region") or {}).items()}}


def _savez_fast(path, arrays: dict) -> None:
    """np.savez_compressed's file (the same zip of .npy members, deflated; np.load reads it alike) at deflate level 1 (exec-cpfast
    2026-11-04): the leg's write is waited for before the next move (_join_saved_leg) and numpy's default level was ~0.22 s of it
    per leg; level 1 ~0.05 s (hidden behind the next move's D3 / D4 checks), ~15 % larger. Written to a temporary name, then
    renamed (as savez: the file appears whole)."""
    import zipfile
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as zf:
        for k_, v_ in arrays.items():
            with zf.open(k_ + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, np.asanyarray(v_), allow_pickle=True)   # as np.savez
    os.replace(tmp, path)


TURN_MOVE = "bf_turn"     # per-leg views (exec-legpitch): the attitude change at the far end from leg 1's view to leg 2's


def _stripe_yaw_rule() -> str:
    from .stripe_yaw import RULE
    return RULE


def leg_name(k: int, first: str) -> str:
    """'leg1_S_to_E' / 'leg2_E_to_S' (first = the end the line starts from)."""
    other = "E" if first == "S" else "S"
    a, b = (first, other) if k == 1 else (other, first)
    return f"leg{k}_{a}_to_{b}"


PER_LEG_CONFOUNDING_WHY = (
    "not used for the confounding (exec-pitchconf 2026-11-04): each leg must keep BOTH ends' complete images, and the confounding "
    "is a property of the view alone (a leg is one rigid translation: its rays' directions do not depend on the station or the travel "
    "direction), so each leg's own minimum over the pitches that keep both ends is the same pitch - per-leg views (a pitch change at "
    "the turn) cannot lower it and remain the fallback only when no pitch keeps both ends; a pitch change inside a leg breaks the "
    "leg's single attitude (the envelope, the end image span and r5's per-leg image all assume one rigid translation); a static end "
    "view gives no edge image along the seam (the sheet must cross the edge) and is a new motion mode (supervised first test)")


def _conf_key(row: dict) -> tuple:
    """The pitch choice's order of one admitted row (exec-pitchconf 2026-11-04): (-the end-face / top confounding along the seam
    [m], the smallest margin [m]) - the smaller confounding first, the larger margin the tie-break; an underivable confounding
    ranks -inf (margin only)."""
    b_ = (row.get("confounding") or {}).get("band_m")
    return (-float(b_) if b_ is not None else -math.inf, float(row["margin_m"]))


def tool_rotation_deg(T_a, T_b) -> float:
    """The rotation between two flange poses [deg] (the tool pose of the two legs must be one: 0 up to the arrival tolerance)."""
    return rot_angle_deg(np.asarray(T_a, dtype=float)[:3, :3], np.asarray(T_b, dtype=float)[:3, :3])


START_INPUTS = ("joints", "pose")     # the plan inputs that are the measured start (PlanCache: _bounded_reuse)


class PlanCache:
    """The server's hand-over of ONE dry run's b&f plan to the goal right after it (exec-time2, 2026-10-31: the loop runner asks for a
    dry run, then the same scan - the plan was computed twice). put() by a dry run that ended DRY_RUN (the plan and its approach
    check); take() by the next b&f goal, once, whatever it then does (the server takes it out at every goal's claim: only the goal
    right after the dry run can get it). The taker uses it only
    when the digest of EVERY planning input is the same bit for bit (ScanBackForth._plan_inputs: joints, pose, job, design, calib,
    policy, speeds, world, MoveIt scene, robot model, constraint record and contexts, platform config): otherwise it plans again and
    logs why. Either way the run log records it (plan.plan_reuse); every check of what is then sent (approach check_joint, start
    pose, every straight line's D3/D4 checks and the backend's own) runs as without it."""

    def __init__(self):
        import threading
        self._lock = threading.Lock()
        self._entry = None

    def put(self, entry: dict) -> None:
        with self._lock:
            self._entry = entry

    def take(self):
        with self._lock:
            e, self._entry = self._entry, None
            return e

    def clear(self) -> None:
        with self._lock:
            self._entry = None


def _takes(fn, *names) -> bool:
    """fn accepts every keyword in names (a platform's optional reach_candidates hooks)."""
    import inspect
    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return all(n in ps for n in names)


class _Pruned(Exception):
    """A candidate whose evaluation is dropped: it cannot rank first (ScanBackForth._options)."""


class _PruneGate:
    """The evaluation order and pruning of ScanBackForth._options (see there): specs in the order of their joint-motion lower bound
    (None first: never pruned). A spec's status is decided exactly as in the sequential bound order: 'skip' once an evaluated spec
    before it has a following arm configuration whose joint motion is below its bound - tol; 'eval' once no spec before it that is
    still open could do that (an open spec's joint motion is at least its own bound). Concurrent: the in-process part (line,
    envelope, rows) goes in bound order (wait_pre), one candidate's IK requests at a time to the waiting spec of the smallest bound
    (the IK turn), and an undecided spec waits after its IK until it is decided (a spec pruned meanwhile never follows; a spec
    evaluated ahead and pruned later is dropped)."""

    def __init__(self, bounds: list, tol: float, *, concurrent: bool):
        import threading
        self.bounds, self.tol, self.concurrent = list(bounds), float(tol), bool(concurrent)
        self.order = sorted(range(len(bounds)), key=lambda i: (-math.inf if bounds[i] is None else float(bounds[i]), i))
        self.rank = {i: k for k, i in enumerate(self.order)}
        self.done: dict = {}                       # i -> least joint motion of its following configurations (inf: none / error)
        self.cv = threading.Condition()
        self.holder: Optional[int] = None
        self.waiting: set = set()
        self.reached: set = set()                 # the specs that reached their first IK (their line, envelope and rows are done)

    def wait_pre(self, i: int) -> None:
        """Concurrent: a spec starts its line, envelope and rows (in-process computation) when every spec before it has reached its
        IK or ended - the computation goes in bound order, overlapping the IK and follow waits of the specs before."""
        if not self.concurrent:
            return
        with self.cv:
            while any(j not in self.reached and j not in self.done for j in self.order[:self.rank[i]]):
                self.cv.wait()

    def _status(self) -> tuple:
        """-> ({i: 'skip' | 'eval' | None (not yet decided)}, {i: the least joint motion of the evaluated specs before i so far}).
        'skip': an evaluated spec before it has its least joint motion below its bound - tol (final: that only decreases); 'eval':
        not that, and no spec before it that is not yet final could make it so (a spec's joint motion is at least its bound)."""
        st, best_before = {}, {}
        dstar = math.inf
        open_bounds: list = []                     # the bounds of the specs before i that are not final yet (None: no bound)
        for i in self.order:
            b = self.bounds[i]
            best_before[i] = dstar
            if b is not None and dstar < float(b) - self.tol:
                st[i] = "skip"
            elif b is None or not any(ob is None or float(ob) < float(b) - self.tol for ob in open_bounds):
                st[i] = "eval"
            else:
                st[i] = None
            if st[i] == "eval" and i in self.done:
                dstar = min(dstar, self.done[i])
            elif st[i] != "skip":
                open_bounds.append(b)
        return st, best_before

    def decide(self, i: int) -> Optional[str]:
        with self.cv:
            return self._status()[0][i]

    def pruned(self, i: int) -> bool:
        return self.decide(i) == "skip"

    def reason(self, i: int) -> str:
        with self.cv:
            _st, best = self._status()
        b = self.bounds[i]
        return (f"not evaluated: every arm configuration of this tool pose turns the joints at least {math.degrees(float(b)):.1f} deg "
                f"(sum |dq| >= the flange rotation from the current joints) - more than the least joint motion "
                f"{math.degrees(best[i]):.1f} deg of a candidate already admitted + the orientation tolerance "
                f"{math.degrees(self.tol):.2f} deg: it cannot rank first")

    def finish(self, i: int, cands, *, error=None, pruned: bool = False) -> None:
        d = math.inf
        if error is None and not pruned and cands:
            ok = [float(c["dist_rad"]) if c.get("dist_rad") is not None else 0.0 for c in cands if c.get("ok")]
            d = min(ok) if ok else math.inf
        with self.cv:
            self.done[i] = d
            if self.holder == i:
                self.holder = None
            self.waiting.discard(i)
            self.cv.notify_all()

    def before_ik(self, i: int) -> None:
        with self.cv:
            if i not in self.reached:
                self.reached.add(i)
                self.cv.notify_all()
            if not self.concurrent:
                if self._status()[0][i] == "skip":
                    raise _Pruned()
                return
            self.waiting.add(i)
            while True:
                if self._status()[0][i] == "skip":
                    self.waiting.discard(i)
                    self.cv.notify_all()
                    raise _Pruned()
                if self.holder is None and i == min(self.waiting, key=lambda j: self.rank[j]):
                    self.waiting.discard(i)
                    self.holder = i
                    return
                self.cv.wait()

    def release(self, i: int) -> None:
        with self.cv:
            if self.holder == i:
                self.holder = None
                self.cv.notify_all()

    def after_ik(self, i: int) -> None:
        """Between the IK and the follow: the turn is passed on; the follow waits until the candidate is decided (a candidate that
        can still be pruned does not take the process pool from the ones before it) - pruned: it does not follow."""
        self.release(i)
        with self.cv:
            while True:
                st = self._status()[0][i]
                if st == "skip":
                    raise _Pruned()
                if st == "eval":
                    return
                self.cv.wait()


class _Stop(Exception):
    """The run ends here: status, reason, category; safety = a motion / stop failure (the abort path commands a stop when the arm may
    move) rather than a judgement with the arm at rest."""

    def __init__(self, status: str, reason: str, *, category: Optional[str] = None, safety: bool = False):
        super().__init__(reason)
        self.status, self.reason, self.category, self.safety = status, reason, category, safety


@dataclass
class BackForthResult:
    status: str = STATUS_ERROR
    reason: str = ""
    category: Optional[str] = None
    out_dir: str = ""
    dry_run: bool = False
    legs: list = field(default_factory=list)             # [{k, name, raw, n_frames, n_robot_samples, travel, speed_mps, ...}]
    plan: dict = field(default_factory=dict)
    moves: list = field(default_factory=list)
    decisions: list = field(default_factory=list)
    world: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    guard_stats: dict = field(default_factory=dict)
    sensor_restore: Optional[dict] = None
    elapsed_s: float = 0.0
    summary: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (STATUS_OK, STATUS_DRY_RUN)


class ScanBackForth:
    """One fixed-orientation back-and-forth (module docstring). run() → BackForthResult; never raises for a refusal or a stop."""

    def __init__(self, settings, job0: ScanJob, doc: dict, calib, *, out_dir, expected_mode: str, confirm: str = "each",
                 dry_run: bool = False, measure_speed_mps: Optional[float] = None, confirm_source=None, log=None,
                 on_event: Optional[Callable] = None, kill_switch: bool = False, key_source=None, sensor_ip=None, sensor_port=None,
                 sensor_init: Optional[dict] = None, session=None, release_sensor: bool = True, local_speed_mps: Optional[float] = None,
                 motion_timeout_s: Optional[float] = None, cancel=None, arm_configuration: Optional[str] = None,
                 plan_cache: Optional[PlanCache] = None, t_goal_ns: Optional[int] = None,
                 sensor_release: Optional[Callable[[], tuple]] = None, replay: Optional[dict] = None,
                 goal_record: Optional[dict] = None, **_unused):
        if session is None:
            raise ValueError("ScanBackForth needs the platform's ScanSession (session=...)")
        self.settings, self.job0, self.doc, self.calib = settings, job0, dict(doc or {}), calib
        self.out = Path(out_dir)
        self.expected_mode, self.confirm_mode, self.dry_run = str(expected_mode), str(confirm or "each"), bool(dry_run)
        self.measure_speed_override = None if measure_speed_mps is None else float(measure_speed_mps)
        self.confirm_source, self.log, self.on_event = confirm_source, (log or (lambda s: None)), on_event
        self.kill_switch, self.key_source = bool(kill_switch), key_source
        self.conn = {"sensor_ip": sensor_ip, "sensor_port": sensor_port}
        self.sensor_init = dict(sensor_init) if sensor_init else None
        self.sess = session
        self.rs = session.robot
        import threading
        self._tl = threading.local()                 # the candidate evaluation's pruning gate of this thread (_options)
        self.release_sensor = bool(release_sensor)
        self.local_speed_arg = None if local_speed_mps is None else float(local_speed_mps)
        self.motion_timeout_s = None if motion_timeout_s is None else float(motion_timeout_s)
        self.cancel = cancel
        self.arm_configuration = str(arm_configuration or "").strip() or None      # the operator's arm configuration (None = either)
        from .arm_configuration import optical_ownership
        self.optical_owner=optical_ownership(calib)
        self._optical_monitor=None
        self._active_optical_recording=None
        self.res = BackForthResult(out_dir=str(self.out), dry_run=self.dry_run)
        self.cfg = None
        self.policy = None
        self.world: Optional[CellWorld] = None
        self.plate_region = None                    # CellWorld.plate_region (_world): None = the infinite plate plane / top
        self.scene_ids: list = []
        self.guard: Optional[SensorGuard] = None
        self.sensor_ready = False
        self._motion_sent = False
        self._phase = "setup"
        self.spec = specimen_from_doc(self.doc)
        self.rough_hit = rough_hit_of_job(self.doc, self.spec)  # the rough points' hit level, from the teach record's declaration
        self.at = C.AutoTeachConfig.from_params(dict(getattr(settings, "auto_teach", None) or {}))
        self.v_pos = self.v_scan = self.accel = 0.0
        self.job: Optional[ScanJob] = None                   # the b&f's job (the safety policy applied, the world's planes)
        self.placement: Optional[dict] = None                # cell_world.job_placement of the job (the resting face, the plate normal)
        self.cell_setup: Optional[dict] = None               # cell_world.cell_setup_of_job: the setup cell file the job names (or None)
        self._n_mounts = 1                                   # sensor mountings the candidates are planned for (_plan)
        self.t0 = time.monotonic()
        # the run's wall split (scan_l0.run_timing; a record only, nothing here decides anything): from the server's goal claim when
        # given (t_goal_ns: the job build / scene clear / calib before this object - booked to the section 'goal'), else from now
        from vc3dz_driver.clock import get_clock
        self._clock = get_clock()                    # the run's clock (the host's own; a virtual one in the simulated cell)
        self._tm = _rt.RunTiming(self._clock.monotonic_ns, phase="goal" if t_goal_ns is not None else "setup")
        if t_goal_ns is not None and int(t_goal_ns) <= self._tm.t0_ns:
            self._tm.t0_ns = self._tm._t_open = int(t_goal_ns)
        self._tm.phase("setup")
        self._operator_wait_s = 0.0
        self.requested_acquisition = None       # optional source-bound route; legacy planning remains default
        self.plan_cache = plan_cache
        # the server's hand-over of the sensor from its profiler node, started when the goal was claimed and running while this run
        # sets up, plans and checks (nothing sent): () -> (ok, reason), waited for before the run folder, the sensor and any motion
        self.sensor_release = sensor_release
        # the motion record (MOTION_RECORD_NAME, kiro-endpoints 2026-11-05: a rescan replays it): every executed move's commanded JTC
        # trajectories as the backend accepted them; replay = such a record of an earlier goal - its moves are sent again from their
        # recorded commands (no planning; only the validity re-check against the current scene before each send)
        self.replay = replay
        self.goal_record = dict(goal_record or {})
        self._motion_rec: list = []
        self._cmd_log: Optional[list] = None
        self._cmd_n = 0

    # ---- records ------------------------------------------------------------------------------------------------------
    def _p(self, msg: str) -> None:
        self.log(f"[{self._phase}] {msg}")

    def _event(self, evt: str, **data) -> None:
        if self.on_event is not None:
            try:
                self.on_event(evt, data)
            except Exception:  # noqa: BLE001 - a listener never breaks the run
                pass

    def _set_phase(self, ph: str) -> None:
        assert ph in PHASES, ph
        self._phase = ph
        self._event("phase", phase=ph)

    def _decide(self, step: str, msg: str, **data) -> None:
        self.res.decisions.append({"t": round(time.monotonic() - self.t0, 3), "step": step, "msg": msg, **_jsonable(data)})
        self._p(msg)

    # ---- stops --------------------------------------------------------------------------------------------------------
    def _external_stop(self) -> Optional[str]:
        c = self.cancel
        if c is not None and c.done():
            try:
                why = None if c.cancelled() else c.result()
            except Exception:  # noqa: BLE001 - a Future that ended with an exception: still a cancel
                why = None
            return CANCEL_SERVER_SHUTDOWN if why == CANCEL_SERVER_SHUTDOWN else CANCEL_OPERATOR
        be = getattr(self.rs, "backend", None)
        try:
            if be is not None and be.estopped:
                return f"stopped ({be.latch.reason})"
        except Exception:  # noqa: BLE001
            pass
        return None

    def _check_stop(self, where: str) -> None:
        why = self._external_stop()
        if why is not None:
            st = STATUS_ESTOPPED if why.startswith("stopped (") else STATUS_ABORTED
            raise _Stop(st, f"{why} {where}", category=None if st == STATUS_ABORTED else "motion", safety=True)

    # ---- setup --------------------------------------------------------------------------------------------------------
    def _T_now(self) -> np.ndarray:
        return np.asarray(self.rs.pose.latest_pose(), dtype=float)

    def _q_now(self) -> Optional[dict]:
        try:
            a = self.rs.pose.snapshot().arrays or {}
        except Exception:  # noqa: BLE001
            return None
        q = a.get("joint_positions_rad")
        if q is None or not len(q):
            return None
        return {str(n): float(v) for n, v in zip(a.get("joint_names", []), np.asarray(q, dtype=float))}

    def _q_now_chain(self) -> Optional[np.ndarray]:
        qd = self._q_now()
        ch = self.rs.chain() if callable(getattr(self.rs, "chain", None)) else None
        if qd is None or ch is None:
            return None
        try:
            return np.array([qd[n] for n in ch.joint_names])
        except KeyError:
            return None

    def _limits_text(self) -> str:
        """The robot model's joint ranges as the planners read them (the URDF limits of the platform chain)."""
        try:
            ch = self.rs.chain()
            return ", ".join(f"{j.name} [{math.degrees(j.lower):+.1f}, {math.degrees(j.upper):+.1f}]" for j in ch.movable_joints) + " deg"
        except Exception as e:  # noqa: BLE001
            return f"(robot model not read: {type(e).__name__}: {e})"

    def _setup(self) -> None:
        """Before any motion: the job and its design, the platform's planning capabilities, the motion config, the safety policy (one
        clearance, derived stopping distance; the torch keypoint from the robot model), gates and arming, the world in MoveIt (the arm
        must not be inside it)."""
        self._set_phase("setup")
        if self.arm_configuration is not None and self.arm_configuration not in WRIST_FAMILIES:
            raise _Stop(STATUS_REFUSED, f"arm_configuration must be a wrist family {list(WRIST_FAMILIES)} or '' (either), got "
                                        f"{self.arm_configuration!r} (nothing sent)", category="input")
        try:
            job0 = self.job0
            job0.validate()
        except (JobError, ValueError) as e:
            raise _Stop(STATUS_REFUSED, f"job invalid: {e} (nothing sent)", category="input")
        from .requested_acquisition import load_requested
        try:
            self.requested_acquisition=load_requested(self.doc,job0)
        except (KeyError,TypeError,ValueError) as e:
            raise _Stop(STATUS_REFUSED,f"exact acquisition input: {e} (nothing sent)",category="input")
        self.orientation = job0.resolved_orientation()
        if self.spec is None:
            raise _Stop(STATUS_REFUSED, "the job has no specimen block: the MoveIt scene is built from the design (nothing sent)",
                        category="input")
        self.placement = job_placement(job0, self.doc)        # the resting face (gravity + the design's statement), the plate normal
        if self.placement["problems"]:
            raise _Stop(STATUS_REFUSED, f"the specimen cannot be placed in the cell world: {'; '.join(self.placement['problems'])} "
                                        "(nothing sent)", category="input")
        # the setup cell file (its declared objects; a standing specimen's installation height - floated above the real floor, never
        # assumed 0: without it nothing is planned or moved in the job scene)
        try:
            self.cell_setup = cell_setup_of_job(self.doc, job0)
        except ValueError as e:
            raise _Stop(STATUS_REFUSED, f"the setup cell file: {e} (nothing sent)", category="input")
        if self.placement["face"] != "back" and (self.cell_setup is None or (self.cell_setup.get("installation") is None
                                                                             and self.cell_setup.get("assembly") is None)):
            from .cell_world import installation_unresolved_text
            raise _Stop(STATUS_REFUSED, installation_unresolved_text(
                "the job names no setup cell file" if self.cell_setup is None else
                f"the setup cell file {self.cell_setup['file']} has no specimen_installation") + " (nothing sent)", category="input")
        plat, be = self.rs, self.rs.backend
        if not (callable(getattr(plat, "reach_candidates", None)) and callable(getattr(plat, "set_scene_boxes", None))):
            raise _Stop(STATUS_REFUSED, f"the platform ({getattr(plat, 'adapter', '?')}) has no joint-space planning / collision scene "
                                        "(the MoveIt adapter is needed; nothing sent)", category="config")
        try:
            self.calib = attach_tool_body(self.calib, self.settings)
        except ValueError as e:
            raise _Stop(STATUS_REFUSED, f"tool body: {e} (nothing sent)", category="config")
        # motion config: the platform's TCP / acceleration limits (the speeds below are capped by them)
        self.cfg = be.cfg if (be is not None and self.sess.armed) else plat.gates.motion_config(self.settings, self.expected_mode)
        self.cfg.expected_mode = self.expected_mode
        self.cfg.progress_cb = self.log
        if self.motion_timeout_s is not None:
            self.cfg.default_timeout_s = float(self.motion_timeout_s)
        motion_policy=getattr(self.cfg,'motion_admission',None)
        v_max = float(self.cfg.v_eff_max_mps)
        a_max = getattr(self.cfg, "a_eff_max_mps2", None)
        from scan_core import motion_limits as ML
        v_req = ML.measure_speed_mps(self.measure_speed_override, job0.speed_mps)     # the one reader of the leg speed
        if motion_policy is None:
            self.accel = min(float(job0.accel_mps2), float(a_max)) if a_max is not None else float(job0.accel_mps2)
            self.v_pos = ML.positioning_speed_mps(v_max, self.local_speed_arg)
            self.v_scan = min(v_max, v_req)
        else:
            settings=ML.session_motion_settings(motion_policy)
            self.accel=float(job0.accel_mps2)
            self.v_pos=settings['position_speed_mps'] if self.local_speed_arg is None else float(self.local_speed_arg)
            self.v_scan=float(v_req)
        if self.requested_acquisition is not None:
            exact=self.requested_acquisition;v=exact['speed_mps'];a=exact['accel_mps2']
            if ((self.measure_speed_override is not None and self.measure_speed_override!=v)
                    or motion_policy is None and (v>v_max or a_max is not None and a>float(a_max))):
                raise _Stop(STATUS_REFUSED,'exact acquisition speed/acceleration cannot be substituted by a goal/platform cap (nothing sent)',category='input')
            self.v_scan,self.accel=v,a
            from .requested_acquisition import acquisition_distances
            acquisition_distances(exact)
            job0=dataclasses.replace(job0,speed_mps=v,accel_mps2=a,profile_fps=exact['profile_fps'])
        if motion_policy is not None:
            from scan_core import motion_limits as ML
            self.cfg.v_cmd_max_mps=self.cfg.v_eff_max_mps=max(self.v_pos,self.v_scan)
            self.cfg.a_eff_max_mps2=self.accel
            self.motion_requests={key:ML.policy_motion_request(motion_policy,v,self.accel)
                for key,v in [('position',self.v_pos),('scan',self.v_scan)]}
        if not (self.v_pos > 0.0 and self.v_scan > 0.0 and self.accel > 0.0):
            raise _Stop(STATUS_REFUSED, f"speeds / acceleration must be > 0 (positioning {self.v_pos}, scan {self.v_scan} m/s, "
                                        f"{self.accel} m/s^2; nothing sent)", category="config")
        job0 = self._apply_safety_policy(job0)
        if self.policy.joint_margin_rad is None:
            raise _Stop(STATUS_REFUSED, "the platform config gives no joint tolerance (moveit_jtc.tracking_error_max_rad): every planned "
                                        "configuration keeps that margin to its joint limits (nothing sent)", category="config")
        try:
            init = gate_and_arm(self.sess, self.cfg, self.expected_mode, kill_switch=self.kill_switch, key_source=self.key_source,
                                log=self.log, constraint_contexts=("scan", "transit"))
        except PlatformNotReady as e:
            raise _Stop(STATUS_REFUSED, f"{e} (nothing sent)", category="motion")
        except ScanRefused as e:
            raise _Stop(STATUS_REFUSED, str(e), category="config")
        reference_source=(self.requested_acquisition or {}).get('source') or {}
        if not isinstance(reference_source,dict):
            raise _Stop(STATUS_REFUSED,'exact acquisition source must be an object',category='config')
        reference_bind=getattr(self.rs.backend,'set_expected_reference_posture_sources',None)
        reference_required=reference_source.get('reference_binding_required',False)
        if not callable(reference_bind):
            if reference_required or reference_source.get('reference_posture_sources') is not None:
                raise _Stop(STATUS_REFUSED,'backend cannot bind original task cable reference source',category='config')
            self.res.plan['reference_posture_binding']=dict(status='legacy_unbound',required=False)
        else:
            try:
                self.res.plan['reference_posture_binding']=reference_bind(
                    reference_source.get('reference_posture_sources'),required=reference_required)
            except MotionError as error:
                raise _Stop(STATUS_REFUSED,'original cable reference source: '+str(error),category='config') from error
        bind=getattr(self.rs.backend,'set_optical_ownership',None)
        if self.optical_owner is not None and (not callable(bind) or not callable(getattr(self.rs.backend,'_optical_binding',None))):
            raise _Stop(STATUS_REFUSED,'backend cannot enforce the selected canonical optical owner',category='config')
        if self.optical_owner is not None and any(not callable(getattr(self.rs.pose,n,None))
                for n in ('add_joint_listener','remove_joint_listener','latest_joint_state')):
            raise _Stop(STATUS_REFUSED,'pose source cannot monitor original measured optical-owner samples',category='config')
        if callable(bind):
            try:bind(self.optical_owner)
            except (MotionError,ValueError) as e:
                raise _Stop(STATUS_REFUSED,'optical source ownership: '+str(e),category='config') from e
        if self.optical_owner is not None and (self.rs.backend._optical_binding() or (None,))[0]!=self.optical_owner:
            raise _Stop(STATUS_REFUSED,'backend did not bind the exact selected optical source owner',category='config')
        if not (callable(getattr(self.rs.backend, "check_joint", None)) and callable(getattr(self.rs.backend, "move_checked_joint", None))):
            raise _Stop(STATUS_REFUSED, "the motion backend has no checked joint-space moves (nothing sent)", category="config")
        self._decide("setup", f"inputs: rough S {np.round(job0.start, 4).tolist()} m, E {np.round(job0.end, 4).tolist()} m "
                              f"({job0.base_frame}, {float(np.linalg.norm(np.asarray(job0.end) - np.asarray(job0.start))) * 1e3:.1f} mm "
                              f"apart); view: standoff {job0.standoff_m * 1e3:.1f} mm, pitch {job0.pitch_deg:+.1f} deg, incidence "
                              f"{job0.incidence_tilt_deg:+.1f} deg, {job0.profile_fps:g} fps; data span beyond the ends {job0.lead_in_m * 1e3:.0f} / "
                              f"{job0.lead_out_m * 1e3:.0f} mm; speeds: legs {self.v_scan * 1e3:.1f} mm/s ("
                              + ("goal" if self.measure_speed_override is not None else "the job's speed_mps")
                              + f"; spacing {self.v_scan / float(job0.profile_fps) * 1e3:.2f} mm), positioning {self.v_pos * 1e3:.1f} mm/s, "
                              f"acceleration {self.accel:g} m/s^2 (platform TCP limit {v_max * 1e3:.1f} mm/s); default speed "
                              f"{getattr(init, 'default_speed', float('nan'))}",
                     speeds={"leg_mps": self.v_scan, "positioning_mps": self.v_pos, "accel_mps2": self.accel, "platform_v_max_mps": v_max})
        self._decide("setup", f"robot model (the planners' joint limits, robot_description): {self._limits_text()}")
        self._world(job0)

    def _apply_safety_policy(self, job0: ScanJob) -> ScanJob:
        """The safety policy (scan_l0.safety.derive_policy: the platform's one clearance + the derived stopping distance, arrival
        tolerance, sensor near limit) and the torch keypoint from the robot model (platform tool_geometry: the weld torch's TCP and nozzle
        end; the wire end = TCP + the job's process stick-out (from the TCP, D2 2026-11-04) along the torch axis) - the same rule as the auto-teach
        runs (AutoTeach._apply_safety_policy), so the envelope and the guard keep the same tool."""
        try:
            kwargs={};v_max=float(self.cfg.v_eff_max_mps)
            if getattr(self.cfg,'motion_admission',None) is not None:
                from scan_core import motion_limits as ML
                request=ML.policy_motion_request(self.cfg.motion_admission,v_max,self.accel)
                v_max=request['execution']['speed_mps'];kwargs['execution_request']=request
                self.cfg.stopping_speed_bound_mps=v_max
            self.policy = derive_policy(self.settings.params, self.calib, job0, v_max_mps=v_max,
                                        guard_rate_hz=GuardThresholds.rate_hz,**kwargs)
        except PolicyError as e:
            raise _Stop(STATUS_REFUSED, f"{e} (nothing sent)", category="config")
        sf = self.settings.safety
        prot = sf.get("torch_protrusion_m")
        prot = None if prot in (None, "null") else float(prot)
        ign = ignored_inputs(self.doc, sf)
        if ign:
            from scan_core.types import RETIRED_JOB_KEYS
            self.res.plan["ignored"] = [f"ignored: {k}" for k in ign]
            self._decide("safety", "ignored: " + ", ".join(ign) + " - " + "; ".join(
                sorted({RETIRED_JOB_KEYS[k.split(".", 1)[1]] for k in ign})), ignored=ign)
        T_tcp = getattr(self.calib, "torch_tcp_eoat", None)
        if T_tcp is not None:
            try:
                wdoc = weld_process_doc(self.doc, job0.position)
                proc = WeldProcess.from_dict(wdoc)
                stick = float(proc.stick_out_mm)
            except (TypeError, ValueError) as e:
                raise _Stop(STATUS_REFUSED, f"job weld_plan: {e} (nothing sent)", category="input")
            self.wire = None
            wire_fn = getattr(self.rs, "wire_for_scan", None)
            if callable(wire_fn):                   # the robot-model platform: the ONE wire (scan_core.scan_tool_geometry)
                declared = isinstance(wdoc, dict) and wdoc.get("wire_diameter_mm") is not None
                try:
                    self.wire = wire_fn(stick_out_mm=stick, stick_out_source=f"job weld_plan.stick_out_mm "
                                        f"({proc.provenance.get('stick_out_mm', 'the job')})",
                                        wire_diameter_mm=float(proc.wire_diameter_mm) if declared else None,
                                        wire_diameter_source="job weld_plan.wire_diameter_mm")
                except ValueError as e:
                    raise _Stop(STATUS_REFUSED, f"the welding wire: {e} (nothing sent)", category="config")
                stick = float(self.wire["length_mm"])
                self.res.plan["wire"] = dict(self.wire)
                self._decide("safety", f"welding wire: {self.wire['why']}", wire=dict(self.wire))
            tg = getattr(self.calib, "tool_geometry", None)
            if tg is not None:
                self.res.plan["tool_geometry"] = dict(tg)
            T_tcp = np.asarray(T_tcp, dtype=float)
            tip = T_tcp[:3, 3] + T_tcp[:3, 2] * stick * 1e-3       # the wire end = TCP + the wire length (= the job's stick-out)
            prot = float(tip[2] - self.calib.p_opt_eoat[2])
            job0 = dataclasses.replace(job0, torch_lateral_m=(float(tip[0]), float(tip[1])))
            self._decide("safety", f"torch keypoint from the robot model: eoat ({tip[0] * 1e3:+.2f}, {tip[1] * 1e3:+.2f}, "
                                   f"{tip[2] * 1e3:+.2f}) mm ({self.calib.torch_tip_source})")
        job0 = self.policy.apply(job0, torch_protrusion_m=prot)
        self._decide("safety", self.policy.summary(), policy=self.policy.as_dict())
        return job0

    def _world(self, job0: ScanJob) -> None:
        """The scene of the job geometry: the cell world of the two rough points and the design (CellWorld.from_rough_points: plate top
        through the rough line - raised by what the hit face may be below it -, specimen box, support slab, the space under the specimen;
        every solid grown by the policy clearance) → the envelope planes of the job and the MoveIt objects (hongik/...). The arm at its
        current pose inside the world is refused before any motion, with the link and the object."""
        pl = self.placement
        try:
            # the world's reach: the farthest the optical origin can be from the line - the sensor window's far end (the capture
            # standoff is derived inside it, module docstring 'the standoff') + the retreat L; an exact route: its own distances
            reach=(float(self.settings.z_valid_mm[1])*1e-3 if self.requested_acquisition is None else float(job0.standoff_m))+float(job0.safe_clearance_m)
            if self.requested_acquisition is not None:
                from .requested_acquisition import acquisition_distances
                _height,distance=acquisition_distances(self.requested_acquisition)
                reach=max(reach,distance+self.requested_acquisition['lift_m'])
                A,B=np.asarray(job0.start),np.asarray(job0.end);segment=B-A
                for value in self.requested_acquisition['optical'].values():
                    point=np.asarray(value,float)[:3,3]
                    t=float(np.clip((point-A)@segment/(segment@segment),0.,1.))
                    reach=max(reach,float(np.linalg.norm(point-(A+t*segment))))
            w = CellWorld.for_job(job0, self.spec, pl, rough_hit=self.rough_hit, clearance_m=float(self.policy.clearance_m),
                                  reach_m=reach, platform=self.rs, setup=self.cell_setup)
        except SetupUnresolved as e:
            raise _Stop(STATUS_REFUSED, f"{e} (nothing sent)", category="input")
        except (ValueError, MotionError) as e:
            raise _Stop(STATUS_REFUSED, f"the cell world of the rough points could not be built: {e} (nothing sent)", category="input")
        env = w.envelope()
        if self.requested_acquisition is not None:
            normal=np.asarray(env['plate_normal'],float);origin=np.asarray(env['plate_point_m'],float)
            heights=[float(normal@(np.asarray(self.requested_acquisition['optical'][key],float)[:3,3]-origin))
                     for key in ('from_m','to_m')]
            standoff=max(heights)
            if not np.isfinite(standoff) or not standoff>0:
                raise _Stop(STATUS_REFUSED,'exact optical route has no positive height above the existing world plate (nothing sent)',category='input')
            self._exact_world_distances=dict(plane_point_m=origin.tolist(),plane_normal=normal.tolist(),
                optical_normal_height_range_m=[min(heights),max(heights)],effective_standoff_m=standoff)
            job0=dataclasses.replace(job0,standoff_m=standoff)
        self._decide("world", f"placement: the specimen rests on its {FACE_TEXT[w.support_face]} ("
                              + (f"the design's {pl['design_face_text']}" if pl.get("design_face") else "no design statement in the job")
                              + f"; with the taught points and gravity the {FACE_TEXT[pl['derived_face']]} faces down); plate normal "
                              f"{np.round(w.plate_normal, 4).tolist()} from {pl['normal_source']}", placement=pl)
        # the world's plate normal is the job's from here (on its back: up made perpendicular to the rough line = the rough job's; on an
        # end face: the measured plate face), its support the floor of every rule that has one (the table rule; the vertical floor rule).
        # The support is the REAL support / floor: on the back the plate's own support; standing (floated) the specimen's lower end
        # minus the setup's installation height - the lower end itself is never a floor (user 2026-11-01), so the 3G floor rule and
        # the table rule both read the real floor and the open space below the lower end stays open to the tool.
        if self.cell_setup is not None:
            inst = self.cell_setup.get("installation")
            self._decide("world", f"setup cell file {self.cell_setup['file']} (sha256 {self.cell_setup['sha256'][:12]}): "
                                  f"{len(self.cell_setup['objects'])} declared object(s) in the scene; installation height "
                                  + ("not given" if inst is None else f"{inst['floor_to_lower_end_m'] * 1e3:.1f} mm ({inst['source']})")
                                  + ("" if inst is None and w.support_face == "back" else
                                     f" - the real floor {float(env['floor_m']):.4f} m below the specimen's lower end "
                                     f"{float(env['lower_end_m']):.4f} m"),
                         cell_setup={"file": self.cell_setup["file"], "sha256": self.cell_setup["sha256"], "installation": inst})
        job = dataclasses.replace(job0, surface_normal=np.asarray(w.plate_normal, dtype=float), plate_top_measured_m=float(env["plate_top_m"]),
                                  table_z_m=float(env["floor_m"]), floor_z_m=float(env["floor_m"]),
                                  plate_plane_measured=merge_plate_plane(None, (env["plate_point_m"], env["plate_normal"])))
        self.job, self.world = job, w
        # the envelope's plate-referenced rules (D3): on the infinite plate plane / top, or - a declared assembly - restricted to the
        # declared solids (CellWorld.plate_region; exec-bfenv 2026-11-02, user decision); the MoveIt scene below is unchanged
        self.plate_region = w.plate_region()
        self.res.plan["plate_envelope"] = (PLATE_ENVELOPE_INFINITE if self.plate_region is None else self.plate_region.describe())
        self._decide("world", "envelope (D3) plate-referenced rules: " + self.res.plan["plate_envelope"])
        objs = w.moveit_objects()
        try:                                          # R146 prototype: recording only (the scene source document's clearances)
            from .scene_declarations import DECLARATIONS
            DECLARATIONS.declare_clearance("scan_back_forth", {
                "C_mm": float(self.policy.clearance_m) * 1e3, "stopping_mm": float(self.policy.stopping_m) * 1e3,
                "limit_L_mm": float(self.policy.limit_m) * 1e3, "world_reach_mm": float(reach) * 1e3,
                "scenes": {"hongik/": {"growth_mm": float(self.policy.clearance_m) * 1e3,
                                       "rule": "CellWorld solids (specimen, bounded floor slab, under, cell boxes) grown by C; "
                                               "assembly meshes by C + fabrication tolerance"}},
                "source": "scan_back_forth._world: safety.derive_policy (C, s); CellWorld.for_job"})
        except Exception:  # noqa: BLE001
            pass
        if not self.rs.set_scene_boxes(objs):
            raise _Stop(STATUS_REFUSED, "the cell world could not be applied to the MoveIt scene (nothing sent)", category="motion")
        self.scene_ids = sorted(o["id"] for o in objs)
        att = (getattr(self, "wire", None) or {}).get("attached_object")
        if att is not None:                          # the one wire when the robot model has none (scan_core.scan_tool_geometry)
            if not self.rs.attach_scene_objects([att]):
                raise _Stop(STATUS_REFUSED, "the welding wire could not be attached in the MoveIt scene (nothing sent)", category="motion")
            self.scene_ids = sorted(self.scene_ids + [att["id"]])
        meshes = w.moveit_meshes()                  # the setup's declared assembly (scan_l0.assembly_scene), grown by C
        if meshes:
            if not (callable(getattr(self.rs, "set_scene_meshes", None)) and self.rs.set_scene_meshes(meshes)):
                raise _Stop(STATUS_REFUSED, "the declared assembly could not be applied to the MoveIt scene (nothing sent)",
                            category="motion")
            self.scene_ids = sorted(self.scene_ids + [o["id"] for o in meshes])
        self._scene_applied = (objs, meshes)          # the clearance row's solids (scan_l0.capture_standoff.collision_solids)
        rec = w.to_dict()
        self.res.world.append(rec)
        self._event("world", **rec)
        self._decide("world", f"{w.summary()} [the rough points and the design]", world=rec)
        fn = getattr(self.rs, "state_contacts", None)
        r = fn() if callable(fn) else {"valid": True}
        if not (r or {}).get("valid", True):
            contacts = list(r.get("contacts") or [])
            raise _Stop(STATUS_REFUSED, f"the arm at its current pose is not valid for planning in the cell world: "
                                        f"{w.explain(contacts) or r.get('why')} - inside the world (grown by C {w.C * 1e3:.0f} mm) or "
                                        "self-collision; move the arm clear (arm-end button) and start again (nothing sent)",
                        category="motion")

    # ---- plan ---------------------------------------------------------------------------------------------------------
    def _option_job(self, direction: str, sign: int, psi_deg: float = 0.0, *, tilt=None, standoff=None, pitch=None,
                    calib=None) -> ScanJob:
        """The line job of one candidate: from the first end to the other (start / end swapped for E->S), the tool yaw's progression
        sign, the incidence across the seam psi_deg about the TAUGHT S->E line (the job's own start -> end is E->S for E->S: -psi), the
        job's vertical-travel rule read so that the line travels start -> end (path_gen.scan_s_range: its travel sign +1). tilt = the
        view's incidence tilt along the seam (None = the job's; the planner's assembly-aware views), standoff = the capture standoff
        [m] (None = the reference standoff of the derivation: the line's rotation does not depend on it - module docstring 'the
        standoff'). pitch = the view's pitch along the seam (None = the job's; exec-legpitch: a leg's own pitch). calib = the sensor
        mounting the line is measured with (None = the run's; the stripe yaw's footprint)."""
        pitch_, tilt_ = self._view_angles(direction, sign, tilt, pitch=pitch)
        return self._line_job(direction, sign, psi_deg, pitch_, tilt_, standoff=standoff, calib=calib)

    def _line_job(self, direction: str, sign: int, psi_deg: float, pitch_deg: float, tilt_deg: float, *,
                  standoff=None, calib=None, yaw: bool = True) -> ScanJob:
        """_option_job at the given view angles along the seam (pitch_deg, incidence_tilt_deg about the tool's own axes), with the
        planner's stripe yaw of that view (_stripe_yaw; yaw False = none: the absolute view's reference frames)."""
        S, E = np.asarray(self.job.start, dtype=float), np.asarray(self.job.end, dtype=float)
        a, b = (E, S) if direction == "E->S" else (S, E)
        kw = job_to_dict(self.job)
        kw["torch_lateral_m"] = tuple(kw["torch_lateral_m"])
        d_abs = self.job.view_toward_unit()
        kw.update(start=a.tolist(), end=b.tolist(), progression_sign=int(sign), speed_mps=float(self.v_scan), bidirectional=False,
                  plate_top_measured_m=self.job.plate_top_measured_m, plate_plane_measured=self.job.plate_plane_measured,
                  table_z_m=self.job.table_z_m, job_id=f"{self.job.job_id or 'job'}_bf_{direction.replace('->', '_')}",
                  incidence_across_deg=float(psi_deg) if direction == "S->E" else -float(psi_deg),
                  pitch_deg=float(pitch_deg), incidence_tilt_deg=float(tilt_deg),
                  standoff_m=float(self._standoff_ref() if standoff is None else standoff),
                  # the line job's start / end may be swapped: an absolute view is carried as the base-frame seam direction it names
                  view_toward=None if d_abs is None else tuple(float(x) for x in d_abs), stripe_yaw_deg=0.0)
        job = ScanJob(**kw)
        if scan_s_range(job)[2] != 1:            # the job's vertical-travel rule reads this line the other way round
            job = dataclasses.replace(job, vertical_direction="up" if job.vertical_direction == "down" else "down")
        job.validate()
        if yaw:
            rec = self._stripe_yaw(job, self.calib if calib is None else calib)
            if rec["yaw_deg"] != 0.0:
                job = dataclasses.replace(job, stripe_yaw_deg=float(rec["yaw_deg"]))
                job.validate()
        return job

    # the stripe yaw's modes, tried in this order when a plan is refused (_plan_with_stripe_yaw): the smaller-yaw sign of each line,
    # the other sign, none (the stripe perpendicular to the taught line - recorded with the refusals)
    STRIPE_YAW_MODES = ("smaller", "other", "none")

    def _stripe_yaw(self, job: ScanJob, calib) -> dict:
        """The planner's stripe yaw of one line job (scan_l0.stripe_yaw: the smallest yaw about the plate normal for which one frame's
        stripe on each plate top spans the frame spacing, over the taught line's direction error and the orientation tolerance) in
        the current mode (STRIPE_YAW_MODES); {yaw_deg: 0, why} when the job does not let the planner yaw the stripe, for an exact
        requested acquisition (its own view) and in mode 'none'. Cached per line."""
        mode = getattr(self, "_stripe_yaw_mode", "smaller")
        if not bool(getattr(self.job, "stripe_yaw_planner", True)):
            return {"yaw_deg": 0.0, "why": "job.stripe_yaw_planner false: the stripe perpendicular to the taught line"}
        if self.requested_acquisition is not None:
            return {"yaw_deg": 0.0, "why": "an exact requested acquisition keeps its own view"}
        if mode == "none":
            return {"yaw_deg": 0.0, "why": "no yawed plan admitted (both signs refused): the stripe perpendicular to the taught line"}
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        from . import stripe_yaw as SY
        key = (id(calib), mode, tuple(np.round(np.asarray(job.start, dtype=float), 12)), tuple(np.round(np.asarray(job.end, dtype=float), 12)),
               int(job.progression_sign), round(float(job.incidence_across_deg), 9), round(float(job.pitch_deg), 9),
               round(float(job.incidence_tilt_deg), 9), round(float(job.standoff_m), 12), round(float(job.speed_mps), 12),
               float(job.profile_fps), str(job.vertical_direction))
        cache = self.__dict__.setdefault("_stripe_yaw_cache", {})
        if key not in cache:
            vkey = (key[0],) + key[2:8] + key[10:]       # the view without its standoff (stripe_yaw.view_optics: exact in s)
            optics = self.__dict__.setdefault("_stripe_optics_cache", {})
            if vkey not in optics:
                optics[vkey] = SY.view_optics(job, calib)
            near, far = self._sensor_window()
            L_taught = float(np.linalg.norm(np.asarray(self.job.end, dtype=float) - np.asarray(self.job.start, dtype=float)))
            sgn = None
            if mode == "other":
                best = SY.derive(job, calib, spec=self.spec, speed_mps=float(job.speed_mps), fps=float(job.profile_fps),
                                 taught_length_m=L_taught, orient_tol_deg=float(self.policy.goal_tol_deg),
                                 fov_slope=float(SM.fov_slope), fov_intercept_m=float(SM.fov_intercept) * 1e-3, window_m=(near, far),
                                 n_columns=int(SM.n_columns), optics=optics[vkey])
                sgn = -int(best.get("sign") or 1)
            rec = SY.derive(job, calib, spec=self.spec, speed_mps=float(job.speed_mps), fps=float(job.profile_fps),
                            taught_length_m=L_taught, orient_tol_deg=float(self.policy.goal_tol_deg),
                            fov_slope=float(SM.fov_slope), fov_intercept_m=float(SM.fov_intercept) * 1e-3, window_m=(near, far),
                            n_columns=int(SM.n_columns), sign=sgn, optics=optics[vkey])
            rec["mode"] = mode
            cache[key] = rec
        return cache[key]

    def _view_angles(self, direction: str, sign: int, tilt=None, *, pitch=None) -> tuple:
        """The view angles along the seam (pitch_deg, incidence_tilt_deg) of one candidate (a first end, a tool yaw).

        Not absolute (job.view_toward None): the job's own - the angles are about the tool's axes, so the view's lean along the seam
        turns with the tool yaw. Absolute (job.view_toward names a seam end / direction d): the job's angles are the view of the
        REFERENCE tool pose, the tool whose progression axis x_eoat points along d (S->E with the progression sign of d along S->E -
        path_gen.sensor_frames: x_eoat = sign x travel); a candidate gets the sign combination (+-pitch, +-tilt) whose tool z axis
        and seam point -> optical origin offset (d_opt) are those of the reference - exact equality of the frames' geometry, not a
        threshold: on a plate lying on its back both angles turn with the tool (the other yaw takes both mirrored), standing (3G) the
        tilt is referenced to gravity and only the pitch mirrors. Both legs of a candidate keep one tool pose already (module
        docstring), so every planned leg looks along d. No combination reproduces it: JobError (cannot happen for the two tool
        yaws about the plate normal)."""
        p0 = float(self.job.pitch_deg if pitch is None else pitch)
        t0 = float(self.job.incidence_tilt_deg if tilt is None else tilt)
        d_abs = self.job.view_toward_unit()
        if d_abs is None:
            return p0, t0
        cache = self.__dict__.setdefault("_view_cache", {})
        key_ = (direction, int(sign), p0, t0, tuple(np.round(np.asarray(self.job.start, dtype=float), 12)),
                tuple(np.round(np.asarray(self.job.end, dtype=float), 12)), tuple(np.round(d_abs, 12)))
        if key_ not in cache:
            import warnings
            from scan_core.types import IncidenceTiltWarning
            with warnings.catch_warnings():                # the trial combinations only (the chosen one warns where it is used)
                warnings.simplefilter("ignore", IncidenceTiltWarning)
                cache[key_] = self._view_angles_solve(direction, sign, p0, t0, d_abs)
        return cache[key_]

    def _view_angles_solve(self, direction: str, sign: int, p0: float, t0: float, d_abs) -> tuple:
        """_view_angles of an absolute view (see there)."""
        u_se = unit(np.asarray(self.job.end, dtype=float) - np.asarray(self.job.start, dtype=float))
        s_ref = 1 if float(d_abs @ u_se) > 0.0 else -1
        fr = sensor_frames(self._line_job("S->E", s_ref, 0.0, p0, t0, yaw=False), self.calib)
        z_ref, d_ref = fr.R_base_eoat[:, 2].copy(), np.asarray(fr.d_opt, dtype=float).copy()
        best = None
        for p_, t_ in ((p0, t0), (-p0, t0), (p0, -t0), (-p0, -t0)):
            fr = sensor_frames(self._line_job(direction, sign, 0.0, p_, t_, yaw=False), self.calib)
            err = float(np.linalg.norm(fr.R_base_eoat[:, 2] - z_ref)) + float(np.linalg.norm(np.asarray(fr.d_opt) - d_ref))
            if best is None or err < best[0]:
                best = (err, p_, t_)
        # the combinations differ by >= 2 sin(min nonzero angle) - an exact match is ~1e-15; anything else is not the view
        if best[0] > 1e-9 * max(1.0, float(self.job.standoff_m)):
            raise JobError(f"view_toward: no pitch / tilt sign combination of the tool yaw {direction} {sign:+d} reproduces the "
                           f"absolute view (residual {best[0]:.3g})")
        return best[1], best[2]

    def _unspanned(self) -> dict:
        """Per taught point the design length the rough points do not span on that side (the cell world's prior: each end extended
        outward by the design length minus |S - E|, which end is unknown - 0 at the end resting on the support) {S: m, E: m}."""
        ends = (self.world.ends if self.world is not None else None) or {}
        b = list(ends.get("beyond_m") or (0.0, 0.0))
        return {"S": max(0.0, float(b[0])), "E": max(0.0, float(b[1]))}

    # ---- the capture standoff (module docstring 'the standoff'; scan_l0.capture_standoff) -------------------------------------
    def _fixed_standoff(self) -> Optional[float]:
        """The operator's explicit capture standoff of THIS run - a run-time override of job.standoff_m (the client's --standoff-mm /
        --set job.standoff_m: an experiment variable), checked against the admissible set like a derived one - else None (derived)."""
        for r in (((self.doc or {}).get("meta") or {}).get("job_overrides") or []):
            if isinstance(r, dict) and r.get("path") == "job.standoff_m":
                return float((self.job or self.job0).standoff_m)
        return None

    def _sensor_window(self) -> tuple:
        """(the guard's near limit standoff_min, the valid window's far end) [m] - the policy's and the platform's sensor values."""
        return float(self.policy.standoff_min_m), float(self.settings.z_valid_mm[1]) * 1e-3

    def _standoff_ref(self) -> float:
        """The standoff of the line computations that do not depend on it (the tool rotation; the derivation's reference line): the
        operator's fixed standoff when given, else the middle of the guarded window [standoff_min, z_far] (not a choice)."""
        fx = self._fixed_standoff()
        if fx is not None:
            return fx
        near, far = self._sensor_window()
        return 0.5 * (near + far)

    def _scene_solids(self) -> list:
        if getattr(self, "_solids", None) is None or getattr(self, "_solids_world", None) is not self.world:
            from .capture_standoff import world_solids
            self._solids, self._solids_world = world_solids(self.world), self.world
        return self._solids

    def _collision_solids(self) -> list:
        """The platform's MoveIt scene of this world as it was applied (_world: the boxes grown by C, the assembly meshes grown by
        C + the declared tolerance) - the clearance row's solids."""
        if getattr(self, "_coll", None) is None or getattr(self, "_coll_world", None) is not self.world:
            from .capture_standoff import collision_solids
            objs, meshes = getattr(self, "_scene_applied", None) or (self.world.moveit_objects(), self.world.moveit_meshes())
            self._coll, self._coll_world = collision_solids(objs, meshes), self.world
        return self._coll

    def _work_solids(self) -> list:
        """The work pieces of the scene as applied ([(id, vertices)]: the specimen box grown by C and the declared assembly's pieces)
        - their footprint decides whether the approach lifts straight up first (scan_l0.move_plan.move_to)."""
        from .capture_standoff import collision_solids
        objs, meshes = getattr(self, "_scene_applied", None) or (self.world.moveit_objects(), self.world.moveit_meshes())
        return collision_solids([o for o in objs if o.get("role") == "specimen"], meshes)

    def _tool_points_flange(self) -> np.ndarray:
        """The tool's convex model in the flange frame: the body hull (calib.body_points_eoat) + the keypoints (the job's torch)."""
        if getattr(self, "_tool_pf", None) is None:
            from scan_core.path_gen import tool_keypoints
            from scan_core.tool_body import body_points_base
            kp = tool_keypoints(np.eye(4), self.calib, self.job)
            P = [np.array(list(kp.values()), dtype=float)]
            B = getattr(self.calib, "body_points_eoat", None)
            if B is not None:
                P.append(body_points_base(np.asarray(self.calib.T_flange_eoat, dtype=float), B))
            self._tool_pf = np.vstack(P)
        return self._tool_pf

    def _capture_view(self, mount: tuple, direction: str, sign: int, psi_deg: float, frac: float, tilt=None, *,
                      screen: bool = False, pitch=None, ends=None) -> dict:
        """The capture standoff of one candidate (scan_l0.capture_standoff): the admissible set from the declared scene and the
        sensor's window, the choice (the largest smallest margin of the sensor and clearance rows; _arm_standoff adds the arm's rows
        when they bind), or the operator's fixed standoff checked against it. screen = the view search's merit: the clearance at
        each admissible interval's sensor peak only (a lower bound of the choice's margin), not the golden-section. ValueError with
        the reason when no standoff is
        admissible. pitch = the view's pitch along the seam (None = the job's), ends = the seam ends this view must observe (the end
        rows; None = both - exec-legpitch: a leg's own view serves its own end). -> {chosen_m, record, line_at, si, clear}."""
        from . import capture_standoff as CS
        from .cell_world import hit_face_m
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        mid, _keys, calib_m, _mrec = mount
        p_view = float(self.job.pitch_deg if pitch is None else pitch)
        ends_req = ("S", "E") if ends is None else tuple(sorted(ends))
        key = (mid, direction, int(sign), round(float(psi_deg), 9), None if tilt is None else round(float(tilt), 9),
               round(float(frac), 12), bool(screen), round(p_view, 9), ends_req)
        cache = self.__dict__.setdefault("_cv_cache", {})
        if key in cache:
            return cache[key]
        t0 = time.monotonic()
        near, far = self._sensor_window()
        lines: dict = {}

        def line_at(s_):
            k_ = round(float(s_), 12)
            if k_ not in lines:
                lines[k_] = self._line(direction, sign, psi_deg, calib_m, frac, tilt=tilt, standoff=float(s_), pitch=p_view)
            return lines[k_]
        s_ref = 0.5 * (near + far)
        ln_ref = line_at(s_ref)
        L_taught = float(np.linalg.norm(np.asarray(self.job.end, dtype=float) - np.asarray(self.job.start, dtype=float)))
        e = float(self.policy.pose_tol_m)
        vg = CS.view_geometry(ln_ref, calib_m, opening_above_m=float(self.rough_hit["plate_top_above_rough_m"]),
                              deepest_below_m=hit_face_m(self.spec), retreat_m=float(self.job.safe_clearance_m),
                              taught_length_m=L_taught)
        solids = self._scene_solids()
        si = CS.sensor_interval(vg, solids, z_near_m=near, z_far_m=far, e_m=e, fov_slope=float(SM.fov_slope),
                                fov_intercept_m=float(SM.fov_intercept) * 1e-3)
        # the end rows (exec-pitch): each seam end observed - its end face seen, or a declared surface returning inside the window
        # behind the data beyond it; an observation row, not a safety row: kept in the admissible set when the view admits it there
        ef, erec = CS.end_rows(vg, solids, [sp for sp in self._end_spans(ln_ref) if sp["end"] in ends_req], z_far_m=far, e_m=e)
        adm_e = [iv for a_, b_ in si["admissible"] for iv in CS.subtract([a_, b_], ef)]
        if adm_e:
            si = dict(si, forbidden=list(si["forbidden"]) + [f_ for f_ in ef if f_["interval"][0] < si["domain"][1]],
                      admissible=adm_e)
        end_rec = {"met": bool(adm_e), "ends": erec, "ends_required": list(ends_req), "pitch_deg": p_view,
                   "rule": "each seam end observed: its end face seen from the optical origin, or the laser axis behind the data beyond "
                           "the farthest place the plate end can be meets one declared surface inside the valid window (range <= "
                           "z_far - e); kept in the admissible set when the view admits it"}
        cap = max([float(si["gamma"]) * 0.5 * (b_ - a_) for a_, b_ in si["admissible"]] or [0.0])

        def poses_at(s_):
            ln_ = line_at(s_)
            return ln_["T_from"], ln_["T_pre"], ln_["T_to"]
        clear = CS.ClearanceModel(self._tool_points_flange(), self._collision_solids(), cap_m=cap, poses_at=poses_at)

        def clear_m(s_):
            try:
                return clear.margin(s_)[0]
            except (JobError, ValueError):
                return -math.inf
        adm = si["admissible"]
        fixed = self._fixed_standoff()
        binding = lambda a_, b_: sorted({f"{f_['rule']} {f_['solid']} ({f_['family']})" for f_ in si["forbidden"]       # noqa: E731
                                         if abs(f_["interval"][1] - a_) <= 1e-12 or abs(f_["interval"][0] - b_) <= 1e-12})
        if fixed is not None:
            inside = [iv for iv in adm if iv[0] <= fixed <= iv[1]]
            ch = {"chosen_m": fixed, "margin_m": None, "interval": inside[0] if inside else None, "evaluations": 0,
                  "how": "the operator's fixed standoff (run-time override job.standoff_m)"}
        else:
            ch = CS.choose_standoff(si, [clear_m], tol_m=float(self.policy.goal_tol_m), peaks_only=bool(screen))
            ch["how"] = (max(ch["per_interval"], key=lambda r: r["margin_m"])["how"] if ch.get("per_interval") else None)
        top = sorted(si["forbidden"], key=lambda f_: -(f_["interval"][1] - f_["interval"][0]))
        rec = {"rule": CS.RULE, "window_m": [near, far], "pose_tol_m": e, "gamma": si["gamma"], "end_rows": end_rec,
               "admissible_m": [[round(a_, 6), round(b_, 6)] for a_, b_ in adm], "chosen_m": ch["chosen_m"], "how": ch.get("how"),
               "fixed_by_operator": fixed is not None, "evaluations": ch.get("evaluations"),
               "bounds": None if ch.get("interval") is None else {"lower": binding(*ch["interval"])[:3] or ["the window"],
                                                                   "interval_m": [round(v, 6) for v in ch["interval"]]},
               "forbidden": [{"rule": f_["rule"], "solid": f_["solid"], "family": f_["family"],
                              "interval_m": [round(v, 6) if math.isfinite(v) else (None if v != v else str(v)) for v in f_["interval"]]}
                             for f_ in top[:6]]}
        if ch["chosen_m"] is not None and (fixed is None or ch.get("interval") is not None):
            cm, who = clear.margin(ch["chosen_m"])
            rec["margins_m"] = {"sensor": CS.sensor_margin(si, ch["chosen_m"]), "clearance": cm, "nearest_solid": who}
            # the end image (exec-overscan, scan_l0.end_image_span): an end is observed only with its complete edge image - the data
            # at cruise beyond the farthest place the plate end can be reach r5's end window at the chosen standoff (a line the
            # support cuts shorter leaves it incomplete - the pitch choice looks for a view whose images are complete first)
            try:
                cov_c = line_at(ch["chosen_m"])["coverage"]
            except (JobError, ValueError):
                cov_c = {}
            short = {e_: {"data_beyond_farthest_end_m": cov_c[e_]["data_beyond_farthest_end_m"],
                          "end_image_required_m": cov_c[e_]["end_image_required_m"], "cut_by": cov_c[e_].get("cut_by")}
                     for e_ in ends_req if e_ in cov_c and cov_c[e_].get("end_image_complete") is False}
            end_rec["end_image"] = {e_: {"complete": cov_c[e_].get("end_image_complete"),
                                         "data_beyond_farthest_end_m": cov_c[e_]["data_beyond_farthest_end_m"],
                                         "required_m": cov_c[e_]["end_image_required_m"]} for e_ in ends_req if e_ in cov_c}
            end_rec["complete"] = not short
            if short:
                end_rec["why_incomplete"] = "the end image is incomplete at the chosen standoff: " + "; ".join(
                    f"{e_} data {v_['data_beyond_farthest_end_m'] * 1e3:+.1f} mm < required {v_['end_image_required_m'] * 1e3:.1f} mm"
                    + (f" (cut by the {v_['cut_by']})" if v_["cut_by"] else "") for e_, v_ in short.items())
        self._cv_compute_s = getattr(self, "_cv_compute_s", 0.0) + (time.monotonic() - t0)    # the run's total (plan record)
        why = None
        if not adm:
            why = ("no capture standoff in the sensor's window: " + (si.get("why") or "; ".join(
                f"{f_['rule']} {f_['solid']} ({f_['family']}) {f_['interval'][0] * 1e3:.0f}..{f_['interval'][1] * 1e3:.0f} mm"
                for f_ in top[:3])) + f" (window {near * 1e3:.0f}..{far * 1e3:.0f} mm)")
        elif fixed is not None and ch.get("interval") is None:
            why = (f"the operator's fixed capture standoff {fixed * 1e3:.1f} mm is not admissible (admissible "
                   + ", ".join(f"{a_ * 1e3:.1f}..{b_ * 1e3:.1f}" for a_, b_ in adm) + " mm)")
        out = {"chosen_m": None if ch["chosen_m"] is None else float(ch["chosen_m"]), "record": rec, "line_at": line_at, "si": si,
               "clear_m": clear_m, "margin_m": ch.get("margin_m"), "why": why}
        cache[key] = out
        return out

    def _end_spans(self, ln: dict) -> list:
        """The line's two ends for the end rows (capture_standoff.end_rows): per end the leg's hit span beyond the farthest place the
        plate end can be (along the line job's u from its start: the first end at 0, the other at L) and the outward seam direction."""
        job, cov, L = ln["job"], ln["coverage"], float(ln["ov"]["L_m"])
        u = unit(np.asarray(job.end, dtype=float) - np.asarray(job.start, dtype=float))
        first = ln["first"]
        other = "E" if first == "S" else "S"
        cf, co = cov[first], cov[other]
        return [{"end": first, "t0": -float(cf["scanned_beyond_m"]), "t1": -float(cf["plate_end_allowance_m"]), "u_out": -u},
                {"end": other, "t0": L + float(co["plate_end_allowance_m"]), "t1": L + float(co["scanned_beyond_m"]), "u_out": u}]

    @staticmethod
    def _confounding(ln: dict, ends) -> dict:
        """The end-face / top confounding along the seam of one line (scan_l0.end_image_span 'the end-face / top confounding'): per
        seam end in `ends` its band [m] (0: the stripe does not light that end's face), the view's value = the largest -> {band_m,
        ends: {end: {lit, band_m}}} or {band_m: None, why} when it cannot be derived (the pitch choice then orders by margin only)."""
        ef = (ln.get("end_image") or {}).get("end_face")
        if not ef or "why" in ef:
            return {"band_m": None, "why": (ef or {}).get("why", "the end image span gives no end-face record")}
        first = ln["first"]
        per = {first: ef["first"], ("E" if first == "S" else "S"): ef["other"]}
        got = {e_: {"lit": bool(per[e_]["lit"]), "band_m": float(per[e_]["band_m"])} for e_ in ends}
        return {"band_m": max(v["band_m"] for v in got.values()), "ends": got, "sigma_r_m": ef["sigma_r_m"]}

    def _pitch_choice(self, mounts: list) -> dict:
        """The view's pitch along the seam per leg (exec-pitch 2026-11-04, exec-legpitch 2026-11-04; module docstring 'the pitch').
        The rule of one view, applied to the ends it must observe (status(p, ends)): a pitch is admitted when, for a tool yaw the D2
        row admits, its capture view keeps the end rows of those ends (_capture_view: each observed) with a positive smallest margin
        of the sensor, clearance and D2 rows at its chosen standoff; among the admitted the smallest end-face / top confounding along
        the seam (_confounding, exec-pitchconf), the largest smallest margin (the standoff's own principle - the robustness radius)
        the tie-break; the job's pitch is the grid's origin and one admitted candidate like any other (exec-pitchconf2: no
        precedence), over the view domain (|pitch| +
        |incidence tilt| < 90: the optical axis faces the plate) on a grid at the sensor fan's half-angle, every local maximum refined
        by step halving to the platform's orientation tolerance (equal: the closer to the job's); none keeps them: the job's,
        recorded (an observation row, not a safety row).
        Each leg crosses BOTH ends, so each leg's view must keep both ends' end rows (exec-overscan 2026-11-04: an end seen in one
        travel direction only leaves the common residual time weakly identified - the fair end series R131, floated 3G). The rule
        with both ends: the pitch that keeps both (grid + refinement above) -
        ONE pitch for the whole back-and-forth (one tool pose for both legs). Only when no pitch in the view domain keeps both ends
        is each leg responsible for one end (recorded explicitly: each_leg_both_ends False, what each leg's view sees of the other
        end): per end S / E the rule above with that end alone; the two choices equal: one pitch (that value), else per_end {S:
        pitch, E: pitch} - the leg from an end at that end's pitch (leg 1 = the first end's, leg 2 = the other's; both legs still
        span both ends), an attitude change at the far end between them. -> record; self.job takes the single pitch (unchanged
        when per-leg: every leg line names its own)."""
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        t0 = time.monotonic()
        job0 = self.job
        p0, tau = float(job0.pitch_deg), float(job0.incidence_tilt_deg)
        psi = float(job0.incidence_across_deg)
        res = float(self.policy.goal_tol_deg)
        lim = 90.0 - abs(tau)
        near, far = self._sensor_window()
        z_mid = 0.5 * (near + far)
        step0 = math.degrees(math.atan(0.5 * float(SM.fov_x_mm(z_mid * 1e3)) * 1e-3 / z_mid))
        memo: dict = {}

        def status(p_, ends, complete=True):
            k_ = (round(float(p_), 9), tuple(ends), bool(complete))
            if k_ in memo:
                return memo[k_]
            self._check_stop("during the pitch choice")
            out = (False, -math.inf, {"pitch_deg": float(p_), "ends": list(ends),
                                      "why": "outside the view domain (|pitch| + |incidence tilt| >= 90)"})
            if abs(p_) < lim:
                rows = []
                for mount in mounts:
                    for yaw in (1, -1):
                        r_ = {"mounting": mount[0], "tool_yaw_along_SE": yaw}
                        try:
                            d2 = self._d2_margin(mount[2], self._line("S->E", yaw, psi, mount[2], 1.0, pitch=float(p_)))
                            r_["d2_margin_m"] = d2
                            if not d2 > 0.0:
                                rows.append(dict(r_, met=False, why="the D2 row refuses this tool orientation"))
                                continue
                            cv = self._capture_view(mount, "S->E", yaw, psi, 1.0, pitch=float(p_), ends=ends)
                        except (JobError, ValueError) as e:
                            rows.append(dict(r_, met=False, why=str(e)[:200]))
                            continue
                        er = cv["record"]["end_rows"]
                        m_ = float(cv["margin_m"]) if cv.get("margin_m") is not None else -math.inf
                        full = er.get("complete") is not False
                        conf = {"band_m": None, "why": "no capture standoff"}
                        if cv["chosen_m"] is not None:
                            try:
                                conf = self._confounding(cv["line_at"](cv["chosen_m"]), ends)
                            except (JobError, ValueError) as e:
                                conf = {"band_m": None, "why": str(e)[:200]}
                        rows.append(dict(r_, met=bool(er["met"]) and (full or not complete) and cv["chosen_m"] is not None
                                         and min(m_, d2) > 0.0, margin_m=min(m_, d2), end_image_complete=full,
                                         standoff_m=cv["chosen_m"], admissible_m=cv["record"]["admissible_m"],
                                         ends={k: v.get("observed_by") for k, v in er["ends"].items()}, confounding=conf))
                ok_ = [r_ for r_ in rows if r_.get("met")]
                # the order of the admitted rows (exec-pitchconf): the smaller end-face / top confounding first, the larger margin
                # as the tie-break (an underivable confounding: -inf, i.e. margin only)
                best = max((_conf_key(r_) for r_ in ok_), default=(-math.inf, -math.inf))
                out = (bool(ok_), best, {"pitch_deg": float(p_), "ends": list(ends), "rows": rows,
                                         "complete_images_required": bool(complete),
                                         "confounding_m": None if not ok_ or best[0] == -math.inf else -best[0]})
            memo[k_] = out
            return out

        def choose(ends, complete=True):
            """The rule for the ends `ends`: (pitch, record). complete: the end images complete (end_image_span) - else observed only."""
            st = lambda p_, e_: status(p_, e_, complete)                                                   # noqa: E731
            r_ = {"ends": list(ends), "chosen_deg": p0, "complete_images": bool(complete)}
            # exec-pitchconf2 2026-11-04: the job's pitch is one input of the same order (the grid's origin), not an override - a
            # fixed requested pitch is a data-fitted constant (user rule); it wins only by being the smallest confounding / margin
            r_["requested"] = st(p0, ends)[2]
            n_ = int(math.ceil((lim + abs(p0)) / step0))
            grid = sorted(p_ for p_ in {p0 + i * step0 for i in range(-n_, n_ + 1)} if abs(p_) < lim)
            val = [(st(p_, ends)[0], st(p_, ends)[1]) for p_ in grid]
            best = None
            for i, p_ in enumerate(grid):
                if not val[i][0] or any(val[j] > val[i] for j in (i - 1, i + 1) if 0 <= j < len(grid)):
                    continue
                x, fx, step = p_, val[i], 0.5 * step0
                while step >= res:
                    cand = [(st(q_, ends)[0], st(q_, ends)[1], q_) for q_ in (x - step, x + step) if abs(q_) < lim]
                    up = max(cand, default=None)
                    if up is not None and (up[0], up[1]) > fx:
                        x, fx = up[2], (up[0], up[1])
                    else:
                        step *= 0.5
                if best is None or fx > best[0] or (fx == best[0] and abs(x - p0) < abs(best[1] - p0)):
                    best = (fx, x)
            if best is None:
                r_["why"] = "no pitch in the view domain keeps the end rows for a tool yaw the D2 row admits: the job's pitch"
                r_["how"] = r_["why"]
                return p0, r_
            r_["chosen_deg"] = best[1]
            r_["chosen"] = st(best[1], ends)[2]
            cf = r_["chosen"].get("confounding_m")
            r_["how"] = (f"among the pitches that keep the end rows with a positive margin (the job's {p0:+.1f} deg one of them "
                         f"{'- admitted' if r_['requested'].get('confounding_m') is not None else '- not admitted'}), the "
                         "smallest end-face / top confounding along the seam"
                         + (f" ({cf * 1e3:.3f} mm, 1 sd)" if cf is not None else " (not derivable: the largest smallest margin)")
                         + ", the larger margin as the tie-break")
            # what the margin-only order would have chosen (exec-overscan's rule), recorded for comparison
            mg = [(st(q_, ends)[2], q_) for q_ in grid if st(q_, ends)[0]]
            if mg:
                top = max(mg, key=lambda t_: max(r__["margin_m"] for r__ in t_[0]["rows"] if r__.get("met")))
                r_["largest_margin_grid_deg"] = top[1]
                r_["largest_margin_grid_confounding_m"] = top[0].get("confounding_m")
            return best[1], r_
        rec = {"requested_deg": p0, "chosen_deg": p0, "per_end": None, "grid_step_deg": step0, "resolution_deg": res,
               "rule": "each leg crosses both ends: among the pitches whose view keeps both ends' end rows with a positive smallest "
                       "margin of the sensor, clearance and D2 rows at its chosen standoff (a tool yaw the D2 row admits; the job's "
                       "pitch one input of the same order, no precedence - exec-pitchconf2), the "
                       "smallest end-face / top confounding along the seam among the pitches that keep both, the larger smallest "
                       "margin as the tie-break (exec-overscan, exec-pitchconf): one pitch for the whole "
                       "back-and-forth; only when no pitch keeps both, per seam end the same rule with that end alone ("
                       "the smallest confounding, then the largest smallest margin, among the pitches that do - grid at the fan half-angle over |pitch| + |incidence "
                       "tilt| < 90, local maxima refined to the platform's orientation tolerance; none: the job's) - equal: one pitch, "
                       "else each leg at its own end's pitch (leg 1 the first end's, leg 2 the other's)"}
        sb = status(p0, ("E", "S"))
        rec["requested"] = sb[2]
        both = choose(("E", "S"))
        if "chosen" in both[1]:
            # exec-overscan 2026-11-04: each leg crosses BOTH ends, so each leg's view must keep both ends' end rows - a pitch that
            # does is ONE pitch for both legs (one tool pose: the two legs see each end alike, from opposite travel directions)
            rec["both"] = both[1]
            rec["chosen_deg"] = both[0]
            rec["each_leg_both_ends"] = True
            rec["how"] = (f"one pitch "
                          f"{both[0]:+.2f} deg for both legs (the smallest end-face / top confounding along the seam among the "
                          "pitches that keep both, the larger margin as the tie-break)")
        else:
            rec["both"] = both[1]
            rec["each_leg_both_ends"] = False
            got = {}
            for e_ in ("S", "E"):
                g_ = choose((e_,))
                if "why" in g_[1]:
                    # no view gives this end a complete image: capture what can be - a view that observes it (recorded)
                    g2 = choose((e_,), complete=False)
                    g2[1]["complete_why"] = g_[1]["why"]
                    g_ = g2 if "why" not in g2[1] else g_
                got[e_] = g_
            rec["ends"] = {e_: r_ for e_, (_p, r_) in got.items()}
            pS, pE = got["S"][0], got["E"][0]
            if pS == pE:
                rec["chosen_deg"] = pS
                rec["how"] = (f"each end's own choice is the same pitch {pS:+.2f} deg: one pitch" if pS != p0 else
                              "neither the job's nor any pitch keeps both ends; each end's own choice is the job's")
            else:
                rec["chosen_deg"] = None
                rec["per_end"] = {"S": pS, "E": pE}
                rec["how"] = (f"no pitch in the view domain keeps both ends' end rows (a tool yaw the D2 row admits, a positive "
                              f"margin): per leg - the leg from S at {pS:+.2f} deg ({got['S'][1]['how']}), the leg from E at "
                              f"{pE:+.2f} deg ({got['E'][1]['how']}); each end is then observed in ONE leg's view only (one travel "
                              "direction) - recorded, the capture still runs")
            # what each leg's own view sees of the OTHER end (an observation record, not a choice)
            rec["other_end"] = {e_: {"pitch_deg": p_, "observed": bool(status(p_, ("E" if e_ == "S" else "S",))[0])}
                                for e_, p_ in (("S", pS), ("E", pE))}
        rec["per_leg_or_static_end_view"] = PER_LEG_CONFOUNDING_WHY
        rec["n_evaluations"] = len(memo)
        rec["compute_s"] = time.monotonic() - t0
        if rec["chosen_deg"] is not None and rec["chosen_deg"] != p0:
            self.job = dataclasses.replace(job0, pitch_deg=float(rec["chosen_deg"]))
        self._end_pitch = None if rec["per_end"] is None else dict(rec["per_end"])
        return rec

    def _leg_pitches(self, direction: str) -> Optional[tuple]:
        """(leg 1 pitch, leg 2 pitch) [deg] of a candidate whose legs have their own views (_pitch_choice per_end): leg 1 from the
        first end at that end's pitch, leg 2 back from the other end at the other's. None = one pitch (self.job's) for both legs."""
        ep = getattr(self, "_end_pitch", None)
        if not ep or self.requested_acquisition is not None:
            return None
        first = "S" if direction == "S->E" else "E"
        other = "E" if first == "S" else "S"
        return float(ep[first]), float(ep[other])

    def _arm_standoff(self, mount, direction, sign, psi_deg, frac, tilt, cv, res, q_now, T_now, tag) -> tuple:
        """The arm configuration's rows in the standoff choice (module docstring 'the standoff'): the arm configuration with the
        largest arm margin at the chosen standoff (scan_l0.capture_standoff.ArmRows: joint limits beyond the platform's tolerance,
        the cable_twist row, as tool displacement) - among the admitted ones, else among all IK solutions - is followed along the
        line; when its arm margin is below the scene / sensor margin there (or nothing is admitted) the configurations at the
        retreat pose and both ends are continued along the standoff (the same tracking) and the standoff of the largest smallest
        margin of every row is checked again with the same admission (_check_option_line with that configuration: the platform's
        follow, rows, joint margin and MoveIt scene check). The first result is kept when the new one admits nothing. Platforms
        without the chain / step rules / follow_from: unchanged."""
        row, cands, cx = res
        if not cands or cv["record"].get("fixed_by_operator"):
            return res
        ch_fn, mj = getattr(self.rs, "chain", None), getattr(self.rs, "mj", None)
        if not callable(ch_fn) or mj is None or self.policy.joint_margin_rad is None or not callable(getattr(self.rs, "follow_from", None)):
            return res
        from . import capture_standoff as CS
        from scan_core.trajectory import LineTrackError, track_straight_line
        t0 = time.monotonic()
        chain = ch_fn()
        rows_fn = getattr(self.rs, "tool_pose_rows", None)
        arm = CS.ArmRows(chain, rows_fn() if callable(rows_fn) else None, self._tool_points_flange(),
                         joint_tol_rad=float(self.policy.joint_margin_rad), step_m=float(mj.cartesian_step_m),
                         max_joint_step_rad=float(mj.max_joint_step_rad))
        names = list(chain.joint_names)
        s0 = float(cv["chosen_m"])
        ln0 = cv["line_at"](s0)

        def q_of(c):
            nm = list(c.get("names") or names)
            q = np.asarray(c["q"], dtype=float)
            return q if nm == names else np.array([q[nm.index(n_)] for n_ in names])
        pool = [c for c in cands if c.get("ok")] or list(cands)
        qn_ = None
        if q_now is not None:
            qn_ = (np.array([float(q_now[n_]) for n_ in names]) if isinstance(q_now, dict) else np.asarray(q_now, dtype=float))

        def rank(c):
            # at the retreat pose: the largest arm margin; an equal margin (2 pi twins: the same link poses, the same binding row)
            # -> the least joint motion from the current joints (KIRO 2026-11-05: a twin 373 deg away on the elbow was continued and
            # its approach crossed the other elbow branch; the IK order must not decide)
            m_ = round(float(arm.margin(q_of(c)[None, :])["margin_m"]), 9)
            return (m_, -float(np.sum(np.abs(q_of(c) - qn_))) if qn_ is not None and qn_.shape == q_of(c).shape else 0.0)
        c_best = max(pool, key=rank)
        tr0 = arm.follow(q_of(c_best), ln0["T_from"], ln0["T_to"])
        m_best = arm.margin(tr0["Q"]) if tr0["ok"] else {"margin_m": -math.inf, "row": tr0.get("reason")}
        best_m = float(m_best["margin_m"])
        geo0 = float(cv["margin_m"]) if cv.get("margin_m") is not None else math.inf
        admitted = any(c.get("ok") for c in cands)
        rec = {"rule": "the arm configuration's rows (joint limits beyond the platform's tolerance, cable_twist) as tool displacement "
                       "(each joint's lever) in the standoff choice when they bind",
               "at_chosen": {"standoff_m": s0, "arm_margin_m": best_m, "row": m_best.get("row"), "joint": m_best.get("joint"),
                             "scene_sensor_margin_m": geo0, "n_configurations": len(pool), "admitted": admitted}}
        row.setdefault("capture_standoff", {})["arm"] = rec
        if (admitted and best_m >= geo0) or not tr0["ok"]:
            rec["result"] = ("the arm rows do not bind at the chosen standoff" if tr0["ok"] else
                             "the best configuration does not follow the line (nothing to continue)")
            self._cv_compute_s = getattr(self, "_cv_compute_s", 0.0) + (time.monotonic() - t0)
            return res
        Q0 = np.asarray(tr0["Q"], dtype=float)
        seg = list(tr0.get("seg") or [])
        i_from = max([k_ + 1 for k_, sg in enumerate(seg) if sg == 0] or [0])
        known = {s0: {"T_pre": Q0[0], "T_from": Q0[i_from], "T_to": Q0[-1]}}

        def arm_m(s_):
            s_ = float(s_)
            try:
                ln_ = cv["line_at"](s_)
                if s_ not in known:
                    sn = min(known, key=lambda x: abs(x - s_))
                    lnn = cv["line_at"](sn)
                    got = {}
                    for k_ in ("T_pre", "T_from", "T_to"):
                        Qd, _f = track_straight_line(arm.fk, known[sn][k_], lnn[k_], ln_[k_], arm.step, lower=arm.lo, upper=arm.hi,
                                                     max_joint_step_rad=arm.jstep, names=names)
                        got[k_] = Qd[-1]
                    known[s_] = got
                return float(arm.margin(np.stack([known[s_][k_] for k_ in ("T_pre", "T_from", "T_to")]))["margin_m"])
            except (LineTrackError, JobError, ValueError):
                return -math.inf
        ch = CS.choose_standoff(cv["si"], [cv["clear_m"], arm_m], tol_m=float(self.policy.goal_tol_m))
        s1 = ch["chosen_m"]
        rec.update(chosen_m=s1, margin_m=ch["margin_m"], evaluations=ch["evaluations"],
                   continuation="the configurations at the retreat pose and both ends tracked along the standoff (arm margins at "
                                "those poses; the admission follows the whole line)")
        if s1 is None or abs(s1 - s0) <= float(self.policy.goal_tol_m) or not math.isfinite(float(ch["margin_m"])) \
                or s1 not in known:
            rec["result"] = "kept the chosen standoff (the arm rows give no better one)"
            self._cv_compute_s = getattr(self, "_cv_compute_s", 0.0) + (time.monotonic() - t0)
            return res
        ln1 = cv["line_at"](s1)
        row1 = {k_: v_ for k_, v_ in row.items() if k_ in ("key", "first_end", "progression_sign", "mounting", "configurations",
                                                           "incidence_across_deg", "incidence_tilt_deg")}
        row1["capture_standoff"] = dict(cv["record"], chosen_m=s1, arm=rec,
                                        how="the largest smallest margin of the sensor, clearance AND arm rows (golden-section)")
        row1["capture_standoff"]["margins_m"] = {"sensor": CS.sensor_margin(cv["si"], s1), "clearance": cv["clear_m"](s1),
                                                 "arm": arm_m(s1)}
        res1 = self._check_option_line(mount, row1, ln1, q_now, T_now, direction=direction, sign=sign, psi_deg=psi_deg,
                                       configurations=[known[s1]["T_pre"]])
        self._cv_compute_s = getattr(self, "_cv_compute_s", 0.0) + (time.monotonic() - t0)
        if any(c.get("ok") for c in res1[1]):
            rec["result"] = f"re-planned at {s1 * 1e3:.1f} mm (admitted)"
            return res1
        rec["result"] = (f"{s1 * 1e3:.1f} mm admits no arm configuration either (" + "; ".join((res1[0].get("fails") or
                         [res1[0].get("error", "")])[:2]) + ") - kept the first")
        return res

    def _line(self, direction: str, sign: int, psi_deg: float, calib_m, frac: float = 1.0, *, tilt=None, standoff=None,
              pitch=None) -> dict:
        """The line of one candidate (module docstring 'the line'): the option job, pass_overscan with the world's support (the job's
        table rule) - the hit from u_end + lead + ramp before the first end to u_end + lead + ramp beyond the other as far as the
        support allows (u_end = frac x the design length the rough points do not span on that side: where that plate end can be) -,
        the retreat pose off the first end along the plate normal, each end's coverage (beyond the taught point, and the data at
        cruise speed beyond the farthest place the plate end can be: scanned - ramp - u_end; negative = not covered). ValueError with
        the reason (no seam left in the line, a job / line error)."""
        v, a = self.v_scan, self.accel
        ramp = v * v / (2.0 * a)
        n = unit(np.asarray(self.job.normal_unit, dtype=float))
        job = self._option_job(direction, sign, psi_deg, tilt=tilt, standoff=standoff, pitch=pitch, calib=calib_m)
        first = "S" if direction == "S->E" else "E"
        other = "E" if first == "S" else "S"
        u = self._unspanned()
        f = float(frac)
        img = self._end_image_span(job, calib_m)
        lead_in, lead_out = self._leads(img)
        ov = pass_overscan(job, calib_m, 0.0, overscan_first_m=f * u[first] + lead_in + ramp,
                           overscan_last_m=f * u[other] + lead_out + ramp)
        L = float(ov["L_m"])
        got_a, got_b = float(ov["overscan_first_m"]), float(ov["overscan_last_m"])
        req = img.get("required_m")
        cov = {first: {"planned_beyond_m": float(ov["planned_first_m"]), "scanned_beyond_m": got_a,
                       "cut_by": (ov.get("floor_source") or {}).get("first"), "unspanned_design_m": u[first],
                       "plate_end_allowance_m": f * u[first], "data_beyond_farthest_end_m": got_a - ramp - u[first],
                       "lead_m": lead_in},
               other: {"planned_beyond_m": float(ov["planned_last_m"]), "scanned_beyond_m": got_b,
                       "cut_by": (ov.get("floor_source") or {}).get("last"), "unspanned_design_m": u[other],
                       "plate_end_allowance_m": f * u[other], "data_beyond_farthest_end_m": got_b - ramp - u[other],
                       "lead_m": lead_out}}
        for c_ in cov.values():               # the end image's data span (end_image_span): complete when the data at cruise reach it
            c_["end_image_required_m"] = req
            c_["end_image_complete"] = None if req is None else bool(c_["data_beyond_farthest_end_m"] >= float(req) - 1e-9)
        if not (float(ov["s_to"]) > float(ov["s_from"]) and got_a > -L and got_b > -L):
            raise ValueError(f"the support leaves no seam in the line (the laser hit would span {-got_a * 1e3:+.0f} .. "
                             f"{(L + got_b) * 1e3:+.0f} mm along {first}->{other} of {L * 1e3:.0f} mm: a tool point would go below the "
                             f"support + the limit L {float(self.job.safe_clearance_m) * 1e3:.0f} mm)")
        T_from, T_to = np.asarray(ov["T_from"], dtype=float), np.asarray(ov["T_to"], dtype=float)
        T_pre = T_from.copy()
        T_pre[:3, 3] += n * float(self.job.safe_clearance_m)
        return {"job": job, "ov": ov, "T_pre": T_pre, "T_from": T_from, "T_to": T_to, "first": first, "coverage": cov, "ramp_m": ramp,
                "frac": f, "end_image": img}

    def _end_image_span(self, job: ScanJob, calib_m) -> dict:
        """The data span one leg of this line job needs beyond a seam end for a complete end-edge image (scan_l0.end_image_span: r5's
        finite-sheet end window at this view + the yawed stripe's along-seam extent on the plate tops + one frame spacing). Cached
        per view; {required_m: None, why} when it cannot be derived (the job's lead is then used as given)."""
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        from . import end_image_span as EIS
        key = (id(calib_m), tuple(np.round(np.asarray(job.start, dtype=float), 12)), tuple(np.round(np.asarray(job.end, dtype=float), 12)),
               int(job.progression_sign), round(float(job.incidence_across_deg), 9), round(float(job.pitch_deg), 9),
               round(float(job.incidence_tilt_deg), 9), round(float(job.standoff_m), 12), round(float(job.stripe_yaw_deg), 12),
               round(float(job.speed_mps), 12), float(job.profile_fps), str(job.vertical_direction))
        cache = self.__dict__.setdefault("_end_image_cache", {})
        if key not in cache:
            if "_sheet_bound" not in self.__dict__:
                self._sheet_bound = EIS.sheet_class_bound()
            if "_range_sd" not in self.__dict__:
                self._range_sd = EIS.range_quantum(SM.name)
            try:
                cache[key] = EIS.required_span(job, calib_m, spec=self.spec, speed_mps=float(job.speed_mps), fps=float(job.profile_fps),
                                               fov_slope=float(SM.fov_slope), fov_intercept_m=float(SM.fov_intercept) * 1e-3,
                                               window_m=self._sensor_window(), n_columns=int(SM.n_columns), bound=self._sheet_bound,
                                               range_sd=self._range_sd)
            except (JobError, ValueError) as e:
                cache[key] = {"rule": EIS.RULE, "required_m": None, "why": str(e)[:200]}
        return cache[key]

    def _leads(self, img: dict) -> tuple:
        """(lead before the first end, lead beyond the other) [m]: the job's data span (lead_in_m / lead_out_m) or the end image's
        derived one when that is longer (_end_image_span; never shorter than the job's)."""
        req = img.get("required_m") if img else None
        li, lo = float(self.job.lead_in_m), float(self.job.lead_out_m)
        if req is None:
            return li, lo
        return max(li, float(req)), max(lo, float(req))

    def _rows_prescreen(self, calib_m, poses, what: str) -> Optional[str]:
        """The robot model's tool-pose rows at the line's flange poses (configuration independent: a violated row refuses every arm
        configuration - no IK is asked for). None = they hold."""
        return admit_reach_candidates(self.rs, calib_m, [], poses, contexts=("scan", "transit"), what=what)

    def _arm_filter(self, cands: list, keys, mid: str) -> None:
        """In place: the arm configurations of another sensor mounting than the line's, and (an operator's configuration) the others."""
        for c in cands:
            if self.optical_owner is not None:
                witness=c.get('configuration_ownership')
                if (not isinstance(witness,dict) or not witness.get('ok')
                        or witness.get('choice_id')!=self.optical_owner.choice_id
                        or witness.get('binding_id')!=self.optical_owner.binding_id):
                    c['ok'],c['reason']=False,'actual followed path lacks its exact canonical optical source owner'
                continue
            k_ = self._configuration_key(c)
            if c.get("ok") and k_ not in keys:
                c["ok"], c["reason"] = False, f"sensor mounting: arm configuration {k_} has another mounting than this line's '{mid}'"
        if self.arm_configuration is not None:
            for c in cands:
                if self.optical_owner is not None:
                    # Operator wrist choice is a separate experiment variable;
                    # it never replaces/projects the FULL canonical E owner.
                    from .arm_configuration import canonical_configuration
                    fam=wrist_family(canonical_configuration(self.rs.chain(),c['q'],joint_names=c['names']))
                    if c.get('ok') and fam!=self.arm_configuration:
                        c['ok'],c['reason']=False,'canonical wrist does not match the separate requested operator wrist option'
                    continue
                k_ = self._configuration_key(c)
                if c.get("ok") and (k_ is None or wrist_family(k_) != self.arm_configuration):
                    c["ok"], c["reason"] = False, f"arm configuration {k_}: not of the requested wrist family {self.arm_configuration}"

        # KIRO local patch: the approach already refuses another reference
        # branch. Apply that same admission rule before candidate ranking too,
        # so a lower-cost forbidden branch cannot hide an admissible view.
        from .reference_branch_filter import filter_reference_branch
        filter_reference_branch(self.rs, cands)

    def _margin_filter(self, cands: list) -> None:
        """In place: an arm configuration that comes closer to a joint limit than the platform's joint tolerance anywhere on the
        back-and-forth (the follow record's least margin: retreat pose -> first end -> other end -> first end) is not admitted (module
        docstring 'the candidates'; the reason names the joint)."""
        tol = float(self.policy.joint_margin_rad)
        for c in cands:
            m = c.get("limit_margin_rad")
            if not c.get("ok") or m is None or float(m) >= tol:
                continue
            names = list(c.get("names") or [])
            j = c.get("limit_margin_joint")
            nm = names[int(j)] if (j is not None and 0 <= int(j) < len(names)) else "a joint"
            c["ok"], c["reason"] = False, (f"joint-limit margin: {nm} {math.degrees(float(m)):.2f} deg from its limit on the back-and-forth "
                                           f"< the platform's joint tolerance {math.degrees(tol):.2f} deg (moveit_jtc.tracking_error_max_rad)")

    def _scene_filter(self, cands: list, follow: list, key: str, *, move_names=None, speeds=None) -> None:
        """In place: an arm configuration whose straight moves after the joint-space approach (descend, leg 1, leg 2, retreat - the
        follow poses from the retreat pose) are not admitted by MoveIt in the planning scene is not admitted (platform
        check_cartesian_from: the same commanded dense line, step and state-validity collision check as the D4 check of each move before it
        is sent - exec-sbfviews 2026-11-02: the follow above is kinematic (IK continuity, limits, rows), the IK at the retreat pose is
        collision-checked, but nothing checked the straight moves against the scene before the run: the floated 3G capture's
        bf_descend ran the EOAT into the support cube (eoat_base_link - hongik/cell/support_cube at 45 % of the descent) and was
        refused only at execution, after the approach had moved). The reason names the contacts; a candidate without a following
        configuration is not one (the ranking, the pruning gate and the incidence search see it as such). Platforms without the
        check (the unit-test fakes): unchanged (D4 still checks every move before it is sent).
        exec-viewfix 2026-11-02: an armed platform with check_straight_moves_from runs THE execution check itself (D4: check_linear's
        _build_plan per move - the per-move MoveIt straight line and fraction, the dense IK of the same line against move_group's
        points (the IK branch), the rows, the end FK, the retiming) at each move's speed, each move starting at the joints the
        previous one ends at: the H-beam BF_1 capture plan had admitted (one multi-waypoint fraction, no branch comparison) the line
        whose leg 1 D4 then refused (fraction 0.16; IK branch departure 5.1 rad). A planned capture is then executable by the same
        check or refused here with the D4 reason; the multi-waypoint check stays for platforms without it."""
        d4 = getattr(self.rs, "check_straight_moves_from", None)
        chk = getattr(self.rs, "check_cartesian_from", None)
        if not callable(d4) and not callable(chk):
            return
        speeds = list(speeds or [self.v_pos, self.v_scan, self.v_scan, self.v_pos])
        mnames = list(move_names or ["bf_descend", "leg 1", "leg 2", "bf_retreat"])
        moves = [(T_, float(v_), float(self.accel), n_) for T_, v_, n_ in zip(follow, speeds, mnames)]
        lock = _SCENE_CHECK_LOCK
        for c in cands:
            if not c.get("ok"):
                continue
            names = list(c.get("names") or [])
            q = np.asarray(c["q"], dtype=float)
            qa = dict(zip(names, q.tolist())) if names else q
            r = None
            if callable(d4) and len(follow) == len(moves):
                pre = getattr(self.rs, "prefetch_straight_moves_from", None)
                if callable(pre):
                    # exec-ppdrfast6, speed only: the tracks of these moves computed in a process-pool child before this candidate
                    # takes the scene-check turn (the candidates' tracks side by side, outside the interpreter lock); the check
                    # below reads them from the backend's track memo - the same check
                    pre(qa, moves)
                with lock:
                    r = d4(qa, moves, timeout_s=self.motion_timeout_s)
                if r is not None:
                    c["d4_check"] = {"ok": bool(r.get("ok")), "move": r.get("move"), "reason": r.get("reason"),
                                     "plans": _jsonable(r.get("plans") or [])}
                    if not r.get("ok"):
                        c["ok"], c["reason"] = False, (f"the execution check (D4) at plan time: move '{r.get('move')}' refused: "
                                                       f"{r.get('reason')}")
                    continue
            if not callable(chk):
                continue
            with lock:
                r = chk(qa, follow)
            if not (r or {}).get("ok"):
                r = r or {}
                f_ = r.get("fraction")
                c["ok"], c["reason"] = False, (f"MoveIt scene at plan time: {r.get('contacts') or 'no contact named'} ("
                                               + (f"fraction {float(f_):.3f} of " if f_ is not None else "")
                                               + "the straight moves " + " -> ".join(mnames) + ", the D4 check: "
                                               f"{r.get('reason') or 'refused'})")
                c["scene_check"] = {k: (r or {}).get(k) for k in ("fraction", "contacts", "reason")}

    def _option(self, mount: tuple, direction: str, sign: int, psi_deg: float, q_now, T_now, *, tag: str = "", tilt=None) -> tuple:
        """One candidate with its extent (module docstring 'the line'): the plate-end allowance of the whole unspanned design length
        first; when that admits no arm configuration and the taught-point extent (allowance 0) does, the largest allowance that admits
        one by bisection down to the legs' profile spacing (v / fps - the data's own resolution along the seam); neither admits: the
        allowance-0 row (the candidate fails without any extension). -> (row, candidates, context or None); row['extent']."""
        u = self._unspanned()
        umax = max(u.values())
        ok = lambda r_: any(c.get("ok") for c in r_[1])                   # noqa: E731
        tkw = {} if tilt is None else {"tilt": tilt}                     # the job's view: the call without it
        full = self._option_at(mount, direction, sign, psi_deg, q_now, T_now, tag=tag, frac=1.0, **tkw)
        tests = 1
        best, how = full, "the whole unspanned design length"
        if umax > 0.0 and not ok(full):
            zero = self._option_at(mount, direction, sign, psi_deg, q_now, T_now, tag=tag, frac=0.0, **tkw)
            tests += 1
            best, how = zero, "none (even the taught-point extent admits no arm configuration)"
            if ok(zero):
                lo, hi = 0.0, 1.0
                res_ = float(self.v_scan) / float(self.job.profile_fps)
                while (hi - lo) * umax > res_:
                    mid = 0.5 * (lo + hi)
                    r_ = self._option_at(mount, direction, sign, psi_deg, q_now, T_now, tag=tag, frac=mid, **tkw)
                    tests += 1
                    if ok(r_):
                        lo, best = mid, r_
                    else:
                        hi = mid
                how = (f"{lo * 100:.0f} % of the unspanned design length (the whole admits no arm configuration: "
                       f"{'; '.join((full[0].get('fails') or [full[0].get('error', '')])[:2])}; bisected to the profile spacing "
                       f"{res_ * 1e3:.2f} mm)")
        row, cands, cx = best
        row["extent"] = {"unspanned_design_m": u, "allowance": how, "tests": tests,
                         "rule": "beyond each taught point: the design length the rough points do not span (which end is unknown) + "
                                 "the data span (lead) + the speed ramp, as far as the reach, the rows and the support allow"}
        return row, cands, cx

    def _motion_bound(self, spec: tuple, q_now) -> Optional[float]:
        """A lower bound [rad] on the joint motion (rank_reach_candidates: sum |q - q_now|, the platform's dist_rad) of ANY arm
        configuration of the candidate spec (mount, direction, sign, psi_deg): the flange rotation from the current joints (the
        platform's FK at the same q_now) to the candidate's retreat pose. Exact: R(q_now)^T R(q) is the product, joint by joint, of
        rotations by q_k - q_now_k about that joint's axis (each conjugated by the links around it), and the rotation angle of a
        product is at most the sum of the angles (the bi-invariant metric of SO(3)) - so angle(R(q_now), R(q)) <= sum |q_k - q_now_k|
        for every q, the 2 pi turn variants included. The retreat pose's rotation is the line's tool orientation (the view: yaw,
        pitch, incidence), the same at every plate-end allowance; taken at the whole and at no allowance, the smaller. None = no bound
        (no current joints, no FK, no line: the candidate is evaluated as before)."""
        fk = self.rs.fk() if callable(getattr(self.rs, "fk", None)) else None
        ch = self.rs.chain() if callable(getattr(self.rs, "chain", None)) else None
        if fk is None or ch is None or q_now is None:
            return None
        try:
            qc = np.array([float(q_now[n]) for n in ch.joint_names]) if isinstance(q_now, dict) else np.asarray(q_now, dtype=float)
            R0 = np.asarray(fk(qc), dtype=float)[:3, :3]
            m_, d_, s_, p_ = spec[:4]
            out = []
            for frac in (1.0, 0.0):
                lp_ = self._leg_pitches(d_)                       # per-leg views: the retreat pose is leg 1's (its own pitch)
                ln = self._line(d_, s_, p_, m_[2], frac, tilt=self._spec_tilt(spec), pitch=None if lp_ is None else lp_[0])
                out.append(math.radians(rot_angle_deg(R0, np.asarray(ln["T_pre"], dtype=float)[:3, :3])))
        except Exception:  # noqa: BLE001 - no bound (the candidate's own evaluation reports its error)
            return None
        return min(out)

    @staticmethod
    def _spec_tilt(spec) -> Optional[float]:
        """The view's incidence tilt of a spec (mount, direction, sign, psi[, tilt]): None = the job's."""
        return None if len(spec) < 5 or spec[4] is None else float(spec[4])

    @classmethod
    def _spec_tag(cls, spec) -> str:
        """The row key's view tag of an assembly-aware view (a spec with its own tilt): its incidence across and tilt."""
        t = cls._spec_tilt(spec)
        return "" if t is None else f" across {float(spec[3]):+.2f} deg tilt {t:+.2f} deg"

    def _options(self, specs: list, q_now, T_now) -> list:
        """_option of every spec (mount, direction, sign, psi_deg) -> [(row, candidates, context or None)] in spec order.

        Exact pruning (the chosen candidate cannot change): the plan takes the least joint motion over every candidate's following
        arm configurations (rank_reach_candidates). Each spec has a lower bound on its joint motion (_motion_bound: the flange
        rotation from the current joints). In the order of that bound, a spec is evaluated unless an evaluated spec of a smaller
        bound already has a following arm configuration whose joint motion is below it by more than the platform's orientation
        tolerance (policy.goal_tol_deg - an IK answer is far closer to its pose than that): none of the spec's configurations can
        rank first, its row says so (not_evaluated) and it is not IK-solved. A spec without a bound is always evaluated; when no spec
        has a following configuration, every spec is evaluated (the refusal and the incidence search see every row).

        The candidates are independent of each other: on a platform that declares concurrent_reach_candidates (reach_candidates may
        be called from several threads at once) they are evaluated at the same time - the IK of one overlapping the follow of
        another; the IK requests take turns in bound order - and a spec whose pruning is not yet decided is evaluated ahead and its
        result dropped when it is pruned (the evaluated set is that of the sequential order above). Results are merged in spec order
        (the pool, its ranking and every evaluated record as the sequential loop's). An exception of an evaluated spec is raised
        after all have ended, the first in spec order."""
        n = len(specs)
        bounds = [self._motion_bound(sp, q_now) for sp in specs]
        tol = math.radians(float(self.policy.goal_tol_deg))
        gate = _PruneGate(bounds, tol, concurrent=n > 1 and bool(getattr(self.rs, "concurrent_reach_candidates", False)))

        def one(i):
            m_, d_, s_, p_ = specs[i][:4]
            self._tl.gate = (gate, i)
            try:
                gate.wait_pre(i)
                res = self._option(m_, d_, s_, p_, q_now, T_now, tilt=self._spec_tilt(specs[i]),
                                   tag=self._spec_tag(specs[i]))
            except _Pruned:
                res = None
            except BaseException as e:  # noqa: BLE001 - raised after all have ended (the first evaluated one in spec order)
                gate.finish(i, None, error=e)
                raise
            finally:
                self._tl.gate = None
            gate.finish(i, None if res is None else res[1])
            return res
        if gate.concurrent:
            from concurrent.futures import ThreadPoolExecutor, wait
            with ThreadPoolExecutor(max_workers=n, thread_name_prefix="bf_candidate") as ex:
                futs = {i: ex.submit(one, i) for i in gate.order}
                wait(list(futs.values()))
            got = {}
            for i in range(n):
                if gate.pruned(i):
                    continue
                got[i] = futs[i].result()                # raises the first evaluated spec's exception (spec order)
        else:
            got = {}
            for i in gate.order:
                if gate.decide(i) == "skip":
                    gate.finish(i, None, pruned=True)
                    continue
                got[i] = one(i)
        out = []
        for i, sp in enumerate(specs):
            if i in got and got[i] is not None:
                out.append(got[i])
                continue
            m_, d_, s_, p_ = sp[:4]
            mid, keys, _calib_m, _mrec = m_
            pr_ = getattr(self, "_pruned_specs", None)
            if pr_ is not None:                          # not evaluated: _bounded_reuse checks its bound at the new start
                pr_.append(sp)
            row = {"key": f"{d_} {s_:+d}" + (f" [{mid}]" if self._n_mounts > 1 else "") + self._spec_tag(sp),
                   "first_end": "S" if d_ == "S->E" else "E",
                   "progression_sign": s_, "mounting": mid, "configurations": list(keys), "incidence_across_deg": float(p_),
                   "not_evaluated": gate.reason(i)}
            out.append((row, [], None))
        return out

    def _option_at(self, mount: tuple, direction: str, sign: int, psi_deg: float, q_now, T_now, *, tag: str = "",
                   frac: float = 1.0, tilt=None) -> tuple:
        """One candidate (a tool yaw, a first end, an incidence across the seam) at the plate-end allowance frac: the line, the envelope
        of its four moves, the rows, every arm configuration that follows the whole back-and-forth -> (row, candidates, context or None)."""
        mid, keys, calib_m, mrec = mount
        key = f"{direction} {sign:+d}" + (f" [{mid}]" if self._n_mounts > 1 else "") + tag
        first = "S" if direction == "S->E" else "E"
        row = {"key": key, "first_end": first, "progression_sign": sign, "mounting": mid, "configurations": list(keys),
               "incidence_across_deg": float(psi_deg)}
        if tilt is not None:
            row["incidence_tilt_deg"] = float(tilt)
        lp = self._leg_pitches(direction)
        if lp is not None:
            return self._option_at_legs(mount, row, direction, sign, psi_deg, q_now, T_now, frac=frac, tilt=tilt, pitches=lp)
        try:
            cv = self._capture_view(mount, direction, sign, psi_deg, frac, tilt=tilt)
        except (JobError, ValueError) as e:
            return {**row, "error": f"capture standoff: {e}"}, [], None
        row["capture_standoff"] = dict(cv["record"])
        if cv["why"]:
            return {**row, "error": f"capture standoff: {cv['why']}"}, [], None
        try:
            ln = cv["line_at"](cv["chosen_m"])
        except (JobError, ValueError) as e:
            return {**row, "error": f"line: {e}"}, [], None
        res = self._check_option_line(mount,row,ln,q_now,T_now,direction=direction,sign=sign,psi_deg=psi_deg)
        return self._arm_standoff(mount, direction, sign, psi_deg, frac, tilt, cv, res, q_now, T_now, tag)

    def _option_at_legs(self, mount: tuple, row: dict, direction: str, sign: int, psi_deg: float, q_now, T_now, *, frac: float,
                        tilt, pitches: tuple) -> tuple:
        """_option_at of a candidate whose legs have their own views (_pitch_choice per_end; exec-legpitch): leg 1 from the first end
        at that end's pitch, its capture standoff from the rows with that end's end row; leg 2 back from the other end at the other's,
        its standoff from the rows with the other end's row (each _capture_view: the sensor, clearance and end rows of its own view);
        the attitude change at the far end from leg 1's goal to leg 2's start (bf_turn). The whole sequence descend -> leg 1 ->
        bf_turn -> leg 2 -> retreat is admitted by the same checks as one line (_check_option_line: envelope, rows, IK + follow, joint
        margin, the platform's per-move execution check / MoveIt scene). The arm-row standoff continuation (_arm_standoff) is one
        line's and is not applied: each leg keeps its own view's standoff. -> (row, candidates, context or None)."""
        first = "S" if direction == "S->E" else "E"
        other = "E" if first == "S" else "S"
        p1, p2 = pitches
        row["leg_pitch_deg"] = [p1, p2]
        cvs = []
        for k_, (p_, e_) in enumerate(((p1, first), (p2, other)), 1):
            try:
                cvs.append(self._capture_view(mount, direction, sign, psi_deg, frac, tilt=tilt, pitch=p_, ends=(e_,)))
            except (JobError, ValueError) as e:
                return {**row, "error": f"capture standoff (leg {k_}, pitch {p_:+.2f} deg): {e}"}, [], None
        row["capture_standoff"] = dict(cvs[0]["record"])
        row["capture_standoff_leg2"] = dict(cvs[1]["record"])
        for k_, cv in enumerate(cvs, 1):
            if cv["why"]:
                return {**row, "error": f"capture standoff (leg {k_}): {cv['why']}"}, [], None
        try:
            ln1 = cvs[0]["line_at"](cvs[0]["chosen_m"])
            ln2 = cvs[1]["line_at"](cvs[1]["chosen_m"])
        except (JobError, ValueError) as e:
            return {**row, "error": f"line: {e}"}, [], None
        ln = dict(ln1, leg2={k_: ln2.get(k_) for k_ in ("job", "ov", "T_pre", "T_from", "T_to", "coverage", "frac", "end_image")})
        return self._check_option_line(mount, row, ln, q_now, T_now, direction=direction, sign=sign, psi_deg=psi_deg)

    def _line_envelope(self, ln: dict, calib_e) -> tuple:
        """The envelope (D3) of a line's four moves (descend, both legs, retreat) - make_local_move_plan with the job's rules (the
        laser_hit rule on the legs: the optical axis meets the plate plane in front of the sensor inside its window). -> (error text
        or None, {move: the plate-referenced rules' clearances} with a declared plate region)."""
        T_pre, T_from, T_to, first = ln["T_pre"], ln["T_from"], ln["T_to"], ln["first"]
        region = getattr(self, "plate_region", None)
        env_rec: dict = {}
        legs = [(T_pre, T_from, APPROACH_PHASE, "bf_descend"), (T_from, T_to, LEG_PHASE, leg_name(1, first)),
                (T_to, T_from, LEG_PHASE, leg_name(2, first)), (T_from, T_pre, RETREAT_PHASE, "bf_retreat")]
        two = ln.get("leg2")
        if two is not None:                          # per-leg views: leg 1, the attitude change at the far end, leg 2, the retreat
            legs = [(T_pre, T_from, APPROACH_PHASE, "bf_descend"), (T_from, T_to, LEG_PHASE, leg_name(1, first)),
                    (T_to, two["T_to"], LEG_PHASE, TURN_MOVE), (two["T_to"], two["T_from"], LEG_PHASE, leg_name(2, first)),
                    (two["T_from"], two["T_pre"], RETREAT_PHASE, "bf_retreat")]
        for A, B, ph, nm in legs:
            try:
                _pl, st_ = make_local_move_plan(A, B, ph, self.job, calib_e,
                                                specimen_top_z_m=None,
                                                speed_mps=self.v_scan if (ph == LEG_PHASE and nm != TURN_MOVE) else self.v_pos,
                                                accel_mps2=self.accel, name=nm, plate_region=region)
            except (EnvelopeError, JobError, ValueError) as e:
                return f"envelope (D3): {nm}: {e}", env_rec
            if region is not None:                   # the plate-referenced rules' clearances of this move (the declared solids)
                env_rec[nm] = _envelope_clearances(st_)
        return None, env_rec

    def _check_option_line(self,mount,row,ln,q_now,T_now,*,direction,sign,psi_deg,envelope_calib=None,lever_m=None,
                           configurations=None):
        """Shared unchanged envelope/rows/reach/margin admission for either producer. configurations = arm configurations at the
        retreat pose already known (chain order; _arm_standoff's continued branch): followed by the platform's follow_from (the same
        follow, rows on every sample) instead of the IK enumeration - every other admission step unchanged."""
        mid,keys,calib_m,mrec=mount;key=row['key'];first=ln['first']
        lever=(float(np.linalg.norm(np.asarray(calib_m.T_flange_opt,dtype=float)[:3,3]))
               +float((ln.get("job") or self.job).standoff_m) if lever_m is None else float(lever_m))
        T_pre, T_from, T_to = ln["T_pre"], ln["T_from"], ln["T_to"]
        if ln.get("job") is not None:
            row.update(view_along_seam_deg={"pitch": float(ln["job"].pitch_deg), "incidence_tilt": float(ln["job"].incidence_tilt_deg),
                                            "absolute": getattr(ln["job"], "view_toward", None) is not None})
        row.update(tool_rot_from_now_deg=tool_rotation_deg(T_now, T_pre), coverage=ln["coverage"],
                   line_m=float(np.linalg.norm(np.asarray(ln["ov"]["origin_to"]) - np.asarray(ln["ov"]["origin_from"]))),
                   hit_offset_m=float(ln["ov"]["hit_offset_m"]))
        region = getattr(self, "plate_region", None)
        env_err, env_rec = self._line_envelope(ln, self.calib if envelope_calib is None else envelope_calib)
        if env_err is not None:
            return {**row, "error": env_err}, [], None
        if region is not None:
            row["envelope"] = env_rec
        what = f"the back-and-forth {key}"
        two = ln.get("leg2")
        if two is None:
            poses = [T_pre, T_from, T_to]
            follow = [T_from, T_to, T_from, T_pre]
            mnames = ["bf_descend", leg_name(1, first), leg_name(2, first), "bf_retreat"]
            speeds = [self.v_pos, self.v_scan, self.v_scan, self.v_pos]
        else:                                        # per-leg views: leg 1 -> the attitude change -> leg 2 -> the retreat
            poses = [T_pre, T_from, T_to, two["T_to"], two["T_from"], two["T_pre"]]
            follow = [T_from, T_to, two["T_to"], two["T_from"], two["T_pre"]]
            mnames = ["bf_descend", leg_name(1, first), TURN_MOVE, leg_name(2, first), "bf_retreat"]
            speeds = [self.v_pos, self.v_scan, self.v_pos, self.v_scan, self.v_pos]
            row.update(leg2_view_along_seam_deg={"pitch": float(two["job"].pitch_deg),
                                                 "incidence_tilt": float(two["job"].incidence_tilt_deg)},
                       leg2_coverage=two["coverage"], turn_rot_deg=tool_rotation_deg(T_to, two["T_to"]),
                       turn_m=float(np.linalg.norm(np.asarray(two["T_to"])[:3, 3] - np.asarray(T_to)[:3, 3])))
        why_rows = self._rows_prescreen(calib_m, poses, what)
        if why_rows:
            return {**row, "error": f"robot model rows: {why_rows}", "constraint_rows": why_rows}, [], None
        # the whole sequence after the joint-space approach (descend, both legs, retreat): the platform's follow evaluates the robot
        # model's rows on every sample of it - the samples the backend will plan (2026-10-30: one evaluation, no refusal mid-sequence)
        domain={} if self.optical_owner is None else dict(configuration_validator=self.optical_owner)
        g_ = getattr(self._tl, "gate", None)
        if g_ is not None:
            g_[0].before_ik(g_[1])                       # _Pruned when this candidate is pruned; else its turn of the IK requests
            if g_[0].concurrent and _takes(self.rs.reach_candidates, "before_follow", "follow_now"):
                domain["before_follow"] = lambda: g_[0].after_ik(g_[1])
                domain["follow_now"] = lambda: g_[0].decide(g_[1]) == "eval"      # decided: follow during its own IK already
        try:
            if configurations is None:
                cands = self.rs.reach_candidates(T_pre, follow=follow, q_now=q_now, sigma_radius_m=lever,**domain)
            else:
                names_ = list(self.rs.chain().joint_names)
                qn_ = None if q_now is None else (np.array([float(q_now[n_]) for n_ in names_]) if isinstance(q_now, dict)
                                                  else np.asarray(q_now, dtype=float))
                cands = []
                for q_ in configurations:
                    c_ = dict(self.rs.follow_from(np.asarray(q_, dtype=float), follow, sigma_radius_m=lever))
                    c_["dist_rad"] = None if qn_ is None else float(np.sum(np.abs(np.asarray(c_["q"], dtype=float) - qn_)))
                    cands.append(c_)
        finally:
            if g_ is not None:
                g_[0].release(g_[1])
        self._arm_filter(cands, keys, mid)
        admit_reach_candidates(self.rs, calib_m, cands, poses, contexts=("scan", "transit"), what=what)
        self._margin_filter(cands)
        self._scene_filter(cands, follow, key, move_names=mnames, speeds=speeds)
        for c in cands:
            c["key"] = key
        log_ = getattr(self, "_reach_log", None)
        if log_ is not None:                             # every reach candidate (ok or not) of this plan: _bounded_reuse's pool
            log_.extend((key, np.asarray(c["q"], dtype=float).copy(), bool(c.get("ok"))) for c in cands)
        keys_ok = [self._configuration_key(c) for c in cands if c.get("ok")]
        wrists_ok = sorted({"None" if k_ is None else wrist_family(k_) for k_ in keys_ok})      # the admitted wrist families
        row.update(n_ik=len(cands), n_ok=sum(1 for c in cands if c.get("ok")),
                   fails=sorted({str(c.get("reason", ""))[:120] for c in cands if not c.get("ok")}), wrist_configurations_ok=wrists_ok)
        ctx = {"job": ln["job"], "ov": ln["ov"], "T_pre": T_pre, "T_from": T_from, "T_to": T_to, "first": first, "direction": direction,
               "tilt": row.get("incidence_tilt_deg"), "standoff_m": None if ln.get("job") is None else float(ln["job"].standoff_m),
               "sign": sign, "calib": calib_m, "mounting": mrec, "psi": None if psi_deg is None else float(psi_deg), "coverage": ln["coverage"], "frac": ln["frac"],
               "leg2": two, "end_image": ln.get("end_image")}
        return row, cands, ctx

    def _no_ik_witness(self, T_pre, q_now) -> Optional[dict]:
        """Why the platform's collision-aware IK gave no arm configuration at the candidate's retreat pose - a RECORD of the refusal
        (asked only when no candidate has an arm configuration), nothing is decided or admitted by it (exec-hbviews 2026-11-02: the H-beam bottom-flange views reported '0/0 arm configurations follow it
        inside the robot model's limits' while every IK solution of the pose lay in the scene - read as 'unreachable'): the same IK
        without collision avoidance from the platform's own seeds, and the scene contacts of each solution (platform
        config_contacts). None on a platform without ik_solutions / ik_seeds."""
        iks, seeds_of = getattr(self.rs, "ik_solutions", None), getattr(self.rs, "ik_seeds", None)
        if not (callable(iks) and callable(seeds_of)):
            return None
        try:
            sols = iks(np.asarray(T_pre, dtype=float), seeds_of(q_now), avoid_collisions=False, timeout_s=0.1)
        except Exception as e:  # noqa: BLE001 - a record only
            return {"text": f"the IK without collision avoidance could not be asked: {type(e).__name__}: {e}"}
        if not sols:
            return {"n_without_avoidance": 0,
                    "text": "no IK solution at the retreat pose even without collision avoidance: the pose is outside the arm's "
                            "reach or its joint limits"}
        cc = getattr(self.rs, "config_contacts", None)
        if not callable(cc):
            return {"n_without_avoidance": len(sols),
                    "text": f"{len(sols)} IK solution(s) at the retreat pose without collision avoidance, none with it (the platform "
                            "does not name contacts)"}
        from collections import Counter
        pairs, n_free = Counter(), 0
        for q in sols:
            try:
                cs = list(cc(q) or [])
            except Exception:  # noqa: BLE001 - a record only
                cs = []
            n_free += 0 if cs else 1
            for c in cs:
                pairs[f"{c.get('link')} - {c.get('object')}"] += 1
        top = ", ".join(f"{k} ({v}/{len(sols)})" for k, v in pairs.most_common(3))
        return {"n_without_avoidance": len(sols), "n_contact_free": n_free, "contacts": dict(pairs.most_common()),
                "text": (f"the MoveIt scene: {len(sols)} IK solution(s) at the retreat pose without collision avoidance, "
                         f"{len(sols) - n_free} in contact" + (f": {top}" if top else "")
                         + (f"; {n_free} without a named contact" if n_free else ""))}

    def _across_range(self, mount: tuple, yaw: int) -> Optional[tuple]:
        """The incidence across the seam a view admits [deg] at one sensor mounting and ONE tool yaw (yaw = the progression sign along
        the taught S->E) - no fixed laser tilt cap (user 2026-11-02, R41 D4); bounded by the geometry and the sensor's own rows:
          the domain   the composed optical axis faces the plate (a first hit on the intended surface exists): from that mounting's
                       optical axis at that tool yaw, Z0 = a u + b (-n) + c w at psi = 0, cos(tilt(psi)) = b cos psi - c sin psi =
                       r cos(psi + phi0) > 0 (the other tool yaw turns the tool half a turn about the plate normal: a and c change
                       sign), and the nominal composition cos(|pitch| + |tilt|) cos psi > 0 (|psi| < 90: ScanJob.validate)
          the limits   per side the farthest incidence whose view the configuration-independent checks still admit: the sensor
                       rows (_capture_view: a capture standoff with every declared surface in the fan beyond the guard's near limit,
                       the groove within the window's far end, the sight line to the groove opening crossing no declared solid) and
                       the envelope of its line's four moves at that standoff (_line_envelope: the plate plane distances, the
                       support, the laser's hit on the plate inside the window) - walked out from the requested incidence at the
                       sensor fan's half-angle (the grid of the assembly-aware views), the last step bisected to the platform's
                       orientation tolerance; the arm configuration (IK, the robot model's rows) is the search's own test
        -> (lo, hi) (a side those checks admit nothing on keeps the requested incidence: not searched) or None (the view's own
        tilt along the seam leaves no facing domain, or those checks admit no incidence on either side)."""
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        _mid, _keys, calib_m, _mrec = mount
        job = self._option_job("S->E", int(yaw), 0.0)
        fr = sensor_frames(job, calib_m)
        Z0 = (fr.R_base_eoat @ fr.T_flange_eoat[:3, :3].T @ fr.T_flange_opt[:3, :3])[:, 2]
        n, u = fr.n, fr.u
        w = np.cross(n, u)
        b_, c_ = float(Z0 @ (-n)), float(Z0 @ w)
        r = math.hypot(b_, c_)
        along = math.cos(math.radians(min(90.0, abs(float(job.pitch_deg)) + abs(float(job.incidence_tilt_deg)))))
        if not (r > 0.0 and along > 0.0):
            return None
        phi0 = math.degrees(math.atan2(c_, b_))
        d_lo, d_hi = max(-phi0 - 90.0, -90.0), min(-phi0 + 90.0, 90.0)          # open: the axis grazes the plate at the ends
        psi_req = float(self.job.incidence_across_deg)
        res = float(self.policy.goal_tol_deg)
        near, far = self._sensor_window()
        z_mid = 0.5 * (near + far)
        step = math.degrees(math.atan(0.5 * float(SM.fov_x_mm(z_mid * 1e3)) * 1e-3 / z_mid))

        def admits(psi):
            if not (d_lo < psi < d_hi):
                return False
            try:
                cv = self._capture_view(mount, "S->E", int(yaw), float(psi), 1.0, screen=True)
                if cv["chosen_m"] is None:
                    return False
                return self._line_envelope(cv["line_at"](cv["chosen_m"]), calib_m)[0] is None
            except (JobError, ValueError):
                return False

        def side(sgn):
            last, k = None, 1
            while True:
                psi = psi_req + sgn * k * step
                if not (d_lo < psi < d_hi):
                    break
                if admits(psi):
                    last = psi
                elif last is not None:
                    break
                k += 1
            if last is None:
                return psi_req
            lo_, hi_ = last, last + sgn * step                  # admits / does not (or beyond the domain)
            while abs(hi_ - lo_) > res:
                mid_ = 0.5 * (lo_ + hi_)
                lo_, hi_ = (mid_, hi_) if admits(mid_) else (lo_, mid_)
            return lo_
        lo, hi = side(-1), side(1)
        if lo == psi_req and hi == psi_req:
            return None
        return lo, hi

    def _view_score(self, psi_deg: float, tilt=None) -> dict:
        """What the view turned by psi_deg about the taught S->E seam line sees of the design section (scan_core.section_view): the
        optical origin of that view (path_gen.sensor_frames: seam point + d_opt - it does not depend on the tool yaw or the sensor
        mounting) in the section frame of the taught line and the world's plate normal; the design's left plate on +w (left looking
        S->E). The bevel side is never a design input or prior (user 2026-11-03) and the capture is planned before any scan observed
        it: a single bevel counts with the worse of both bevel-side hypotheses (section_view bevel_sign_w None, n_seen_robust)."""
        job = self._option_job("S->E", 1, float(psi_deg), tilt=tilt)
        fr = sensor_frames(job, self.calib)
        S, E = np.asarray(self.job.start, dtype=float), np.asarray(self.job.end, dtype=float)
        wh = origin_in_section(fr.start + np.asarray(fr.d_opt, dtype=float), S, E - S, np.asarray(self.job.normal_unit, dtype=float))
        sc = view_score(self.spec, wh, None)
        return {"incidence_across_deg": float(psi_deg), "origin_wh_mm": [round(wh[0], 3), round(wh[1], 3)], "n_seen": sc["n_seen"],
                "n_seen_robust": sc["n_seen_robust"], "n_joint_faces": sc["n_joint_faces"], "log_seen": sc["log_seen"], "seen_mm": sc["seen_mm"],
                "faces": {k: {"visible": round(v["visible"], 4), "seen_mm": round(v["seen_mm"], 4)} for k, v in sc["faces"].items()},
                "bevel_side": "not observed before the capture (never a design input): the worse of both sides"}

    def _incidence_search(self, mounts: list, psi_req: float, q_now, T_now) -> dict:
        """The planner's incidence across the seam (module docstring 'the incidence'): per sensor mounting and tool yaw, the two limits
        of the range, then bisection from a limit that admits toward the requested incidence to the platform's orientation tolerance.
        A test = the whole back-and-forth of a first end at that incidence (_option: the line, its four moves' envelope, the rows, an
        arm configuration that follows it - exactly what is then planned), the other first end only when the first admits nothing.
        -> {resolution_deg, groups: [{mounting, tool_yaw_along_SE, range_deg, sides: [{limit_deg, admits, reason, boundary_deg}],
        n_tests}], found: [(|change|, psi, mount, yaw)], options {(mounting, direction, sign, psi): (row, cands, ctx)}, n_tests}."""
        res = float(self.policy.goal_tol_deg)
        out = {"resolution_deg": res, "groups": [], "found": [], "options": {}, "n_tests": 0}
        opts = out["options"]

        def option(mount, direction, sign, psi):
            k_ = (mount[0], direction, sign, round(float(psi), 9))
            if k_ not in opts:
                self._check_stop("during the incidence search")
                opts[k_] = self._option(mount, direction, sign, float(psi), q_now, T_now, tag=f" across {float(psi):+.2f} deg")
            return opts[k_]
        for mount in mounts:
            for yaw in (1, -1):
                rng = self._across_range(mount, yaw)
                g = {"mounting": mount[0], "tool_yaw_along_SE": yaw, "range_deg": None if rng is None else [rng[0], rng[1]], "sides": []}
                out["groups"].append(g)
                if rng is None:
                    g["note"] = ("no incidence across the seam: the optical axis does not face the plate at this tool yaw, or the sensor "
                                 "rows (window, fan surfaces, sight line) and the line's envelope admit no view on either side")
                    continue
                memo: dict = {}

                def test(psi):
                    k_ = round(float(psi), 9)
                    if k_ not in memo:
                        why = ""
                        for direction in ("S->E", "E->S"):
                            row, cands, _cx = option(mount, direction, yaw if direction == "S->E" else -yaw, psi)
                            if any(c.get("ok") for c in cands):
                                memo[k_] = (True, f"{row['key']}: {row['n_ok']} arm configuration(s) follow it")
                                break
                            why = why or f"{row['key']}: " + (row.get("error") or "no arm configuration follows it inside the robot "
                                                                f"model's limits ({', '.join(row.get('fails', [])[:2]) or 'no IK solution'})")
                        else:
                            memo[k_] = (False, why)
                        out["n_tests"] += 1
                    return memo[k_]
                for limit in (rng[1], rng[0]):
                    if abs(limit - psi_req) <= res:
                        continue
                    ok, why = test(limit)
                    side = {"limit_deg": float(limit), "admits": bool(ok), "reason": why}
                    g["sides"].append(side)
                    if not ok:
                        continue
                    lo, hi = float(psi_req), float(limit)                 # lo: does not admit (the requested), hi: admits
                    while abs(hi - lo) > res:
                        mid_ = 0.5 * (lo + hi)
                        if test(mid_)[0]:
                            hi = mid_
                        else:
                            lo = mid_
                    side["boundary_deg"] = hi
                    out["found"].append((abs(hi - psi_req), hi, mount, yaw))
                g["n_tests"] = len(memo)
        return out

    # ---- the assembly-aware views (user 2026-11-02 decision B) ------------------------------------------------------------------
    def _d2_margin(self, calib_m, ln) -> float:
        """The robot model's tool-pose rows (D2: the scanner above the TCP along gravity) at the line's poses, contexts scan and transit:
        the smallest margin [m] (configuration independent; +inf without rows on the platform)."""
        fn = getattr(self.rs, "tool_pose_rows", None)
        if not callable(fn):
            return math.inf
        rows = fn()
        F = [np.asarray(ln[k], dtype=float) for k in ("T_pre", "T_from", "T_to")]
        out = math.inf
        for ctx in ("scan", "transit"):
            m, bad = rows.margins(F, ctx)
            if bad:
                return -math.inf
            out = min(out, float(np.min(m)))
        return out

    def _view_merit(self, mount: tuple, yaw: int, psi_deg: float, tilt_deg: float, n_seen_req) -> tuple:
        """The configuration-independent merit of one view (a tool yaw along the taught S->E, the incidence across the seam psi, the
        incidence tilt along it): the largest smallest margin over the standoff of the sensor and clearance rows (_capture_view),
        the D2 row's margin [m] - their minimum; -inf when the view is not a view (ScanJob.validate's domain: the optical axis faces
        the plate: |incidence across| < 90, |pitch| + |incidence tilt| < 90; no fixed laser or incidence tilt cap - user 2026-11-02).
        The groove must be seen: the sight rule of the admissible set (the straight line to the groove opening over the taught span
        crosses no declared solid - the declared 3-D scene, the groove's own walls included). The design section must be seen as
        well as the requested view sees it: a view that sees fewer joint faces of the design section (scan_core.section_view) than
        the requested view is not a view - counted under the worse bevel-side hypothesis (n_seen_req = (n_seen, robust); section_view
        n_seen_robust: the side is not observed before the capture and never a design input, user 2026-11-03) -> (merit, record)."""
        rec = {"incidence_across_deg": float(psi_deg), "incidence_tilt_deg": float(tilt_deg)}
        try:
            sc = self._view_score(psi_deg, tilt_deg)
            rec["n_seen_design_section"] = sc["n_seen"]
            rec["n_seen_design_section_robust"] = sc["n_seen_robust"]
            req_n, req_r = (n_seen_req if isinstance(n_seen_req, tuple) else (int(n_seen_req), int(n_seen_req)))
            if sc["n_seen"] < req_n or sc["n_seen_robust"] < req_r:
                return (-1, -math.inf), dict(rec, why=f"sees {sc['n_seen']} joint faces of the design section ({sc['n_seen_robust']} "
                                                      f"under the worse bevel-side hypothesis) < the requested view's {req_n} "
                                                      f"({req_r})")
            # the cheap configuration-independent check first: the D2 tool-pose row depends on the tool orientation only (two points
            # of the tool along gravity), the same at every standoff - a view it refuses is refused by the rows prescreen of every
            # candidate (no arm configuration), so its capture standoff is not searched
            d2 = self._d2_margin(mount[2], self._line("S->E", int(yaw), psi_deg, mount[2], 1.0, tilt=tilt_deg))
            if not d2 > 0.0:
                return (-1, -math.inf), dict(rec, d2_margin_m=d2, why="the robot model's tool-pose rows (D2: the scanner above the "
                                                                      "TCP along gravity) refuse this view's tool orientation")
            cv = self._capture_view(mount, "S->E", int(yaw), psi_deg, 1.0, tilt=tilt_deg, screen=True)
            if cv["chosen_m"] is None:
                return (-1, -math.inf), dict(rec, why=cv["why"])
        except (JobError, ValueError) as e:
            return (-1, -math.inf), dict(rec, why=str(e)[:200])
        m = float(cv["margin_m"]) if cv.get("margin_m") is not None else -math.inf
        rec.update(standoff_m=cv["chosen_m"], scene_sensor_margin_m=m, d2_margin_m=d2,
                   admissible_m=cv["record"]["admissible_m"], **({"why": cv["why"]} if cv["why"] else {}))
        # the sensor rows are exact; the clearance is a lower bound (the convex tool model) that MoveIt's own check refines: a view
        # with an admissible standoff ranks before one without, then by the smallest margin
        return (1 if cv["record"]["admissible_m"] else 0, min(m, d2)), rec

    def _assembly_views(self, mounts: list) -> dict:
        """The planner's views fitted to the declared assembly (module docstring 'the assembly-aware views', user 2026-11-02 B): per
        sensor mounting and tool yaw the candidate views = the requested view + a grid over (incidence across the seam, incidence tilt
        along it) over the job's view domain (the optical axis faces the plate: |incidence across| < 90 deg; the incidence tilt's range
        |pitch| + |incidence tilt| < 90, open - no fixed laser or incidence tilt cap, user 2026-11-02: the sensor rows of the merit
        bound it) at the sensor fan's half-angle (the sensor model's FOV at the middle of the guarded window: neighbouring views
        overlap by half the fan), each judged by the
        view merit (_view_merit: an admissible standoff first, then the largest smallest margin of the sensor, clearance and D2
        rows; the D2 row - configuration independent, the tool orientation only - first: a view it refuses is not searched); every
        local maximum of the merit over the grid is refined by a pattern search (its 8 neighbours, the step halved down to the
        platform's orientation tolerance) - the cheap checks over the whole domain, the arm-path checks (_plan) only on these views in
        the order of their merit (exec-noincap 2026-11-02). -> {groups: [per mounting and tool yaw], views: [{mounting,
        tool_yaw_along_SE, merit_m, view, specs}] in merit order, specs (all views' specs in that order), n_eval, compute_s}."""
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        t0 = time.monotonic()
        res = float(self.policy.goal_tol_deg)
        psi0, tau0 = float(self.job.incidence_across_deg), float(self.job.incidence_tilt_deg)
        sc0 = self._view_score(psi0)                              # every view sees at least these joint faces (_view_merit),
        n_req = (int(sc0["n_seen"]), int(sc0["n_seen_robust"]))   # under the worse bevel-side hypothesis (the side is not observed)
        # the incidence tilt's domain (geometry, ScanJob.validate): the composed optical axis faces the plate, |pitch| + |tilt| < 90
        # (OPEN - at the end the axis grazes the plate: no first hit); no fixed incidence tilt cap (user 2026-11-02, after the laser
        # tilt cap): the merit's sensor rows (window, fan surfaces, sight line) and the robot rows decide how far the view may turn
        lim_t = 90.0 - abs(float(self.job.pitch_deg))
        near, far = self._sensor_window()
        z_mid = 0.5 * (near + far)
        step0 = math.degrees(math.atan(0.5 * float(SM.fov_x_mm(z_mid * 1e3)) * 1e-3 / z_mid))
        k_p, k_t = int(math.ceil((90.0 + abs(psi0)) / step0)), int(math.ceil(lim_t / step0))
        # the incidence across: every grid view whose optical axis faces the plate (|psi| < 90, open - grazing has no first hit);
        # how far a view may turn is decided by the merit's sensor rows (window, fan surfaces, sight line), not by an angle cap
        ps_ = sorted(p_ for p_ in {psi0 + i * step0 for i in range(-k_p, k_p + 1)} if abs(p_) < 90.0)
        ts_ = sorted(t_ for t_ in {j * step0 for j in range(-k_t, k_t + 1)} if abs(t_) < lim_t)
        grid = [(p_, t_) for p_ in ps_ for t_ in ts_]
        out = {"groups": [], "views": [], "specs": [], "n_eval": 0, "grid_step_deg": step0,
               "rule": f"the requested view + a grid at the fan half-angle {step0:.2f} deg over (incidence across, incidence tilt) "
                       "over the job's view domain (the optical axis faces the plate: |incidence across| < 90, |pitch| + |incidence "
                       "tilt| < 90; no fixed laser or incidence tilt cap), an admissible standoff first, then the largest smallest margin (sensor, clearance, "
                       f"D2 rows; a view the D2 row refuses is not searched further); every local maximum refined by a pattern search to "
                       f"the platform's orientation tolerance {res:g} deg, tried in the order of merit until one admits an arm "
                       "configuration; the "
                       "groove opening in sight (the admissible set's sight rule); every view sees at least as many joint "
                       "faces of the design section as the requested one (scan_core.section_view)"}
        for mount in mounts:
            for yaw in (1, -1):
                memo: dict = {}

                def G(p_, t_):
                    k_ = (round(p_, 9), round(t_, 9))
                    if k_ not in memo:
                        self._check_stop("during the assembly-aware view search")
                        if not (abs(t_) < lim_t and abs(p_) < 90.0):
                            memo[k_] = ((-1, -math.inf), {"incidence_across_deg": p_, "incidence_tilt_deg": t_,
                                                          "why": "outside the job's view domain (the optical axis does not face the "
                                                                 "plate: |incidence across| >= 90 or |pitch| + |incidence tilt| >= 90)"})
                        else:
                            memo[k_] = self._view_merit(mount, yaw, p_, t_, n_req)
                    return memo[k_][0]
                for c_ in [(psi0, tau0)] + grid:
                    G(*c_)

                def refine(fx, x):
                    step = 0.5 * step0
                    while step >= res and fx[0] == 1:
                        probes = [(x[0] + a_ * step, x[1] + b_ * step) for a_ in (-1, 0, 1) for b_ in (-1, 0, 1) if a_ or b_]
                        vb, pb = max(((G(*p_), p_) for p_ in probes), key=lambda r: r[0])
                        if vb > fx:
                            x, fx = pb, vb
                        else:
                            step *= 0.5
                    return fx, x
                # every local maximum of the merit over the grid (an admissible grid view none of whose 8 grid neighbours is better),
                # each refined: the views tried in the order of their merit until one admits an arm configuration (_plan) - the
                # arm-path checks run only on these, the cheap sensor / geometry / D2 checks ran over the whole domain
                tops = []
                for i_ in range(len(ps_)):
                    for j_ in range(len(ts_)):
                        v_ = G(ps_[i_], ts_[j_])
                        if v_[0] != 1:
                            continue
                        nb = [G(ps_[a_], ts_[b_]) for a_ in (i_ - 1, i_, i_ + 1) for b_ in (j_ - 1, j_, j_ + 1)
                              if (a_, b_) != (i_, j_) and 0 <= a_ < len(ps_) and 0 <= b_ < len(ts_)]
                        if all(not (w_ > v_) for w_ in nb):
                            tops.append((v_, (ps_[i_], ts_[j_])))
                v_req = G(psi0, tau0)
                if v_req[0] == 1 and not tops:
                    tops.append((v_req, (psi0, tau0)))
                views, seen = [], set()
                for fx0, x0 in sorted(tops, key=lambda r: r[0], reverse=True):
                    fx, x = refine(fx0, x0)
                    k_ = (round(x[0], 9), round(x[1], 9))
                    if k_ in seen:
                        continue
                    seen.add(k_)
                    views.append((fx, x))
                views.sort(key=lambda r: r[0], reverse=True)
                grp = {"mounting": mount[0], "tool_yaw_along_SE": yaw, "n_eval": len(memo), "local_maxima": len(views),
                       "requested": memo[(round(psi0, 9), round(tau0, 9))][1]}
                if views:
                    fx, x = views[0]
                    grp.update(view=memo[(round(x[0], 9), round(x[1], 9))][1], merit_m=fx[1], sensor_admissible=True)
                else:
                    best = max(memo.values(), key=lambda r: r[0])
                    grp.update(view=best[1], merit_m=best[0][1], sensor_admissible=False)
                out["groups"].append(grp)
                out["n_eval"] += len(memo)
                for fx, x in views:
                    if (round(x[0], 9), round(x[1], 9)) == (round(psi0, 9), round(tau0, 9)):
                        grp["note"] = "the requested view itself is a local maximum (already checked: no arm configuration)"
                        continue
                    out["views"].append({"mounting": mount[0], "tool_yaw_along_SE": yaw, "merit_m": fx[1],
                                         "view": memo[(round(x[0], 9), round(x[1], 9))][1],
                                         "specs": [(mount, "S->E", yaw, x[0], x[1]), (mount, "E->S", -yaw, x[0], x[1])]})
        out["views"].sort(key=lambda r: r["merit_m"], reverse=True)
        out["specs"] = [sp for v_ in out["views"] for sp in v_["specs"]]
        out["compute_s"] = time.monotonic() - t0
        return out

    def _exact_sensor_rows(self, line: dict, calib_m, requested: dict) -> dict:
        """The geometry/observation rows of the exact route at its OWN standoff (no fixed laser tilt cap, user 2026-11-02 R41 D4; the
        envelope's laser_hit rule adds the axis's hit on the plate plane inside the window): the capture standoff's sensor rows
        (scan_l0.capture_standoff over this run's declared scene: every declared surface in the laser fan over the descent and both
        legs beyond the guard's near limit + e, the deepest groove within the valid window's far end - e, the sight line to the groove
        opening crossing no declared solid) - the route's standoff must lie in the admissible set; nothing is re-chosen.
        -> {admitted, standoff_m, admissible_m, forbidden, why}."""
        from . import capture_standoff as CS
        from .cell_world import hit_face_m
        from scan_core.sensor_model import VC_NANO_3DZ_LARGE as SM
        near, far = self._sensor_window()
        src = requested["ordered_line"]                       # the route's own line (its legs and hits are measured along it)
        S_, E_ = np.asarray(src["start_m"], dtype=float), np.asarray(src["end_m"], dtype=float)
        job_l = dataclasses.replace(self.job, start=S_, end=E_, surface_normal=np.asarray(src["n_base"], dtype=float),
                                    standoff_m=float(line["axis_to_plane_m"]))
        vg = CS.view_geometry({**line, "job": job_l}, calib_m, opening_above_m=float(self.rough_hit["plate_top_above_rough_m"]),
                              deepest_below_m=hit_face_m(self.spec), retreat_m=float(requested["lift_m"]),
                              taught_length_m=float(np.linalg.norm(E_ - S_)))
        si = CS.sensor_interval(vg, self._scene_solids(), z_near_m=near, z_far_m=far, e_m=float(self.policy.pose_tol_m),
                                fov_slope=float(SM.fov_slope), fov_intercept_m=float(SM.fov_intercept) * 1e-3)
        s_ = float(vg.s_ref)
        adm = [[float(a_), float(b_)] for a_, b_ in si["admissible"]]
        ok = any(a_ <= s_ <= b_ for a_, b_ in adm)
        top = sorted(si["forbidden"], key=lambda f_: -(f_["interval"][1] - f_["interval"][0]))
        why = None if ok else (
            f"the exact route's view at its own standoff {s_ * 1e3:.1f} mm is not admissible (admissible "
            + (", ".join(f"{a_ * 1e3:.1f}..{b_ * 1e3:.1f}" for a_, b_ in adm) or "none") + " mm"
            + ("; " + (si.get("why") or "; ".join(f"{f_['rule']} {f_['solid']} ({f_['family']}) {f_['interval'][0] * 1e3:.0f}.."
                                                   f"{f_['interval'][1] * 1e3:.0f} mm" for f_ in top[:3])) if (si.get("why") or top) else "")
            + f"; window {near * 1e3:.0f}..{far * 1e3:.0f} mm)")
        return {"rule": CS.RULE, "admitted": ok, "standoff_m": s_, "admissible_m": adm, "window_m": [near, far],
                "margin_m": CS.sensor_margin(si, s_) if ok else None,
                "forbidden": [{"rule": f_["rule"], "solid": f_["solid"], "family": f_["family"],
                               "interval_m": [round(v, 6) if math.isfinite(v) else str(v) for v in f_["interval"]]} for f_ in top[:6]],
                "why": why}

    def _plan_exact(self) -> dict:
        """Consume one source optical route; only IK branches may be ranked.

        A different yaw, first direction, extent, roll/pitch or standoff is a
        different acquisition and is never substituted here.
        """
        from .requested_acquisition import requested_line
        self._set_phase('plan');requested=self.requested_acquisition
        q_now,T_now=self._q_now(),self._T_now();rows=[];pool=[];contexts={}
        self._plan_q_used=q_now
        for mid,keys in mountings(self.calib):
            calib_m,mrec=mounting(self.calib,keys[0]);mount=(mid,keys,calib_m,mrec)
            key='exact-request ['+mid+']'
            row=dict(key=key,first_end='S',progression_sign=None,mounting=mid,configurations=list(keys),
                     incidence_across_deg=None,requested_acquisition_id=requested['id'])
            try:
                line=requested_line(requested,self.job,calib_m,self.rs,
                    limit_parts=dict(clearance_m=self.policy.clearance_m),
                    support_rule=None if self.world is None else self.world.support_rule)
                row['sensor_rows']=self._exact_sensor_rows(line,calib_m,requested)
                if not row['sensor_rows']['admitted']:
                    raise ValueError('sensor rows: '+row['sensor_rows']['why'])
                row,candidates,cx=self._check_option_line(mount,row,line,q_now,T_now,
                    direction='requested_from->requested_to',sign=None,psi_deg=None,envelope_calib=calib_m,lever_m=line['reach_lever_m'])
                if cx is not None:
                    cx['model_binding']=line['model_binding']
                    cx['acquisition_distances']={k:line[k] for k in ('normal_height_m','axis_to_plane_m','reach_lever_m')}
            except (KeyError,JobError,ValueError) as e:
                row,candidates,cx={**row,'error':'exact route: '+str(e)},[],None
            rows.append(row);pool.extend(candidates)
            if cx is not None:contexts[key]=cx
        ranked=rank_reach_candidates(pool)
        from .requested_acquisition import LASER_TILT_POLICY
        self.res.plan['laser_tilt_policy']=dict(executor=LASER_TILT_POLICY,requested=requested.get('laser_tilt_policy'),
            rule='no fixed laser tilt cap: the envelope laser_hit rule (the axis meets the plate plane in front, inside the sensor '
                 'window), the capture-standoff sensor rows at the route standoff (fan, sight line), the robot rows')
        self.res.plan.update(candidates=_jsonable(rows),requested_acquisition_id=requested['id'],
            requested_acquisition=_jsonable(requested),geometry_selection='exact source optical route, no replacement or trim',
            incidence_across=dict(requested_deg=None,chosen_deg=None,planner_allowed=False,
                rule='full source optical rotation; incidence is not re-parameterized by the legacy yaw/pitch planner'))
        if not ranked:
            reasons='; '.join(str(t.get('error') or t.get('fails')) for t in rows)
            raise _Stop(STATUS_REFUSED,'exact back-and-forth cannot be admitted: '+reasons+' (nothing sent)',category='motion')
        chosen=ranked[0];key=chosen['key'];cx=contexts[key];self.calib=cx['calib']
        mrec=dict(cx['mounting'],key=self._source_configuration(chosen))
        self.res.plan['sensor_mounting']=_jsonable(mrec)
        self.res.plan['arm_configuration']=dict(requested=self.arm_configuration,chosen=mrec['key'],
            tool_yaw_along_SE=None,requested_yaw_deg=requested['chosen_yaw_deg'],
            rule='IK branches for the unchanged requested optical route and matching mounting')
        plan=dict(key=key,direction_leg1=cx['direction'],first_end='S',progression_sign=None,incidence_across_deg=None,
            coverage=cx['coverage'],ranked=[c for c in ranked if c['key']==key],pool_ranked=ranked,
            T_pre=cx['T_pre'],T_from=cx['T_from'],T_to=cx['T_to'],job=cx['job'],ov=cx['ov'],
            ramp_m=requested['view']['speed_mm_s']**2/(2*requested['view']['accel_mm_s2'])*1e-3,
            retreat_m=requested['lift_m'],lead_m=[requested['view']['lead_in_mm']*1e-3,requested['view']['lead_out_mm']*1e-3],
            requested_acquisition_id=requested['id'],
            model_binding=cx['model_binding'],
            acquisition_distances=cx['acquisition_distances'],
            world_distances=self._exact_world_distances,
            extent=dict(rule=requested['exact_scope'],ordered_line=requested['ordered_line'],
                        first_direction=requested['first_direction'],endpoint_scope='requested ordered line, not taught job S/E'))
        self.res.plan.update({k:_jsonable(v) for k,v in plan.items() if k not in ('job','ranked','pool_ranked')})
        self.res.plan['job']=job_to_dict(cx['job'])
        self._decide('plan','exact source optical route admitted; both legs retain its rotation and ordered extent',
                     requested_acquisition_id=requested['id'])
        return plan

    def _plan(self) -> dict:
        """The plan (_plan_view) with the planner's stripe yaw (_stripe_yaw; scan_l0.stripe_yaw): every line at its view's smallest
        yaw of the smaller sign; refused (no candidate) -> every line at the other sign; refused -> the stripe perpendicular to the
        taught line, the yawed refusals recorded. The yaw is evaluated by every row like the rest of the view: nothing is loosened.
        The record (res.plan['stripe_yaw']): the mode planned, the chosen line's derivation (and leg 2's when it has its own view)."""
        if self.requested_acquisition is not None or not bool(getattr(self.job, "stripe_yaw_planner", True)):
            self._stripe_yaw_mode = "none" if self.requested_acquisition is not None else "smaller"
            plan = self._plan_view()
            self._record_stripe_yaw(plan, [])
            return plan
        refused = []
        for mode in self.STRIPE_YAW_MODES:
            self._stripe_yaw_mode = mode
            self.__dict__.pop("_cv_cache", None)         # the capture views of the lines depend on the yaw
            try:
                plan = self._plan_view()
            except _Stop as e:
                if e.status != STATUS_REFUSED or e.category != "motion" or mode == self.STRIPE_YAW_MODES[-1]:
                    raise
                refused.append({"mode": mode, "reason": str(e.reason)[:2000]})
                self._decide("plan", f"stripe yaw ({mode} sign): no candidate can be planned with the yawed stripe - "
                                     f"{str(e.reason)[:400]}; planning again with "
                                     + ("the other sign" if mode == "smaller" else "the stripe perpendicular to the taught line"),
                             stripe_yaw_refused=refused[-1])
                continue
            self._record_stripe_yaw(plan, refused)
            return plan
        raise AssertionError("unreachable")

    def _record_stripe_yaw(self, plan: dict, refused: list) -> None:
        """res.plan['stripe_yaw'] + its decision: the planned line's yaw derivation (leg 2's when it has its own view)."""
        def rec_of(job):
            if job is None:
                return None
            r_ = self._stripe_yaw(dataclasses.replace(job, stripe_yaw_deg=0.0), self.calib)
            r_ = dict(r_, commanded_deg=float(job.stripe_yaw_deg))
            return _jsonable(r_)
        leg1 = rec_of(plan.get("job"))
        l2 = plan.get("leg2")
        leg2 = rec_of(l2["job"]) if l2 is not None else None
        out = {"mode": getattr(self, "_stripe_yaw_mode", None), "commanded_deg": float(plan["job"].stripe_yaw_deg),
               "leg1": leg1, "leg2": leg2, "refused": refused,
               "rule": _stripe_yaw_rule(),
               "to_r5": ("the commanded rotation carries it: initial_capture_command.ordered_views[k].yaw (r5 View.yaw about n, "
                         "decomposed exactly by scan_l0.observer_command) and every leg's job_json stripe_yaw_deg")}
        self.res.plan["stripe_yaw"] = out
        txt = (leg1 or {}).get("text") or (leg1 or {}).get("why") or ""
        self._decide("plan", f"stripe yaw (end sampling): {out['commanded_deg']:+.3f} deg - {txt}"
                             + (f"; leg 2 {float(l2['job'].stripe_yaw_deg):+.3f} deg" if l2 is not None else "")
                             + (f"; yawed plans refused first: {', '.join(r_['mode'] for r_ in refused)}" if refused else ""),
                     stripe_yaw=out)

    def _plan_view(self) -> dict:
        """Candidates (2 tool yaws x 2 first ends) at the requested incidence across the seam → envelope + arm configurations that
        follow the whole b&f inside the robot model's limits with the platform's joint margin → none: REFUSED unless the job lets the
        planner change the view, then the planner's incidence (module docstring: the side the design section is seen better from,
        then the incidence closest to the requested one) → pooled ranking (the least joint motion) → the plan of the best one;
        REFUSED with every candidate's reason when none."""
        if self.requested_acquisition is not None:
            return self._plan_exact()
        self._set_phase("plan")
        v, a = self.v_scan, self.accel
        ramp = v * v / (2.0 * a)
        lead_in, lead_out = float(self.job.lead_in_m), float(self.job.lead_out_m)
        retreat = float(self.job.safe_clearance_m)
        q_now = self._q_now()
        T_now = self._T_now()
        self._plan_q_used = q_now                         # the joints this plan counted its joint motion from (_bounded_reuse)
        rows, pool, ctx = [], [], {}
        mounts = []
        for mid, keys in mountings(self.calib):          # one line per sensor mounting the configuration keys have (one while uncalibrated)
            calib_m, mrec = mounting(self.calib, keys[0])
            mounts.append((mid, keys, calib_m, mrec))
        self._n_mounts = len(mounts)
        psi_req = float(self.job.incidence_across_deg)
        pc = self._pitch_choice(mounts)
        self.res.plan["view_pitch"] = _jsonable(pc)
        self._decide("plan", "view pitch along the seam: " + (
            f"{pc['chosen_deg']:+.2f} deg ({pc.get('how')}" if pc["per_end"] is None else
            f"per leg - S {pc['per_end']['S']:+.2f} deg, E {pc['per_end']['E']:+.2f} deg ({pc.get('how')}")
            + f"; {pc['n_evaluations']} views in {pc['compute_s']:.2f} s)", view_pitch=self.res.plan["view_pitch"])
        try:
            views = {f"{d_} {s_:+d}": self._view_angles(d_, s_) for d_ in ("S->E", "E->S") for s_ in (1, -1)}
        except JobError as e:
            raise _Stop(STATUS_REFUSED, f"job invalid: {e} (nothing sent)", category="input")
        if self.job.view_toward is not None:
            d_abs = self.job.view_toward_unit()
            self.res.plan["view_along_seam"] = {
                "absolute": True, "view_toward": _jsonable(self.job.view_toward), "seam_direction": d_abs.tolist(),
                "angles_deg": {k: {"pitch": v[0], "incidence_tilt": v[1]} for k, v in views.items()},
                "rule": "the job's pitch / tilt are the view of the tool whose progression axis points toward view_toward; every "
                        "candidate keeps that optical axis (the other tool yaw with the angles mirrored about its own axes)"}
            self._decide("plan", "absolute view along the seam (job.view_toward " + str(self.job.view_toward) + "): every tool yaw, "
                                 "first end and leg looks along " + str(np.round(d_abs, 4).tolist()) + " - " + "; ".join(
                                     f"{k}: pitch {v[0]:+.1f}, tilt {v[1]:+.1f} deg" for k, v in views.items()),
                         view_along_seam=self.res.plan["view_along_seam"])
        specs = [(m_, d_, s_, psi_req) for m_ in mounts for d_ in ("S->E", "E->S") for s_ in (1, -1)]
        for row, cands, cx in self._options(specs, q_now, T_now):
            rows.append(row)
            pool.extend(cands)
            if cx is not None:
                ctx[row["key"]] = cx
        ranked = rank_reach_candidates(pool)
        inc = {"requested_deg": psi_req, "chosen_deg": psi_req, "rule": "the job's incidence across the seam admits an arm configuration",
               "planner_allowed": bool(self.job.incidence_across_planner)}
        req = self.arm_configuration
        av = None
        if not ranked and self.job.incidence_across_planner and getattr(self.world, "assembly", None) is not None:
            # a declared assembly: the planner's views fitted to it (decision B) - the local maxima of the view merit over (incidence
            # across, incidence tilt) per tool yaw, checked like any candidate in the order of merit; the first admitted view, then the
            # least joint motion
            av = self._assembly_views(mounts)
            t_arm = time.monotonic()
            merit, ranked, tried = {}, [], []
            for v_ in av["views"]:                       # in the order of merit: the first view that admits an arm configuration
                for row, cands, cx in self._options(v_["specs"], q_now, T_now):
                    rows.append(row)
                    pool.extend(cands)
                    if cx is not None:
                        ctx[row["key"]] = cx
                        merit[row["key"]] = v_["merit_m"]
                tried.append({"tool_yaw_along_SE": v_["tool_yaw_along_SE"], "merit_m": v_["merit_m"],
                              "incidence_across_deg": v_["view"]["incidence_across_deg"],
                              "incidence_tilt_deg": v_["view"]["incidence_tilt_deg"]})
                ranked = [c for c in rank_reach_candidates(pool) if c.get("key") in merit and merit[c["key"]] == v_["merit_m"]]
                if ranked:
                    break
            av["tried"] = tried
            av["arm_checks_s"] = time.monotonic() - t_arm
            inc.update(rule="the requested view admits no arm configuration: the planner's views fitted to the declared assembly "
                            "(decision B: per tool yaw the local maxima of the smallest margin of the sensor, clearance and D2 rows over "
                            "(incidence across, incidence tilt); tried in the order of that margin, the first that admits an arm "
                            "configuration)",
                       assembly_views=av, chosen_deg=None)
        elif not ranked and not self.job.incidence_across_planner:
            inc.update(chosen_deg=None, rule="the requested incidence across the seam admits no arm configuration and the job does not "
                                             "let the planner change it (job.incidence_across_planner false)")
        elif not ranked:
            srch = self._incidence_search(mounts, psi_req, q_now, T_now)
            inc.update(rule="the requested incidence across the seam admits no arm configuration: the planner's (per side the smallest "
                            "change that admits one; the side the design section is seen better from)",
                       resolution_deg=srch["resolution_deg"], groups=srch["groups"], n_tests=srch["n_tests"], chosen_deg=None,
                       search=("per sensor mounting and tool yaw the range's two limits, then bisection from an admitting limit toward the "
                               "requested incidence; OPEN ITEM - not a complete search: feasibility is taken to grow toward the limits, "
                               "a range whose limits admit nothing is not searched inside, and a side whose admitting set is not one "
                               "interval may hide a closer incidence"))
            found = list(srch["found"])
            up = [f_ for f_ in found if f_[1] > psi_req]
            dn = [f_ for f_ in found if f_[1] < psi_req]
            if up and dn:                         # the side: what each sees of the design section at the same change (module docstring)
                m_c = max(min(f_[0] for f_ in up), min(f_[0] for f_ in dn))
                sc_up, sc_dn = self._view_score(psi_req + m_c), self._view_score(psi_req - m_c)
                cmp_ = compare_scores(sc_up, sc_dn)
                found = up if cmp_ > 0 else dn if cmp_ < 0 else found
                inc["side"] = {"rule": "the design section seen from each side at the same change (scan_core.section_view: joint faces "
                                       "seen, then the sum of the log of the angle each subtends at the optical origin); equal = a tie",
                               "change_deg": m_c, "up": sc_up, "down": sc_dn,
                               "decided": "up" if cmp_ > 0 else "down" if cmp_ < 0 else "tie (the closest incidence, then the least joint motion)"}
            if found:
                best = min(f_[0] for f_ in found)
                chosen = [f_ for f_ in found if f_[0] <= best + srch["resolution_deg"]]
                for _d, psi, m_, yaw in chosen:
                    for direction in ("S->E", "E->S"):
                        sign = yaw if direction == "S->E" else -yaw
                        k_ = (m_[0], direction, sign, round(float(psi), 9))
                        row, cands, cx = srch["options"].get(k_) or self._option(m_, direction, sign, psi, q_now, T_now,
                                                                                 tag=f" across {psi:+.2f} deg")
                        rows.append(row)
                        pool.extend(cands)
                        if cx is not None:
                            ctx[row["key"]] = cx
                ranked = rank_reach_candidates(pool)
        if not ranked:                                   # the refusal: why a candidate had no IK at all (a record, _no_ik_witness)
            for r_ in rows:
                if r_.get("n_ik") == 0 and r_.get("key") in ctx:
                    w_ = self._no_ik_witness(ctx[r_["key"]]["T_pre"], q_now)
                    if w_ is not None:
                        r_["no_ik"] = w_
        txt = "; ".join(f"{r_['key']}: " + (r_["error"] if "error" in r_ else r_["not_evaluated"] if "not_evaluated" in r_ else
                        f"{r_['n_ok']}/{r_['n_ik']} arm configurations follow it inside the robot model's limits"
                        + (f" ({', '.join(r_['fails'][:2])})" if r_.get("fails") else
                           f" ({r_['no_ik']['text']})" if r_.get("no_ik") else "")) for r_ in rows)
        for r_ in rows:
            mine = [c for c in ranked if c.get("key") == r_["key"]]
            if mine:
                r_["least_joint_motion_deg"] = None if mine[0].get("dist_rad") is None else math.degrees(float(mine[0]["dist_rad"]))
                r_["q_best_deg"] = np.round(np.degrees(np.asarray(mine[0]["q"], dtype=float)), 2).tolist()
        self.res.plan["candidates"] = _jsonable(rows)
        if not ranked:
            self.res.plan["incidence_across"] = _jsonable(inc)
            srch_txt = ""
            if not self.job.incidence_across_planner:
                srch_txt = ("; the job keeps its view (job.incidence_across_planner false: a session's fixed view is not changed) - set it "
                            "true to let the planner turn the view about the seam")
            elif inc.get("assembly_views") is not None:
                av_ = inc["assembly_views"]
                srch_txt = (f"; assembly-aware views: {av_['n_eval']} view evaluations in {av_['compute_s']:.1f} s, "
                            f"{len(av_.get('tried') or [])} of {len(av_['views'])} local maxima checked for an arm configuration "
                            f"in {float(av_.get('arm_checks_s') or 0.0):.1f} s (" + ", ".join(
                                f"yaw {t_['tool_yaw_along_SE']:+d} across {t_['incidence_across_deg']:+.1f} tilt "
                                f"{t_['incidence_tilt_deg']:+.1f} deg merit {t_['merit_m'] * 1e3:.1f} mm" for t_ in (av_.get("tried") or []))
                            + ")" + "".join(f"; tool yaw {g_['tool_yaw_along_SE']:+d}: no admissible view ({g_['view'].get('why', '')[:160]})"
                                            for g_ in av_["groups"] if not g_["sensor_admissible"]))
            elif inc.get("groups") is not None:
                srch_txt = "; incidence across the seam: " + "; ".join(
                    f"tool yaw {g_['tool_yaw_along_SE']:+d}" + (f" [{g_['mounting']}]" if self._n_mounts > 1 else "") + ": "
                    + (g_.get("note") or ", ".join(f"{s_['limit_deg']:+.1f} deg {'admits' if s_['admits'] else 'no: ' + s_['reason']}"
                                                   for s_ in g_["sides"]) or "no range beyond the requested")
                    for g_ in inc["groups"])
            self._decide("plan", f"no candidate can be planned: {txt}{srch_txt}", candidates=rows, incidence_across=inc)
            raise _Stop(STATUS_REFUSED, "back-and-forth: no tool yaw / first end has an arm configuration "
                                        + (f"of the requested {req} " if req else "")
                                        + "that follows the line inside the robot model's limits with the platform's joint margin and "
                                        f"keeps the robot model's rows, at the requested incidence across the seam ({psi_req:+.1f} deg)"
                                        + (" nor at the limits of its range (the interior of a range whose limits admit nothing is not "
                                           "searched - open item)" if self.job.incidence_across_planner else "")
                                        + f" ({txt}{srch_txt}) (nothing sent)", category="motion")
        key = ranked[0]["key"]
        cx = ctx[key]
        if av is not None:
            inc["chosen_deg"] = cx["psi"]
            inc["chosen_tilt_deg"] = cx.get("tilt")
            self._decide("plan", f"assembly-aware view: the requested view (incidence across {psi_req:+.1f} deg, tilt "
                                 f"{float(self.job.incidence_tilt_deg):+.1f} deg) admits no arm configuration; the planner's view "
                                 f"{key}: incidence across {cx['psi']:+.2f} deg, tilt {float(cx.get('tilt') if cx.get('tilt') is not None else self.job.incidence_tilt_deg):+.2f} deg "
                                 f"(merit {merit.get(key, float('nan')) * 1e3:.1f} mm; {av['n_eval']} view evaluations in "
                                 f"{av['compute_s']:.1f} s; view {len(av['tried'])} of {len(av['views'])} local maxima in the order of "
                                 f"merit, arm checks {av['arm_checks_s']:.1f} s)", incidence_across=inc)
        elif cx["psi"] != psi_req or inc.get("groups") is not None:
            # the incidence closest to the requested one (equal within the tolerance: the least joint motion - the ranking)
            near = min(abs(c_x["psi"] - psi_req) for k_, c_x in ctx.items() if any(c.get("key") == k_ for c in ranked))
            keep = {k_ for k_, c_x in ctx.items() if abs(c_x["psi"] - psi_req) <= near + float(inc.get("resolution_deg") or 0.0)}
            ranked = [c for c in ranked if c.get("key") in keep]
            key = ranked[0]["key"]
            cx = ctx[key]
            inc["chosen_deg"] = cx["psi"]
            inc["view"] = {"requested": self._view_score(psi_req), "chosen": self._view_score(cx["psi"])}
            sd = inc.get("side") or {}
            side_txt = ("one side only admits an arm configuration" if not sd else
                        f"the side: {sd['decided']} - joint faces seen at a change of {sd['change_deg']:.2f} deg: up "
                        f"{sd['up']['n_seen']}/{sd['up']['n_joint_faces']} (log {sd['up']['log_seen']:.3f}), down "
                        f"{sd['down']['n_seen']}/{sd['down']['n_joint_faces']} (log {sd['down']['log_seen']:.3f}); "
                        f"{sd['up']['bevel_side']}")
            vc = inc["view"]["chosen"]
            self._decide("plan", f"incidence across the seam: the requested {psi_req:+.1f} deg admits no arm configuration; the planner turns "
                                 f"the view about the seam line by {cx['psi']:+.2f} deg ({side_txt}; on that side the smallest change "
                                 f"that admits one: the range's limits = the farthest incidence the sensor rows and the envelope admit, "
                                 f"bisected to the platform's orientation tolerance {float(inc['resolution_deg']):g} deg in "
                                 f"{inc['n_tests']} tests); the view sees {vc['n_seen']}/{vc['n_joint_faces']} joint faces of the design "
                                 "section (" + ", ".join(f"{k} {v['visible'] * 100:.0f} %" for k, v in vc["faces"].items()
                                                          if not k.endswith("_top")) + ")", incidence_across=inc)
        self.res.plan["incidence_across"] = _jsonable(inc)
        self.calib = cx["calib"]                          # the legs are measured with the chosen configuration's mounting
        q_c = ranked[0]
        mrec = dict(cx["mounting"], key=self._source_configuration(q_c))
        self.res.plan["sensor_mounting"] = _jsonable(mrec)
        self._decide("plan", f"sensor mounting of the chosen arm configuration ({mrec['key']}): {mrec['source']}", mounting=mrec)
        # the tool yaw about the plate normal as a sign along the taught S -> E axis (S->E +1 and E->S -1 are the same tool yaw)
        yaw_se = int(cx["sign"]) * (1 if cx["direction"] == "S->E" else -1)
        self.res.plan["arm_configuration"] = {"requested": req, "chosen": mrec["key"], "tool_yaw_along_SE": yaw_se,
                                              "rule": ("the operator's arm_configuration" if req else
                                                       "either wrist configuration: the least joint motion from the current joints")}
        lead_in, lead_out = (float(cx["coverage"][cx["first"]].get("lead_m", lead_in)),
                             float(cx["coverage"]["E" if cx["first"] == "S" else "S"].get("lead_m", lead_out)))
        plan = {"key": key, "direction_leg1": cx["direction"], "first_end": cx["first"], "progression_sign": cx["sign"],
                "incidence_across_deg": cx["psi"], "coverage": cx["coverage"],
                "ranked": [c for c in ranked if c.get("key") == key], "T_pre": cx["T_pre"], "T_from": cx["T_from"], "T_to": cx["T_to"],
                "job": cx["job"], "ov": cx["ov"], "ramp_m": ramp, "retreat_m": retreat, "lead_m": [lead_in, lead_out],
                "pool_ranked": ranked, "leg2": cx.get("leg2"), "end_pitch": getattr(self, "_end_pitch", None),
                "end_image": cx.get("end_image")}
        q_b = np.degrees(np.asarray(plan["ranked"][0]["q"], dtype=float))
        c0 = plan["ranked"][0]
        names0 = list(c0.get("names") or [])
        jm, jj = c0.get("limit_margin_rad"), c0.get("limit_margin_joint")
        jlm = {"least_deg": None if jm is None else math.degrees(float(jm)),
               "joint": names0[int(jj)] if (jj is not None and 0 <= int(jj) < len(names0)) else None,
               "tolerance_deg": math.degrees(float(self.policy.joint_margin_rad)),
               "rule": "every joint at least the platform's joint tolerance (moveit_jtc.tracking_error_max_rad) from its limits on the "
                       "whole back-and-forth, the retreat pose included"}
        self.res.plan["joint_limit_margin"] = jlm
        L = float(np.linalg.norm(np.asarray(cx["ov"]["origin_to"]) - np.asarray(cx["ov"]["origin_from"])))
        other = "E" if cx["first"] == "S" else "S"
        ctx_row = next((r_ for r_ in rows if r_.get("key") == key), {})
        plan["extent"] = ctx_row.get("extent")
        plan["capture_standoff"] = ctx_row.get("capture_standoff")
        if plan["leg2"] is not None:
            plan["capture_standoff_leg2"] = ctx_row.get("capture_standoff_leg2")
        self.res.plan["capture_standoff_compute_s"] = float(getattr(self, "_cv_compute_s", 0.0))
        plan["end_visibility"] = self._end_visibility(plan, cx, pc)
        self._decide("plan", "end visibility (each leg crosses both ends): " + plan["end_visibility"]["text"],
                     end_visibility=plan["end_visibility"])
        plan["incidence_tilt_deg"] = cx.get("tilt")
        cs_ = plan["capture_standoff"] or {}
        if cs_:
            mg_ = cs_.get("margins_m") or {}
            self._decide("plan", f"capture standoff {float(cx['standoff_m']) * 1e3:.1f} mm ("
                                 + ("the operator's fixed standoff" if cs_.get("fixed_by_operator") else
                                    "derived: " + str(cs_.get("how") or (cs_.get("arm") or {}).get("result")))
                                 + "; admissible " + ", ".join(f"{a_ * 1e3:.1f}..{b_ * 1e3:.1f}" for a_, b_ in cs_.get("admissible_m") or [])
                                 + " mm" + (f" (lower end: {', '.join((cs_.get('bounds') or {}).get('lower') or [])})" if cs_.get("bounds") else "")
                                 + "; margins " + ", ".join(f"{k_} {v_ * 1e3:.1f} mm" for k_, v_ in mg_.items()
                                                           if isinstance(v_, (int, float)) and math.isfinite(v_))
                                 + (f"; arm rows: {(cs_.get('arm') or {}).get('result')}" if cs_.get("arm") else "") + ")",
                         capture_standoff=cs_)
        cov_txt = "; ".join(f"{e_}: " + (f"the hit {c_['scanned_beyond_m'] * 1e3:+.1f} mm beyond it (planned {c_['planned_beyond_m'] * 1e3:.1f}"
                                         + (f"; cut by the {c_['cut_by']} - a tool point would go below it + L" if c_.get("cut_by") else "")
                                         + f"; plate-end allowance {c_['plate_end_allowance_m'] * 1e3:.1f} of the unspanned design "
                                         f"{c_['unspanned_design_m'] * 1e3:.1f}; data at cruise beyond the farthest plate end "
                                         f"{c_['data_beyond_farthest_end_m'] * 1e3:+.1f})")
                            for e_, c_ in ((cx["first"], cx["coverage"][cx["first"]]), (other, cx["coverage"][other])))
        self._decide("plan", f"tool pose: {key} (tool yaw {yaw_se:+d} along S->E; first end {cx['first']}; incidence across the seam "
                             f"{cx['psi']:+.2f} deg; arm configuration "
                             f"{mrec['key']} " + ("(requested)" if req else "(either was a candidate)") + f"; the least joint motion "
                             f"among {len(ranked)} following arm configurations of all candidates: "
                             f"{math.degrees(float(plan['ranked'][0].get('dist_rad') or 0.0)):.0f} deg; "
                             f"arm configuration {np.round(q_b, 1).tolist()} deg; joint-limit margin "
                             + (f"{jlm['least_deg']:.2f} deg ({jlm['joint']})" if jlm["least_deg"] is not None else "?")
                             + f" >= the platform's {jlm['tolerance_deg']:.2f} deg); legs {L * 1e3:.1f} mm each way at "
                             f"{self.v_scan * 1e3:.1f} mm/s, the laser hit from the plate-end allowance + {lead_in * 1e3:.0f} + "
                             f"{ramp * 1e3:.1f} mm before {cx['first']} to the allowance + {lead_out * 1e3:.0f} + {ramp * 1e3:.1f} mm "
                             f"beyond the other end (where the plate end can be given the design length + data span + speed ramp "
                             f"v^2/2a; extent: {(ctx_row.get('extent') or {}).get('allowance', '?')}) as far as the support allows - "
                             f"{cov_txt}; " + ("leg 2 back at the SAME tool pose (drag <-> push; user 2026-10-22)" if plan["leg2"] is None
                                               else self._legs_text(plan)) + f"; candidates: {txt}",
                     plan={k_: v_ for k_, v_ in plan.items() if k_ not in ("job", "ranked", "pool_ranked", "leg2")})
        self.res.plan.update({k_: _jsonable(v_) for k_, v_ in plan.items() if k_ not in ("job", "ranked", "pool_ranked", "leg2")})
        self.res.plan["job"] = job_to_dict(cx["job"])
        if plan["leg2"] is not None:
            l2 = plan["leg2"]
            self.res.plan["leg2"] = {"job": job_to_dict(l2["job"]), "T_pre": _jsonable(l2["T_pre"]), "T_from": _jsonable(l2["T_from"]),
                                     "T_to": _jsonable(l2["T_to"]), "coverage": _jsonable(l2["coverage"]),
                                     "hit_offset_m": float(l2["ov"]["hit_offset_m"]),
                                     "rule": "leg 2's own view (per-leg pitch): from T_to back to T_from; the attitude change bf_turn "
                                             "from leg 1's T_to to this T_to; the retreat from this T_from to this T_pre"}
        return plan

    @staticmethod
    def _end_visibility(plan: dict, cx: dict, pc: dict) -> dict:
        """Per leg and seam end, what the planned view observes (exec-overscan; a record, not a check): the capture view's end rows
        (observed by: its end face seen / a declared surface's return / None) and whether the edge image is complete (the data at
        cruise beyond the farthest place the plate end can be reach the derived end-image span; end_image_span). One pitch: both
        legs share the view and the line. Per-leg views: each leg's own end from its own view's rows; the other end from the pitch
        choice's record of that view (other_end)."""
        def of(cs_, cov, ends):
            er = (cs_ or {}).get("end_rows") or {}
            ei = er.get("end_image") or {}
            return {e_: {"observed_by": ((er.get("ends") or {}).get(e_) or {}).get("observed_by") if er.get("met") else None,
                         "image_complete": (ei.get(e_) or {}).get("complete", (cov.get(e_) or {}).get("end_image_complete")),
                         "data_beyond_farthest_end_m": (cov.get(e_) or {}).get("data_beyond_farthest_end_m"),
                         "required_m": (cov.get(e_) or {}).get("end_image_required_m")} for e_ in ends}
        first = cx["first"]
        other = "E" if first == "S" else "S"
        if plan.get("leg2") is None:
            v_ = of(plan.get("capture_standoff"), cx["coverage"], ("S", "E"))
            legs = {"leg1": v_, "leg2": v_}
        else:
            oe = pc.get("other_end") or {}
            l1 = of(plan.get("capture_standoff"), cx["coverage"], (first,))
            l2 = of(plan.get("capture_standoff_leg2"), plan["leg2"]["coverage"], (other,))
            l1[other] = {"observed_by": "yes" if (oe.get(first) or {}).get("observed") else None, "image_complete": None}
            l2[first] = {"observed_by": "yes" if (oe.get(other) or {}).get("observed") else None, "image_complete": None}
            legs = {"leg1": l1, "leg2": l2}
        both = all(legs[k_][e_]["observed_by"] and legs[k_][e_]["image_complete"] for k_ in legs for e_ in ("S", "E"))
        text = "; ".join(f"{k_}: " + ", ".join(f"{e_} " + (str(legs[k_][e_]["observed_by"]) if legs[k_][e_]["observed_by"] else "NOT observed")
                                              + ("" if legs[k_][e_]["image_complete"] is None else
                                                 " (image complete)" if legs[k_][e_]["image_complete"] else " (image INCOMPLETE)")
                                              for e_ in ("S", "E")) for k_ in ("leg1", "leg2"))
        return {"legs": legs, "each_leg_both_ends_complete": bool(both), "each_leg_both_ends_planned": pc.get("each_leg_both_ends"),
                "text": text + ("" if both else " - NOT every leg observes every end with a complete image (recorded; the capture runs)")}

    @staticmethod
    def _legs_text(plan: dict) -> str:
        """The decision text of a per-leg-view plan."""
        l2 = plan["leg2"]
        cs2 = plan.get("capture_standoff_leg2") or {}
        return (f"per-leg views: leg 1 at pitch {float(plan['job'].pitch_deg):+.2f} deg (standoff {float(plan['job'].standoff_m) * 1e3:.1f} "
                f"mm), then the attitude change {TURN_MOVE} at the far end "
                f"({tool_rotation_deg(plan['T_to'], l2['T_to']):.1f} deg, "
                f"{float(np.linalg.norm(np.asarray(l2['T_to'])[:3, 3] - np.asarray(plan['T_to'])[:3, 3])) * 1e3:.1f} mm), leg 2 back at "
                f"pitch {float(l2['job'].pitch_deg):+.2f} deg (standoff {float(l2['job'].standoff_m) * 1e3:.1f} mm; "
                + ", ".join(f"{k_} {v_ * 1e3:.1f} mm" for k_, v_ in (cs2.get("margins_m") or {}).items()
                            if isinstance(v_, (int, float)) and math.isfinite(v_)) + ")")

    def _leg_plan(self, plan: dict, k: int) -> dict:
        """Leg k's own commanded line: {job, T_a (its start), T_b (its goal), ov, coverage} - one tool pose: the plan's line both
        ways; per-leg views: leg 2 = the plan's leg2 line from its T_to back to its T_from."""
        two = plan.get("leg2")
        if k == 1:
            return {"job": plan["job"], "T_a": plan["T_from"], "T_b": plan["T_to"], "ov": plan["ov"], "coverage": plan["coverage"]}
        if two is None:
            return {"job": plan["job"], "T_a": plan["T_to"], "T_b": plan["T_from"], "ov": plan["ov"], "coverage": plan["coverage"]}
        return {"job": two["job"], "T_a": two["T_to"], "T_b": two["T_from"], "ov": two["ov"], "coverage": two["coverage"]}

    # ---- moves --------------------------------------------------------------------------------------------------------
    def _record_move(self, name: str, phase: str, T_from, T_to, speed: float, *, refused: Optional[str] = None) -> dict:
        d = {"name": name, "phase": phase, "from_m": np.asarray(T_from)[:3, 3].tolist(), "to_m": np.asarray(T_to)[:3, 3].tolist(),
             "from_R": np.asarray(T_from)[:3, :3].tolist(), "to_R": np.asarray(T_to)[:3, :3].tolist(),
             "dist_mm": float(np.linalg.norm(np.asarray(T_to)[:3, 3] - np.asarray(T_from)[:3, 3])) * 1e3,
             "rot_deg": tool_rotation_deg(T_from, T_to), "speed_mps": float(speed), "refused": refused, "executed": False,
             "motion": None, "t": round(time.monotonic() - self.t0, 3)}
        self.res.moves.append(d)
        return d

    def _confirm(self, name: str, dist_m: float, rot_deg: float, kind: str, text: str, extra: str = "") -> None:
        lever = float((self.policy.basis or {}).get("lever_m", 0.0))
        dist_bound = float(dist_m) + lever * math.radians(abs(float(rot_deg)))
        thr = float(self.policy.clearance_m)
        if confirm_needed(self.confirm_mode, dist_bound, thr, kind):
            self._event("confirm", name=name, dist_m=dist_bound)
        t_wait = self._clock.monotonic()
        with self._tm.section("confirm"):
            ok = confirm_move(self.confirm_mode, name, dist_bound, source=self.confirm_source, log=self.log,
                              kill_switch=getattr(self.rs, "kill_switch", None), extra=extra, threshold_m=thr, kind=kind, text=text)
        self._operator_wait_s += self._clock.monotonic() - t_wait          # the operator's wait (run_log timing_split; a record only)
        if not ok:
            raise _Stop(STATUS_ABORTED, f"operator declined move '{name}' ({text})")

    def _approach(self, plan: dict, name: str = "bf_approach"):
        """The joint-space approach to the retreat pose above the first end: scan_l0.move_plan.move_to over the plan's arm
        configurations of the chosen tool pose (the cell reference posture's branch, the least joint motion first; near the work:
        up along the plate normal to the higher end, across, down; blocked: over the obstacle tops) checked by the backend
        (check_joint: nothing sent) -> MovePlan. None: REFUSED with the reasons (nothing sent). Used by the run and the dry run."""
        from .arm_configuration import reference_branch
        from .move_plan import MoveContext, move_to
        be = self.rs.backend
        self._check_stop(f"before move '{name}'")
        v = self.v_pos
        mto = self.motion_timeout_s
        ref, ref_why = None, ""
        try:
            ref = reference_branch(self.rs)
        except (OSError, ValueError) as e:
            ref_why = str(e)

        def check(q1, W, label):
            if W is None:
                return be.check_joint(q1, v, self.accel, timeout_s=mto)
            return be.check_joint(q1, v, self.accel, timeout_s=mto, waypoints=W, waypoints_label=label)
        mj = getattr(self.rs, "mj", None)
        ctx = MoveContext(chain=self.rs.chain(), q_now=self._q_now_chain(), ref=ref, ref_why=ref_why, check=check,
                          up=getattr(self.world, "plate_normal", None), near_work=True,
                          approach_plane_m=self.policy.approach_plane_m, obstacles=self._collision_solids(),
                          work=self._work_solids(),
                          tool_points_flange=self._tool_points_flange(), T_flange_tcp=None,
                          step_m=float(getattr(mj, "cartesian_step_m", 0.005)),
                          max_joint_step_rad=float(getattr(mj, "max_joint_step_rad", None) or 0.05),
                          speed_mps=v, speed_source="the positioning speed", stop=self._check_stop)
        if self.dry_run:
            from .approach_diagnostic import snapshot
            snapshot(ctx, plan["ranked"], self.rs)
        try:
            mp = move_to([np.asarray(c["q"], dtype=float) for c in plan["ranked"]], ctx)
            if not mp.ok:
                direct_reason = mp.reason
                from .reference_approach import move_via_reference
                via = move_via_reference([np.asarray(c["q"], dtype=float) for c in plan["ranked"]], ctx)
                if via.ok:
                    self._decide("approach", "direct approach refused; using the taught reference i via two checked move_to legs", direct_reason=direct_reason)
                    mp = via
                else:
                    mp.reason += "; " + via.reason
        except PlatformUnavailable as e:
            raise _Stop(STATUS_REFUSED, f"{name}: move_group not answering ({e}) - nothing sent", category="motion")
        if not mp.ok:
            if not self.dry_run:
                self._record_move(name, "joint", self._T_now(), plan["T_pre"], v, refused=mp.reason)["move_plan"] = mp.record()
            raise _Stop(STATUS_REFUSED, f"{name}: {mp.reason}", category="motion")
        from .approach_diagnostic import checked_seal_diagnostic
        checked_seal_diagnostic(be, mp.check, "after_approach")
        return mp

    def _configuration_key(self, candidate):
        """The candidate's canonical arm configuration key (scan_l0.arm_configuration.configuration_key on the robot model's chain)."""
        return _configuration_key(self.rs.chain(), candidate.get("names") or [], np.asarray(candidate["q"], dtype=float))

    def _source_configuration(self,candidate):
        if self.optical_owner is None:
            return self._configuration_key(candidate)
        from .arm_configuration import canonical_configuration
        return canonical_configuration(self.rs.chain(),candidate['q'],joint_names=candidate['names'])

    def _start_optical_monitor(self):
        if self.optical_owner is None:return
        from .arm_configuration import OpticalFeedbackMonitor
        be=self.rs.backend
        # Bound ONCE for the acquisition (files, sha, model, owner); every /joint_states sample (100 Hz) compares only the
        # snapshot's identity token (O(1), no file read - a per-sample re-binding saturated the checker, B1 2026-10-30); the
        # monitor's close re-verifies path / size / mtime / inode / sha.
        snapshot=be.source_snapshot()
        monitor=OpticalFeedbackMonitor(self.optical_owner,self.rs.chain(),self.rs.latch,snapshot.check,snapshot.verify)
        self._optical_monitor=monitor
        self.rs.pose.add_joint_listener(monitor.observe)
        now,js=self.rs.pose.latest_joint_state()
        monitor.observe(now,tuple(js.name),tuple(js.position),0)
        self._check_stop('before any optical streaming/still acquisition')

    def _joint_move(self, plan: dict, mp) -> dict:
        """Joint-space move to the retreat pose: the approach the planner checked (_approach, before the sensor was opened) →
        confirmation → the checked trajectory sent as checked (the backend checks the start and the scene again right before)."""
        be = self.rs.backend
        name = "bf_approach"
        v = self.v_pos
        mto = self.motion_timeout_s
        T_from = self._T_now()
        chk = mp.check
        from .approach_diagnostic import checked_seal_diagnostic
        checked_seal_diagnostic(be, chk, "before_execution")
        c = next((c_ for c_ in plan["ranked"] if np.array_equal(np.asarray(c_["q"], dtype=float), mp.q_goal)), {"q": mp.q_goal})
        d = self._record_move(name, "joint", T_from, plan["T_pre"], v)
        pl = chk.get("plan") or {}
        d.update(joint_goal=[float(x) for x in mp.q_goal], joint_plan=_jsonable(pl), move_plan=mp.record())
        self._decide("move", f"{name} (joint space, to the retreat pose above the first end): {mp.text}")
        self._confirm(name, d["dist_mm"] * 1e-3, d["rot_deg"], mp.confirm_kind, mp.text,
                      extra="(joint-space move via MoveIt; collision scene: the cell world of the rough points)")
        self._set_phase("move")
        self._start_pose_check(T_from, name)
        self._event("move", name=name, phase="joint", streaming=False)
        self._motion_sent = True
        try:
            with self._tm.section("send_motion"):
                res = be.move_checked_joint(chk, mp.q_goal, v, self.accel, timeout_s=mto)
        except MotionError as e:
            d["motion"] = {"error": str(e)}
            raise _Stop(STATUS_ESTOPPED if self.rs.estopped else STATUS_ABORTED, f"move '{name}': {e}", category="motion", safety=True)
        d["motion"] = res.as_dict()
        d["executed"] = bool(res.ok)
        if not res.ok:
            raise _Stop(STATUS_ESTOPPED if (self.rs.estopped or "e-stop" in res.reason) else STATUS_ABORTED, f"move '{name}': {res.reason}",
                        category="motion", safety=True)
        self._cmd_take(name, "joint", "joint", False, v, plan["T_pre"], None)
        return c

    def _start_pose_check(self, T_planned, name: str) -> None:
        from .executor import start_pose_mismatch
        why = start_pose_mismatch(T_planned, self._T_now(), self.policy.goal_tol_m, self.policy.goal_tol_deg)
        if why:
            raise _Stop(STATUS_REFUSED, f"move '{name}': {why} (nothing sent)", category="motion")

    def _sensor(self) -> None:
        """Connect and initialise the sensor (the platform's / given init parameters with the job's profile_fps - the rate the legs
        are reconstructed with - set by the sensor port: executor.sensor_init_for_run) with the parameter backup; then the sensor
        guard. A failure before any motion is REFUSED."""
        if self.sensor_ready:
            return
        init, note = sensor_init_for_run(self.settings, self.sensor_init, float(self.job.profile_fps))
        if note:
            self._decide("sensor", note)
        try:
            ensure_sensor(self.sess, self.settings, sensor_ip=self.conn["sensor_ip"], sensor_port=self.conn["sensor_port"],
                          sensor_init=init, backup_dir=str(self.out / "sensor_backup"), log=self.log)
        except Exception as e:  # noqa: BLE001 - any connection / initialisation failure of the sensor
            raise _Stop(STATUS_ERROR if self._motion_sent else STATUS_REFUSED,
                        f"sensor connection/initialisation failed {'after motion' if self._motion_sent else 'before any motion (nothing sent)'}"
                        f": {type(e).__name__}: {e}", category="sensor")
        self.sensor_ready = True
        th = GuardThresholds.from_policy(self.policy, rate_hz=float(self.policy.basis.get("guard_rate_hz", GuardThresholds.rate_hz)),
                                         z_valid_mm=tuple(self.settings.z_valid_mm))
        env = self.world.envelope()
        geo = GuardGeometry(orientation=self.orientation, up=self.job.up_unit, normal=np.asarray(env["plate_normal"], dtype=float),
                            origin=np.asarray(self.job.start, dtype=float), plate_top_m=None,
                            clamp_height_m=float(self.job.clamp_height_m), torch_protrusion_m=float(self.job.torch_protrusion_m),
                            torch_lateral_m=tuple(self.job.torch_lateral_m))
        geo.raise_plate_plane(env["plate_point_m"], env["plate_normal"], replace=True)
        geo.raise_plate_top(float(env["plate_top_m"]))
        geo.set_support(float(env["floor_m"]), 0.0)      # the world's support (the highest the inputs allow): points on it are the support
        latch = self.rs.latch
        self.guard = SensorGuard(self.sess.sensor, self.rs.pose.provider(), self.calib, geo, th,
                                 on_fire=(lambda reason: latch.fire(reason, "sensor-guard")) if latch is not None else None,
                                 pose_at=self.rs.pose.pose_at)
        self.guard.start()
        self._decide("sensor", f"sensor ready; guard on every straight move (G0/G1/G3 from the safety policy: limit L "
                               f"{self.policy.limit_m * 1e3:.1f} mm; the world's plate plane and top)")

    def _straight(self, T_to, phase: str, name: str, *, speed: float, record: bool, kind: str, extra: str = "",
                  replay: Optional[dict] = None) -> tuple:
        """One straight move from the measured pose: D3 envelope → D4 MoveIt check (for the prompt) → confirmation → plan right before
        the sensor starts → sensor streaming (the guard watches; first frame, the guard's confirmation window, the pre-roll for a
        recorded leg) → start-pose check → move_linear → (MotionResult, records, samples). replay = a recorded move (MOTION_RECORD):
        its recorded command is checked against the current scene from the measured start (backend check_recorded) and sent unchanged
        instead (no D3 / D4 / planning: the recorded line was checked when it was first sent)."""
        self._check_stop(f"before move '{name}'")
        T_from = self._T_now()
        T_to = np.asarray(T_to, dtype=float)
        if replay is not None:
            be = self.rs.backend
            cmds = list(replay.get("commands") or [])
            if len(cmds) != 1:
                raise _Stop(STATUS_REFUSED, f"replay of move '{name}': {len(cmds)} recorded commands (one is replayable) - nothing sent",
                            category="motion")
            with self._tm.section("d4"):
                try:
                    chk = be.check_recorded(cmds[0], timeout_s=self.motion_timeout_s)
                except PlatformUnavailable as e:
                    raise _Stop(STATUS_REFUSED, f"replay of move '{name}': move_group not answering ({e}) - nothing sent", category="motion")
            if not chk["ok"]:
                self._record_move(name, phase, T_from, T_to, speed, refused=f"replay: {chk['reason']}")
                raise _Stop(STATUS_REFUSED, f"replay of move '{name}' ({phase}) refused: {chk['reason']}", category="motion")
            self._join_saved_leg()
            d = self._record_move(name, phase, T_from, T_to, speed)
            d["replayed"] = {"goal_sha256": cmds[0]["goal_sha256"], "rule": "the recorded command sent unchanged"}
            text = (f"replay of the recorded {replay.get('kind')} move ({len(cmds[0]['points'])} points, sha256 "
                    f"{cmds[0]['goal_sha256'][:12]})")
            guard_phase = str(replay.get("guard_phase") or phase)

            def send():
                _guard_phase(self.guard, guard_phase)
                try:
                    return be.move_recorded(chk)
                finally:
                    _guard_phase(self.guard, "hold")
            out = self._straight_send(T_from, T_to, phase, name, d, text, speed=speed, record=record, kind=kind, extra=extra,
                                      prepare=None, send=send)
            self._cmd_take(name, phase, "straight", bool(record), float(speed), T_to, guard_phase)
            return out
        try:
            with self._tm.section("d3"):
                plan, stats = make_local_move_plan(T_from, T_to, phase, self.job, self.calib, specimen_top_z_m=None,
                                                   speed_mps=float(speed), accel_mps2=self.accel, name=name,
                                                   plate_region=getattr(self, "plate_region", None))
        except (EnvelopeError, JobError, ValueError) as e:
            self._record_move(name, phase, T_from, T_to, speed, refused=f"D3 envelope: {e}")
            raise _Stop(STATUS_REFUSED, f"move '{name}' ({phase}) refused before motion by the envelope (D3): {e}", category="motion")
        w = plan.waypoints[1]
        with self._tm.section("d4"):
            chk = check_leg(self.sess, w, float(speed), timeout_s=self.motion_timeout_s)
        if chk is not None and not chk["ok"]:
            self._record_move(name, phase, T_from, T_to, speed, refused=f"D4 MoveIt: {chk['reason']}")
            raise _Stop(STATUS_REFUSED, f"move '{name}' ({phase}) refused before motion by the motion planner (D4): {chk['reason']}",
                        category="motion")
        self._join_saved_leg()                      # the previous leg written while D3 / D4 ran at rest (before anything of this move)
        d = self._record_move(name, phase, T_from, T_to, speed)
        d["envelope_stats"] = {k_: (v_ if not isinstance(v_, float) or math.isfinite(v_) else None) for k_, v_ in stats.items()}
        text = move_plan_text(chk["plan"] if (chk is not None and chk.get("plan")) else None, chord_m=d["dist_mm"] * 1e-3,
                              rot_deg=d["rot_deg"])
        out = self._straight_send(
            T_from, T_to, phase, name, d, text, speed=speed, record=record, kind=kind, extra=extra,
            prepare=lambda: prepare_leg(self.sess, w, float(speed), timeout_s=self.motion_timeout_s),
            send=lambda: execute_leg(self.sess, w, float(speed), timeout_s=self.motion_timeout_s, guard=self.guard, streaming=True,
                                     expected_start=T_from, start_tol=(self.policy.goal_tol_m, self.policy.goal_tol_deg)))
        self._cmd_take(name, phase, "straight", bool(record), float(speed), T_to, str(getattr(w, "phase", phase)))
        return out

    def _straight_send(self, T_from, T_to, phase: str, name: str, d: dict, text: str, *, speed: float, record: bool, kind: str,
                       extra: str, prepare, send) -> tuple:
        """The send part of _straight (planned or replayed): decision, confirmation, start-pose check, prepare, sensor streaming with the
        guard ready (+ pre-roll for a recorded leg), send(), stream stop -> (MotionResult, records, samples)."""
        self._decide("move", f"{name} ({phase}, {speed * 1e3:.1f} mm/s): {text}")
        self._confirm(name, d["dist_mm"] * 1e-3, d["rot_deg"], kind, text, extra=extra)
        self._start_pose_check(T_from, name)
        self._event("move", name=name, phase=phase, streaming=bool(record))
        self._set_phase("scan" if record else "move")
        if prepare is not None:
            with self._tm.section("prepare"):
                prepare()
        t_io = float(self.at.guard.first_frame_timeout_s)
        n_eval0 = int(self.guard.stats["frames_evaluated"])
        try:
            with self._tm.section("sensor_start"):
                try:
                    t_rec = start_sensor_recording(self.sess, self.guard, phase="hold", first_frame_timeout_s=t_io)
                except SensorNotStarted as e1:
                    self._decide("sensor", f"move '{name}': {e1} - sensor RESET done, starting once more")
                    t_rec = start_sensor_recording(self.sess, self.guard, phase="hold", first_frame_timeout_s=t_io)
        except SensorNotStarted as e:
            d["refused"] = str(e)
            raise _Stop(STATUS_REFUSED, f"move '{name}': {e} (twice, with a sensor RESET between)", category="sensor")
        t_first = time.monotonic()
        if record and self.optical_owner is not None:self._active_optical_recording=(name,t_rec)
        # a recorded leg's still frames from the first frame on (the guard's confirmation window inside them) are data: section
        # 'preroll' with the commanded PASS_PREROLL_S booked as acquisition at rest; a guard-only stream: section 'guard_ready'
        with self._tm.section("preroll" if record else "guard_ready"):
            if record:
                self._tm.acquisition(PASS_PREROLL_S, _rt.ACQ_PREROLL, name)              # commanded still frames (a record only)
            ready = self.guard.wait_ready(n_eval0, int(self.policy.confirm_frames), t_io)
            if not ready:
                self._check_stop(f"during the sensor warm-up before move '{name}'")
                self._discard_stream()
                d["refused"] = f"guard not ready within {t_io:.1f} s"
                raise _Stop(STATUS_REFUSED, f"move '{name}': the sensor guard did not evaluate {int(self.policy.confirm_frames)} frames "
                                            f"with a clearance reference within {t_io:.1f} s of the first frame (nothing sent)",
                            category="sensor")
            if record:
                time.sleep(max(0.0, PASS_PREROLL_S - (time.monotonic() - t_first)))     # the still frames before the move are data too
        self._check_stop(f"during the sensor warm-up before move '{name}'")
        self._motion_sent = True
        try:
            with self._tm.section("send_motion"):
                res = send()
        except StartPoseMismatch as e:
            self._discard_stream()
            d["refused"] = str(e)
            raise _Stop(STATUS_REFUSED, f"move '{name}': {e} (nothing sent)", category="motion")
        except MotionError as e:
            records = self._stop_stream()
            if record:
                self._partial = (name, records, self.rs.pose.history(t_rec))
            else:
                self.sess.sensor.records = []
            d["motion"] = {"error": str(e)}
            raise _Stop(STATUS_ESTOPPED if self.rs.estopped else STATUS_ABORTED, f"move '{name}': {e}", category="motion", safety=True)
        with self._tm.section("stream_stop"):
            if record:
                self._tm.acquisition(STOP_SETTLE_S, _rt.ACQ_STOP_SETTLE, name)          # commanded settle at rest (a record only)
            records = self._stop_stream()
        samples = self.rs.pose.history(t_rec) if record else []
        self._active_optical_recording=None
        if not record:
            self.sess.sensor.records = []
        d["motion"] = res.as_dict()
        d["executed"] = bool(res.ok)
        if not res.ok:
            if record:
                self._partial = (name, records, samples)
            raise _Stop(STATUS_ESTOPPED if (self.rs.estopped or "e-stop" in res.reason) else STATUS_ABORTED, f"move '{name}': {res.reason}",
                        category="motion", safety=True)
        return res, (records if record else []), samples

    # ---- the motion record and its replay (MOTION_RECORD_NAME; kiro-endpoints 2026-11-05) ----------------------------------------
    def _cmd_take(self, name, phase, kind, record, speed, T_to, guard_phase) -> None:
        """The commands the backend accepted since the last move -> this move's row of the motion record."""
        log = self._cmd_log
        if log is None:
            return
        cmds, self._cmd_n = list(log[self._cmd_n:]), len(log)
        self._motion_rec.append(dict(name=str(name), phase=str(phase), kind=str(kind), record=bool(record), speed_mps=float(speed),
                                     T_to=np.asarray(T_to, dtype=float).tolist(), guard_phase=guard_phase, commands=cmds))

    @staticmethod
    def _plan_record(plan: dict) -> dict:
        """The plan fields the legs' records are written from (_write_leg, _capture_command_record), as JSON."""
        def leg(job, T_a, T_b, ov, cov):
            return dict(job=job_to_dict(job), T_a=np.asarray(T_a, float).tolist(), T_b=np.asarray(T_b, float).tolist(),
                        hit_offset_m=float(ov["hit_offset_m"]), coverage=_jsonable(cov))
        two = plan.get("leg2")
        return dict(first_end=plan["first_end"], lead_m=_jsonable(plan["lead_m"]), ramp_m=_jsonable(plan["ramp_m"]),
                    incidence_across_deg=plan.get("incidence_across_deg"), T_pre=np.asarray(plan["T_pre"], float).tolist(),
                    leg1=leg(plan["job"], plan["T_from"], plan["T_to"], plan["ov"], plan["coverage"]),
                    leg2=None if two is None else dict(leg(two["job"], two["T_from"], two["T_to"], two["ov"], two["coverage"]),
                                                       T_pre=np.asarray(two["T_pre"], float).tolist()))

    @staticmethod
    def _plan_of_record(pr: dict) -> dict:
        """_plan_record -> the plan dict the leg writers read (leg 2 of per-leg views: its own line T_from -> T_to as planned)."""
        l1, l2 = pr["leg1"], pr.get("leg2")
        plan = dict(first_end=pr["first_end"], lead_m=pr["lead_m"], ramp_m=pr["ramp_m"], incidence_across_deg=pr["incidence_across_deg"],
                    T_pre=np.asarray(pr["T_pre"], float), job=C.job_from_dict(l1["job"]), T_from=np.asarray(l1["T_a"], float),
                    T_to=np.asarray(l1["T_b"], float), ov={"hit_offset_m": l1["hit_offset_m"]}, coverage=l1["coverage"], leg2=None)
        if l2 is not None:
            plan["leg2"] = dict(job=C.job_from_dict(l2["job"]), T_from=np.asarray(l2["T_a"], float), T_to=np.asarray(l2["T_b"], float),
                                ov={"hit_offset_m": l2["hit_offset_m"]}, coverage=l2["coverage"], T_pre=np.asarray(l2["T_pre"], float))
        return plan

    def _replay_moves(self) -> None:
        """The recorded goal's moves again from their recorded commands (self.replay, MOTION_RECORD_SCHEMA): first every recorded
        trajectory against the current scene (nothing sent when one is refused - e.g. a new object in the cell), then in the recorded
        order the joint approach, the straight moves with the sensor streaming and the guard, the legs recorded and written as the
        original run wrote them. No planning; the arm must stand at the recorded start (the first trajectory's first point)."""
        rec = self.replay
        if rec.get("schema") != MOTION_RECORD_SCHEMA or not rec.get("moves") or not rec.get("plan_record"):
            raise _Stop(STATUS_REFUSED, f"replay: not a motion record ({MOTION_RECORD_SCHEMA} with moves and plan_record) - nothing sent",
                        category="input")
        be = self.rs.backend
        if not callable(getattr(be, "check_recorded", None)):
            raise _Stop(STATUS_REFUSED, "replay: this motion backend cannot send a recorded trajectory - nothing sent", category="motion")
        tm = self._tm
        tm.phase("replay_check")
        for m in rec["moves"]:
            for c in m.get("commands") or []:
                try:
                    chk = be.check_recorded(c, timeout_s=self.motion_timeout_s, precheck=True)
                except PlatformUnavailable as e:
                    raise _Stop(STATUS_REFUSED, f"replay of move '{m['name']}': move_group not answering ({e}) - nothing sent",
                                category="motion")
                if not chk["ok"]:
                    raise _Stop(STATUS_REFUSED, f"replay of move '{m['name']}' refused before any motion: {chk['reason']}",
                                category="motion")
        self._decide("plan", f"replay: {len(rec['moves'])} recorded moves of {rec.get('out_dir')} (motion record sha256 "
                             f"{str(rec.get('_sha256'))[:12]}), every recorded trajectory valid in the current scene")
        plan = self._plan_of_record(rec["plan_record"])
        self._last_plan = plan
        self.res.plan.update({k: v for k, v in (rec.get("plan_summary") or {}).items()},
                             replay=dict(of=rec.get("out_dir"), motion_record_sha256=rec.get("_sha256"),
                                         rule="the recorded moves sent unchanged from their recorded commands (no planning)"))
        if self.sensor_release is not None:
            tm.phase("sensor_release")
            ok, why = self.sensor_release()
            if not ok:
                raise _Stop(STATUS_REFUSED, f"{why} (nothing sent)", category="sensor")
        self.out.mkdir(parents=True, exist_ok=True)
        self._set_phase("move")
        tm.phase("sensor_open")
        self._sensor()
        k = 0
        for m in rec["moves"]:
            name = m["name"]
            tm.phase(f"move:{name}")
            if not m.get("commands"):
                self._decide("move", f"replay: move '{name}' had no command in the recorded run (already at its target) - none sent")
                continue
            if m["kind"] == "joint":
                cmds = m["commands"]
                if len(cmds) != 1:
                    raise _Stop(STATUS_REFUSED, f"replay of move '{name}': {len(cmds)} recorded commands - nothing sent", category="motion")
                chk = be.check_recorded(cmds[0], timeout_s=self.motion_timeout_s)
                if not chk["ok"]:
                    raise _Stop(STATUS_REFUSED, f"replay of move '{name}' refused: {chk['reason']}", category="motion")
                T_from = self._T_now()
                d = self._record_move(name, "joint", T_from, np.asarray(m["T_to"], float), float(m["speed_mps"]))
                d["replayed"] = {"goal_sha256": cmds[0]["goal_sha256"], "rule": "the recorded command sent unchanged"}
                text = f"replay of the recorded joint move ({len(cmds[0]['points'])} points, sha256 {cmds[0]['goal_sha256'][:12]})"
                self._decide("move", f"{name}: {text}")
                self._confirm(name, d["dist_mm"] * 1e-3, d["rot_deg"], "joint", text, extra="(replay; joint-space via MoveIt)")
                self._set_phase("move")
                self._event("move", name=name, phase="joint", streaming=False)
                self._motion_sent = True
                try:
                    with self._tm.section("send_motion"):
                        res = be.move_recorded(chk)
                except MotionError as e:
                    d["motion"] = {"error": str(e)}
                    raise _Stop(STATUS_ESTOPPED if self.rs.estopped else STATUS_ABORTED, f"move '{name}': {e}", category="motion",
                                safety=True)
                d["motion"] = res.as_dict()
                d["executed"] = bool(res.ok)
                if not res.ok:
                    raise _Stop(STATUS_ESTOPPED if (self.rs.estopped or "e-stop" in res.reason) else STATUS_ABORTED,
                                f"move '{name}': {res.reason}", category="motion", safety=True)
                self._cmd_take(name, "joint", "joint", False, float(m["speed_mps"]), m["T_to"], None)
                if name == "bf_approach":
                    tm.phase("optical_monitor")
                    self._start_optical_monitor()
                continue
            res, recs, samples = self._straight(np.asarray(m["T_to"], float), m["phase"], name, speed=float(m["speed_mps"]),
                                                record=bool(m["record"]), kind="scan" if m["record"] else "local",
                                                extra="(replay of the recorded move)", replay=m)
            if m["record"]:
                k += 1
                self._set_phase("save")
                tm.phase(f"save:{name}")
                self._save_leg_at_rest(k, name, plan, recs, samples, res)
        self._join_saved_leg()

    def _write_motion_record(self) -> None:
        """out/MOTION_RECORD_NAME: the goal's inputs (goal_record), the plan record, every executed move's commanded trajectories."""
        if not self._motion_rec or self._last_plan is None:
            return
        try:
            pr = self._plan_record(self._last_plan)
        except Exception as e:  # noqa: BLE001 - a record: the reason is kept (the rescan then cannot replay this goal)
            pr = None
            self.res.notes.append(f"motion record: plan record not written: {type(e).__name__}: {e}")
        doc = dict(schema=MOTION_RECORD_SCHEMA, out_dir=str(self.out), status=self.res.status, goal=self.goal_record,
                   plan_record=pr, plan_summary={k: _jsonable(self.res.plan.get(k)) for k in ("key", "first_end", "arm_configuration",
                                                                                               "stripe_yaw", "sensor_mounting")
                                                 if k in self.res.plan},
                   moves=self._motion_rec, replay_of=None if self.replay is None else dict(
                       out_dir=self.replay.get("out_dir"), motion_record_sha256=self.replay.get("_sha256")),
                   rule=("every executed move's commanded JTC trajectories exactly as the controller accepted them (positions, "
                         "velocities, time_from_start; goal_sha256 = the serialized goal); a rescan replays them unchanged"))
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / MOTION_RECORD_NAME).write_text(json.dumps(doc, indent=1), encoding="utf-8")

    def _stop_stream(self) -> list:
        try:
            return stop_sensor_recording(self.sess, self.guard, settle_s=STOP_SETTLE_S)
        except Exception as e:  # noqa: BLE001
            self.res.notes.append(f"sensor stop failed: {e}")
            return list(self.sess.sensor.records)

    def _discard_stream(self) -> None:
        self._stop_stream()
        try:
            self.sess.sensor.records = []
        except Exception:  # noqa: BLE001
            pass

    # ---- the legs -----------------------------------------------------------------------------------------------------
    def _controller_record(self, samples: list, notes: Optional[list] = None) -> dict:
        fn = getattr(self.rs, "controller_history", None)
        if not callable(fn) or not samples:
            return {}
        try:
            t = [int(getattr(s_, "t_rx_ns")) for s_ in samples]
            return dict(fn(min(t), max(t)) or {})
        except Exception as e:  # noqa: BLE001 - a record only
            (self.res.notes if notes is None else notes).append(f"controller states not recorded: {type(e).__name__}: {e}")
            return {}

    def _save_leg(self, k: int, name: str, plan: dict, records: list, samples: list, res, *, partial: str = "") -> dict:
        """legs/<k>_<name>/raw.npz in the pass legs' format (executor.raw_payload) + controller states + scan_back_forth_json."""
        notes: list = []
        info = self._write_leg(k, name, plan, records, samples, res, partial=partial, notes=notes)
        return self._record_leg(info, notes)

    def _record_leg(self, info: dict, notes: list) -> dict:
        """The run's record of a written leg (res.legs, its decision line, the notes of its writing) - in the run's own thread."""
        self.res.notes.extend(notes)
        self.res.legs.append(info)
        p = info["partial"]
        self._decide("save", f"{info['name']}: {info['n_frames']} frames, {info['n_robot_samples']} robot samples -> {info['raw']}"
                     + (f" (partial: {p})" if p else ""))
        return info

    def _save_leg_at_rest(self, k: int, name: str, plan: dict, records: list, samples: list, res) -> None:
        """Leg k written (_write_leg) in a helper thread while the run plans and checks the next straight move from the measured pose
        at rest (D3 envelope, D4 MoveIt check - nothing sent); _join_saved_leg records it (res.legs, the 'save' decision, in the same
        order as before) right after those checks and BEFORE that move's confirmation, sensor start and send - no writing while the
        sensor records or the arm moves, and nothing of the next move happens until the leg is written (a write failure ends the
        run exactly as before: ERROR, nothing more sent). exec-cap10 2026-11-01: the write (~0.3 s) no longer adds to the stop."""
        import threading
        box: dict = {"notes": []}

        def work():
            t0 = time.monotonic()
            try:
                box["info"] = self._write_leg(k, name, plan, records, samples, res, partial="", notes=box["notes"])
            except BaseException as e:  # noqa: BLE001 - handed to the run's thread at the join
                box["error"] = e
            box["s"] = time.monotonic() - t0
        th = threading.Thread(target=work, name=f"bf_save_{name}", daemon=True)
        self._pending_save = (th, box, name)
        th.start()

    def _join_saved_leg(self) -> None:
        """Wait for the leg written in the helper thread, then record it; its write exception is raised here (as _save_leg's)."""
        pend, self._pending_save = getattr(self, "_pending_save", None), None
        if pend is None:
            return
        th, box, name = pend
        with self._tm.section("save_join"):
            th.join()
        self._tm.event(f"save:{name} (helper thread, at rest)", float(box.get("s") or 0.0))
        if "error" in box:
            self.res.notes.extend(box["notes"])
            raise box["error"]
        self._record_leg(box["info"], box["notes"])

    def _write_leg(self, k: int, name: str, plan: dict, records: list, samples: list, res, *, partial: str = "",
                   notes: Optional[list] = None) -> dict:
        """The leg's folder and raw.npz (no run record: _record_leg)."""
        leg_dir = self.out / "legs" / f"{k:02d}_{name}"
        leg_dir.mkdir(parents=True, exist_ok=True)
        run = ScanRunResult(status=STATUS_OK if not partial else STATUS_ABORTED, reason=partial or f"back-and-forth {name}",
                            out_dir=str(leg_dir), records=records, robot_samples=samples, motions=[(name, res)] if res is not None else [],
                            scan_motion=res, sensor_info=self.sess.sensor.info.as_dict(),
                            safety_init=getattr(self.rs.backend, "safety_init_result", None))
        run.t_sensor_start_ns = self.sess.sensor.t_start_ns
        run.t_sensor_stop_ns = self.sess.sensor.t_stop_ns
        lg = self._leg_plan(plan, k)                      # this leg's own commanded line (per-leg views: its own job / view)
        arrays, js = raw_payload(run, lg["job"], self.calib, self.settings, self.cfg, self.rs.pose)
        arrays.update(self._controller_record(samples, notes))
        first = plan["first_end"]
        travel = "start->end" if k == 1 else "end->start"
        per_leg = plan.get("leg2") is not None
        definition = {"schema": SCHEMA, "leg": k, "name": name, "travel_on_job_line": travel,
                      "from_end": first if k == 1 else ("E" if first == "S" else "S"),
                      "tool_pose": ("fixed during the leg (per-leg views: this leg's own rotation, the other leg has its own; the "
                                    f"attitude change {TURN_MOVE} at the far end between them)" if per_leg else
                                    "fixed (one rotation for both legs)"),
                      "speed_mps": self.v_scan, "lead_m": plan["lead_m"], "ramp_m": plan["ramp_m"],
                      "hit_offset_m": float(lg["ov"]["hit_offset_m"]), "incidence_across_deg": plan["incidence_across_deg"],
                      "view_pitch_deg": float(lg["job"].pitch_deg), "standoff_m": float(lg["job"].standoff_m),
                      "stripe_yaw_deg": float(lg["job"].stripe_yaw_deg),
                      "stripe_yaw": (self.res.plan.get("stripe_yaw") or {}).get("leg2" if (k == 2 and per_leg) else "leg1"),
                      "coverage": lg["coverage"], "T_from": np.asarray(lg["T_a"]).tolist(),
                      "T_to": np.asarray(lg["T_b"]).tolist(), "partial": partial or None}
        if self.requested_acquisition is None:
            # the leg's own commanded view (scan_l0.observer_command.view_of of its commanded optical pose in the taught seam frame -
            # the same value as initial_capture_command.ordered_views[k - 1]; not a requested acquisition identity)
            try:
                from scan_l0.observer_command import seam_frame, view_of
                j0 = self.job0
                fr_ = seam_frame(j0.start, j0.end, j0.normal_unit)
                Tfo = np.asarray(self.calib.T_flange_opt, dtype=float)
                v_, _s = view_of(np.asarray(lg["T_a"], dtype=float) @ Tfo, fr_)
                definition["commanded_view"] = {"view": v_, "source": "scan_l0.observer_command.view_of of this leg's commanded start "
                                                                      "pose (the initial_capture_command ordered view of this leg)"}
            except Exception as e:  # noqa: BLE001 - a record: the reason is kept, nothing is guessed
                definition["commanded_view"] = {"unavailable": f"{type(e).__name__}: {e}"}
        if self.requested_acquisition is not None:
            definition.update(requested_acquisition=self.requested_acquisition,
                endpoint_scope='S/E refer to the requested ordered line; original taught job points are unchanged')
        if self.optical_owner is not None:
            definition['optical_source_owner']=dict(binding_id=self.optical_owner.binding_id,choice_id=self.optical_owner.choice_id,
                allowed_configurations=list(self.optical_owner.allowed_configurations),
                measured_feedback_monitor='active over descend/still/legs/retreat; final receipt in run_log')
        js["scan_back_forth_json"] = json.dumps(_jsonable(definition))
        path = leg_dir / "raw.npz"
        _savez_fast(path, {**arrays, **{k_: np.array(v_) for k_, v_ in js.items()}})
        return {"k": k, "name": name, "raw": str(path), "n_frames": len(records), "n_robot_samples": len(samples), "travel": travel,
                "speed_mps": self.v_scan, "partial": partial or None}

    # ---- the run ------------------------------------------------------------------------------------------------------
    def _abort(self, e: _Stop) -> None:
        r = self.res
        r.status, r.reason, r.category = e.status, e.reason, e.category
        self._p(f"{e.status}: {e.reason}")
        if self.guard is not None:
            try:
                self.guard.set_phase("idle")
            except Exception:  # noqa: BLE001
                pass
        ss = self.sess.sensor
        if ss is not None and getattr(ss, "client", None) is not None:
            try:
                if ss.recording:
                    ss.stop_recording(settle_s=0.1)
            except Exception as ex:  # noqa: BLE001
                r.notes.append(f"sensor stop during abort failed: {ex}")
        active=self._active_optical_recording
        if active is not None and self._partial is None:
            # Warm-up/pre-roll can fail BEFORE execute_leg's existing exception
            # path. Keep its ORIGINAL delivered profiles/joint history too.
            name,t_rec=active
            self._partial=(name,list(ss.records),self.rs.pose.history(t_rec))
            self._active_optical_recording=None
        be = self.rs.backend
        if be is None or e.status in (STATUS_REFUSED, STATUS_DRY_RUN) or not self._motion_sent:
            return
        try:
            moving = bool(getattr(be, "busy", False))
        except Exception:  # noqa: BLE001
            moving = True
        try:
            stopped = bool(be.estopped)
        except Exception:  # noqa: BLE001
            stopped = False
        if (moving or e.safety) and not stopped:
            try:
                be.stop(5.0, reason=e.reason)
            except Exception as ex:  # noqa: BLE001
                r.notes.append(f"robot stop during abort failed: {ex}")

    def _remove_scene(self) -> None:
        if not self.scene_ids:
            return
        try:
            ok = bool(self.rs.remove_scene_boxes(list(self.scene_ids)))
            if not ok:
                raise MotionError(f"MoveIt scene objects not confirmed removed: {self.scene_ids}")
        except Exception as e:  # noqa: BLE001
            self.res.notes.append(f"MoveIt scene removal failed: {type(e).__name__}: {e}")
            raise
        self.scene_ids = []

    def _retire_resources(self):
        """The backend retains this bound owner while its stop is unresolved."""
        if self._optical_monitor is not None:
            self.rs.pose.remove_joint_listener(self._optical_monitor.observe)
            feedback=self._optical_monitor.close()
            self.res.plan['optical_source_feedback']=feedback
            self._optical_monitor=None
            if feedback['failure'] is not None and self.res.status==STATUS_OK:
                self.res.status,self.res.reason,self.res.category=STATUS_ABORTED,'Measured optical source ownership failed; raw data retained','source'
        if self.guard is not None:
            self.guard.set_phase("idle")
            self.res.guard_stats=_jsonable(self.guard.stats_dict())
            self.guard.stop()
        self._remove_scene()
        clear=getattr(self.rs.backend,'set_optical_ownership',None)
        if callable(clear):clear(None)

    def _capture_command_record(self) -> Optional[dict]:
        """The setup-relative record of the capture this run commands (scan_l0.observer_command; CODEX_NEXT N3): the planned legs
        (leg 1 T_from -> T_to, leg 2 back) at the chosen mounting, in the taught seam frame of inputs.job, the legs' speed and
        acceleration. None without a plan; {'unavailable': reason} when the plan's poses do not form one (never a substitute)."""
        plan = self._last_plan
        if not plan or plan.get("T_from") is None or plan.get("T_to") is None:
            return None
        try:
            from scan_l0.observer_command import observer_command_record
            j0 = self.job0
            legs = [(self._leg_plan(plan, k)["T_a"], self._leg_plan(plan, k)["T_b"]) for k in (1, 2)]
            return observer_command_record(
                legs, self.calib.T_flange_opt,
                start_m=j0.start, end_m=j0.end, normal=j0.normal_unit, base_frame=str(j0.base_frame), speed_mps=self.v_scan,
                accel_mps2=self.accel, fps=float(j0.profile_fps),
                frame_source="the taught S / E and plate normal of run_log inputs.job (the operator's rough points)")
        except Exception as e:  # noqa: BLE001 - a record: the reason is kept, nothing is guessed
            return {"unavailable": f"{type(e).__name__}: {e}"}

    def _write_log(self) -> None:
        r = self.res
        doc = {"schema": SCHEMA, "status": r.status, "reason": r.reason, "category": r.category, "out_dir": r.out_dir,
               "inputs": {"rough_start_m": np.asarray(self.job0.start, dtype=float).tolist(),
                          "rough_end_m": np.asarray(self.job0.end, dtype=float).tolist(), "base_frame": str(self.job0.base_frame),
                          "job": job_to_dict(self.job0), "specimen": (self.doc or {}).get("specimen"),
                          "measure_speed_override_mps": self.measure_speed_override, "expected_mode": self.expected_mode,
                          "confirm": self.confirm_mode, "arm_configuration": self.arm_configuration,
                          "job_file": ((self.doc or {}).get("meta") or {}).get("job_file"),
                          "job_overrides": ((self.doc or {}).get("meta") or {}).get("job_overrides") or []},
               "robot_model_limits": self._limits_text(), "plan": r.plan, "world": r.world, "moves": r.moves, "legs": r.legs,
               "decisions": r.decisions, "notes": r.notes, "guard_stats": r.guard_stats, "sensor_restore": r.sensor_restore,
               "elapsed_s": r.elapsed_s, "policy": self.policy.as_dict() if self.policy is not None else None}
        if self.requested_acquisition is not None:
            doc['inputs']['requested_acquisition_id']=self.requested_acquisition['id']
        doc["initial_capture_command"] = self._capture_command_record()
        try:
            doc["timing_split"] = self._timing_split()          # the run's wall split (a record only; the loop runner reads it)
            self._p(self._timing_text(doc["timing_split"]))
        except Exception as e:  # noqa: BLE001 - a record: the reason is kept
            doc["timing_split_unavailable"] = f"{type(e).__name__}: {e}"
        self.out.mkdir(parents=True, exist_ok=True)
        meta=getattr(getattr(self.rs,'pose',None),'feedback_metadata',None)
        if callable(meta):
            try:doc['feedback_checker']=meta()      # this goal epoch's receive -> check latency, failures (archived and current)
            except Exception as error:doc['feedback_checker']=dict(unavailable=f'{type(error).__name__}: {error}')  # noqa: BLE001
        (self.out / "run_log.json").write_text(json.dumps(_jsonable(doc), indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    # ---- the plan of a dry run, handed to the next goal (PlanCache) ---------------------------------------------------------
    def _plan_inputs(self) -> dict:
        """{name: sha256} of every input the planner (_plan / _plan_exact) reads, after _setup: the measured joints and pose (exact
        float bytes), the job (rough and the planner's), the design document, the calibration (with its tool body), the safety
        policy, the speeds, the operator's arm configuration, the optical source owner, the cell world, move_group's collision world
        (PlanningScene objects + ACM), the robot model (robot_description), the constraint record bytes and the backend's contexts,
        the platform config and the planner's joint-space parameters. A value that cannot be read -> None (no reuse)."""
        import hashlib
        import pickle

        def sha(b) -> str:
            return hashlib.sha256(b if isinstance(b, bytes) else str(b).encode("utf-8")).hexdigest()

        def js(v) -> str:
            return sha(json.dumps(_jsonable(v), sort_keys=True, default=repr))
        out: dict = {}
        q = self._q_now()
        out["joints"] = None if q is None else sha(repr(sorted(q.items())))
        try:
            out["pose"] = sha(np.ascontiguousarray(self._T_now(), dtype=float).tobytes())
        except Exception:  # noqa: BLE001
            out["pose"] = None
        out["job_rough"] = js(job_to_dict(self.job0))
        out["job"] = js(job_to_dict(self.job))
        out["design"] = js(self.doc)
        try:
            out["calib"] = sha(pickle.dumps(self.calib, protocol=4))
        except Exception:  # noqa: BLE001
            out["calib"] = None
        out["policy"] = js(self.policy.as_dict())
        out["motion"] = js({"v_scan": float(self.v_scan).hex(), "v_pos": float(self.v_pos).hex(), "accel": float(self.accel).hex(),
                            "arm_configuration": self.arm_configuration, "measure_speed": self.measure_speed_override,
                            "requested_acquisition": self.requested_acquisition, "orientation": repr(self.orientation),
                            "optical_owner": None if self.optical_owner is None else
                            [self.optical_owner.choice_id, self.optical_owner.binding_id]})
        out["world"] = js(self.world.to_dict()) if self.world is not None else None
        out["cell_setup"] = js(None if self.cell_setup is None else {"file": self.cell_setup["file"], "sha256": self.cell_setup["sha256"]})
        fn = getattr(self.rs, "planning_scene_digest", None)
        out["moveit_scene"] = fn() if callable(fn) else None
        out["robot_description"] = sha(getattr(self.rs, "robot_description", None) or "") if getattr(self.rs, "robot_description", None) else None
        be = getattr(self.rs, "backend", None)
        try:
            from .robot_model_constraints import constraint_source_binding
            out["constraints"] = js({"source": constraint_source_binding(getattr(be, "constraint_record", None)),
                                     "contexts": getattr(be, "constraint_contexts", None)})
        except Exception:  # noqa: BLE001
            out["constraints"] = None
        out["platform"] = js({"settings": getattr(self.settings, "params", None), "mj": repr(getattr(self.rs, "mj", None))})
        return out

    def _plan_or_reuse(self) -> dict:
        """The plan: the dry run's just before (PlanCache) when every planning input digest is the same, else _plan(). When only the
        start differs (the measured joints / pose: on the real arm two standstill readings are never the same bytes), the dry run's plan
        is reused when _bounded_reuse shows that the plan computed at the new start makes the same choices (else planned again, the
        reason recorded)."""
        entry = self.plan_cache.take() if self.plan_cache is not None else None
        if self.plan_cache is None:
            return self._plan()
        inputs = self._plan_inputs()
        missing = sorted(k for k, v in inputs.items() if v is None)
        why = None
        bounded = None
        if entry is not None:                            # the dry run's per-leg pitches (its _pitch_choice): _bounded_reuse's bounds
            self._end_pitch = (entry.get("plan") or {}).get("end_pitch")
        if entry is None:
            why = "no dry-run plan handed over (none, or another goal came between)"
        elif self.dry_run:
            why = "this goal is a dry run (it plans)"
        elif missing:
            why = f"inputs not readable: {missing}"
        elif entry["inputs"] != inputs:
            differ = [k for k in sorted(inputs) if entry["inputs"].get(k) != inputs[k]]
            if set(differ) <= set(START_INPUTS) and entry.get("start") is not None:
                bounded = self._bounded_reuse(entry)
                if not bounded["ok"]:
                    why = (f"the start ({', '.join(differ)}) differs from the dry run's and the plan made at this start could choose "
                           f"otherwise: {bounded['why']}")
            else:
                why = "inputs differ from the dry run's: " + ", ".join(differ)
        import copy
        if why is not None:
            n0 = len(self.res.decisions)
            before = dict(self.res.plan)
            snap = self.dry_run and not missing
            self._reach_log, self._pruned_specs = ([], []) if snap else (None, None)
            try:
                plan = self._plan()
            finally:
                pool, pruned = self._reach_log, self._pruned_specs
                self._reach_log = self._pruned_specs = None
            if snap:                                     # what _plan produced, as it produced it (copied now: later steps add to it)
                self._plan_snapshot = copy.deepcopy({
                    "inputs": inputs, "plan": plan, "decisions": self.res.decisions[n0:], "calib": self.calib, "n_mounts": self._n_mounts,
                    "res_plan": {k: v for k, v in self.res.plan.items() if k not in before or before[k] is not v},
                    "start": self._start_snapshot(pool, pruned)})
            self.res.plan["plan_reuse"] = {"reused": False, "why": why, "inputs_sha256": inputs,
                                           **({"bounded": _jsonable(bounded)} if bounded is not None else {})}
            return plan
        self._set_phase("plan")
        self.calib, self._n_mounts = entry["calib"], entry["n_mounts"]
        self.res.plan.update(copy.deepcopy(entry["res_plan"]))
        for d in entry["decisions"]:
            self.res.decisions.append(copy.deepcopy(d))
            self._p(d["msg"])
        if bounded is None:
            rule = ("every planning input digest identical bit for bit; the approach and every move are checked again before they are "
                    "sent")
            txt = (f"every planning input is identical bit for bit ({len(inputs)} digests: {', '.join(sorted(inputs))})")
        else:
            rule = ("every planning input digest identical bit for bit except the measured start (joints / pose); at the measured start "
                    "the plan's choices are the same (_bounded_reuse: the 2 pi representations, the ranking by joint motion and every "
                    "pruned candidate's bound recomputed at this start); the approach and every move are checked again before they are "
                    "sent")
            g_ = bounded["ranking_gap_rad"]
            gap = ("one ranked configuration" if g_["now"] is None else
                   f"ranking gap {g_['now']:.6f} rad at this start, {g_['dry_run']:.6f} rad at the dry run's")
            txt = (f"every planning input is identical bit for bit except the measured start (max |dq| "
                   f"{bounded['abs_max_rad'] * 1e6:.1f} urad, sum {bounded['abs_sum_rad'] * 1e6:.1f} urad; {gap}; the recorded joint "
                   f"motions and tool rotations from the start are the dry run's, within {bounded['abs_sum_rad']:.2e} rad)")
        self.res.plan["plan_reuse"] = {"reused": True, "from": f"the dry run goal of {entry['when']} just before (this server)",
                                       "rule": rule, "inputs_sha256": inputs,
                                       **({"bounded": _jsonable(bounded)} if bounded is not None else {})}
        self._decide("plan", f"plan: the dry run's plan just before is used - {txt}; the approach and each move are checked again")
        return copy.deepcopy(entry["plan"])

    def _start_snapshot(self, pool, pruned) -> Optional[dict]:
        """The dry run's start as its plan used it (the joints its joint motion was counted from, chain order) + every reach candidate
        it saw (key, q, ok) + the specs it did not evaluate (pruned) - what _bounded_reuse re-evaluates at a new start. None when the
        start or the chain cannot be read (then only an identical start reuses)."""
        q = getattr(self, "_plan_q_used", None)
        try:
            names = list(self.rs.chain().joint_names)
            qc = np.array([float(q[n]) for n in names])
        except Exception:  # noqa: BLE001
            return None
        return {"names": names, "q": qc, "pool": list(pool or []), "pruned": list(pruned or [])}

    def _bounded_reuse(self, entry: dict) -> dict:
        """Whether the dry run's plan is the plan made at the measured start now (only the start differs). The plan reads the start
        through (a) the 2 pi representation of every IK solution nearest the start (reach_candidates: nearest_turn_equivalent), (b) the
        ranking of the following candidates by joint motion from the start (rank_reach_candidates: sum |q - q_start|, the singularity
        distance breaks ties), (c) the exact pruning of the specs not evaluated (_options: a spec's joint-motion lower bound
        _motion_bound vs the evaluated ones) and (d) records (each row's tool rotation and least joint motion from the start). (a)-(c) are
        recomputed exactly at the new start (no tolerance): a representation that changes cannot rank first (its joint motion from
        the new start above the chosen candidate's; the one it replaces is not the chosen one), the same first candidate (strictly ahead of every other one; an identical configuration keeps its pool order), and every pruned spec's
        bound at the new start above the chosen candidate's joint motion there (its configurations cannot rank first). (d) differs by
        at most sum |dq| (the joint motion: triangle inequality; the rotation: the bi-invariant bound) - recorded. The IK seeds include
        the start (ik_seeds): the dry run's solutions are solutions of the same poses (every check of a candidate is of its own
        configuration, not of the start), recorded as the seeds' only difference. -> {ok, why, delta_q_rad, abs_max_rad, abs_sum_rad,
        tool_displacement_bound_m, flange_rotation_bound_rad, ranking_gap_rad {dry_run, now}, pruning_margin_rad {dry_run, now},
        n_candidates, n_pruned}."""
        from scan_core.trajectory import nearest_turn_equivalent
        from .joint_deviation_bound import deviation_record, displacement_bound, rotation_bound_rad
        st = entry["start"]
        try:
            ch = self.rs.chain()
            names = list(ch.joint_names)
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "why": f"no robot model chain ({type(e).__name__}: {e})"}
        qd = self._q_now()
        if qd is None or names != list(st["names"]) or any(n not in qd for n in names):
            return {"ok": False, "why": "the measured joints are not readable in the plan's chain order"}
        q1 = np.array([float(qd[n]) for n in names])
        q0 = np.asarray(st["q"], dtype=float)
        if not np.isfinite(q1).all():
            return {"ok": False, "why": "non-finite measured joints"}
        w = np.abs(q1 - q0)
        rec = deviation_record(q1, q0, names)
        rec["flange_rotation_bound_rad"] = rotation_bound_rad(ch, w)
        try:
            pts = [np.zeros(3), np.asarray(self.calib.T_flange_opt, dtype=float)[:3, 3]]
            rec["tool_displacement_bound_m"] = float(displacement_bound(ch, q0, w, np.asarray(pts))[0])
            rec["tool_points"] = "the flange origin and the optical origin (record)"
        except Exception:  # noqa: BLE001 - a record only
            rec["tool_displacement_bound_m"] = None
        rec.update(n_candidates=len(st["pool"]), n_pruned=len(st["pruned"]))

        def fail(why):
            return dict(rec, ok=False, why=why)
        lo = np.array([j.lower for j in ch.movable_joints])
        hi = np.array([j.upper for j in ch.movable_joints])
        ranked = (entry.get("plan") or {}).get("pool_ranked") or []
        if not ranked:
            return fail("the dry run's plan has no ranked candidate")
        best = ranked[0]
        qb = np.asarray(best["q"], dtype=float)
        sig = lambda c: float(c.get("min_sigma", 0.0))        # noqa: E731
        dist = lambda c, qr: float(np.sum(np.abs(np.asarray(c["q"], dtype=float) - qr)))   # noqa: E731
        d_best = dist(best, q1)
        # (a) a representation that changes (a joint half a turn from the start - e.g. the wrist-flipped solution of the pose the arm
        #     stands at): the plan made here would hold the new one instead; it cannot rank first when its joint motion from here
        #     exceeds the chosen candidate's, and the one it replaces must not be the chosen one
        moved, rep_gap = 0, []
        for k, q, _ok in st["pool"]:
            v0, v1 = nearest_turn_equivalent(q, q0, lo, hi), nearest_turn_equivalent(q, q1, lo, hi)
            if np.array_equal(v0, v1):
                continue
            moved += 1
            if np.array_equal(v0, qb):
                return fail(f"the chosen candidate's 2 pi representation is not the one nearest this start ({k})")
            dv = float(np.sum(np.abs(v1 - q1)))
            if not dv > d_best:
                return fail(f"a reach candidate's 2 pi representation nearest this start ({k}) could rank first (joint motion "
                            f"{dv:.6f} vs the chosen {d_best:.6f} rad)")
            rep_gap.append(dv - d_best)
        rec["representations_changed"] = {"n": moved, "least_gap_rad": min(rep_gap) if rep_gap else None}
        gaps0, gaps1 = [], []
        for c in ranked[1:]:
            if np.array_equal(np.asarray(c["q"], dtype=float), qb) and sig(c) == sig(best):
                continue                                   # the same configuration: its pool order is unchanged
            a1, b1 = (dist(c, q1), -sig(c)), (dist(best, q1), -sig(best))
            if not a1 > b1:
                return fail(f"at this start candidate {c.get('key')} ranks before or level with the chosen {best.get('key')} "
                            f"(joint motion {a1[0]:.6f} vs {b1[0]:.6f} rad)")
            gaps0.append(dist(c, q0) - dist(best, q0))
            gaps1.append(a1[0] - b1[0])
        rec["ranking_gap_rad"] = {"dry_run": min(gaps0) if gaps0 else None, "now": min(gaps1) if gaps1 else None}
        m0, m1 = [], []
        for sp in st["pruned"]:
            b1 = self._motion_bound(sp, q1)
            b0 = self._motion_bound(sp, q0)
            if b1 is None or not b1 > d_best:
                return fail(f"a spec the dry run did not evaluate ({sp[1]} {sp[2]:+d}) could rank first at this start (its joint "
                            f"motion bound {b1} rad vs the chosen candidate's {d_best:.6f} rad)")
            m1.append(b1 - d_best)
            if b0 is not None:
                m0.append(b0 - dist(best, q0))
        rec["pruning_margin_rad"] = {"dry_run": min(m0) if m0 else None, "now": min(m1) if m1 else None}
        rec["ik_seeds"] = ("the IK seeds include the start: the dry run's solutions (of the same poses, every candidate check of its own "
                           "configuration) are used")
        return dict(rec, ok=True, why="")

    def run(self) -> BackForthResult:
        r = self.res
        self._partial = None
        self._pending_save = None
        self._last_plan = None
        self._plan_snapshot = None
        tm = self._tm
        try:
            self._setup()
            if not self.dry_run:
                begin = getattr(self.rs.backend, "begin_command_record", None)
                if callable(begin):
                    self._cmd_log, self._cmd_n = begin(), 0
            if self.replay is not None:
                if self.dry_run:
                    raise _Stop(STATUS_REFUSED, "replay: a dry run of a replay is not defined (the replay checks every recorded "
                                                "trajectory before it sends any) - nothing sent", category="input")
                self._replay_moves()
                tm.phase("result")
                r.status, r.reason = STATUS_OK, "back-and-forth replayed from its recorded commands"
                return r
            tm.phase("plan")
            plan = self._plan_or_reuse()
            self._last_plan = plan
            tm.phase("approach_check")
            approach = self._approach(plan)                # the planner's check of the approach: nothing sent, sensor not opened
            tm.phase("result")
            if self.dry_run:
                mp = approach
                pl = mp.plan
                r.plan["approach"] = _jsonable(dict(mp.record(), joint_goal_deg=np.degrees(np.asarray(mp.q_goal, dtype=float)).tolist()))
                self._decide("plan", f"dry run: bf_approach (joint space, to the retreat pose above the first end, not moved): {mp.text}")
                qd = np.degrees(np.asarray(mp.q_goal, dtype=float))
                mk = (r.plan.get("sensor_mounting") or {}).get("key")
                incidence=(f"incidence across the seam {plan['incidence_across_deg']:+.2f} deg" if plan['incidence_across_deg'] is not None
                           else 'exact requested optical rotation')
                r.status, r.reason = STATUS_DRY_RUN, (
                    f"dry run: tool pose {plan['key']} (first end {plan['first_end']}, "
                    f"{incidence}), arm configuration {mk} (wrist3 {qd[-1]:+.1f} deg), "
                    f"approach {mp.kind} {float(pl.get('duration_s') or 0.0):.1f} s - the plan and the "
                    "approach check only (nothing sent, sensor not opened)")
                if self.plan_cache is not None and self._plan_snapshot is not None:
                    self.plan_cache.put(dict(self._plan_snapshot, when=time.strftime("%Y-%m-%d %H:%M:%S")))
                return r
            if self.sensor_release is not None:
                tm.phase("sensor_release")
                ok, why = self.sensor_release()
                if not ok:
                    raise _Stop(STATUS_REFUSED, f"{why} (nothing sent)", category="sensor")
            self.out.mkdir(parents=True, exist_ok=True)
            self._set_phase("move")
            tm.phase("sensor_open")
            self._sensor()
            tm.phase("move:bf_approach")
            self._joint_move(plan, approach)
            tm.phase("optical_monitor")
            self._start_optical_monitor()
            tm.phase("move:bf_descend")
            self._straight(plan["T_from"], APPROACH_PHASE, "bf_descend", speed=self.v_pos, record=False, kind="local",
                           extra="(approach onto the first end along the plate normal, sensor streaming for the guard)")
            first = plan["first_end"]
            two = plan.get("leg2")
            for k in (1, 2):
                nm = leg_name(k, first)
                if k == 2 and two is not None:           # per-leg views: the attitude change at the far end to leg 2's own view
                    tm.phase(f"move:{TURN_MOVE}")
                    self._straight(two["T_to"], LEG_PHASE, TURN_MOVE, speed=self.v_pos, record=False, kind="local",
                                   extra="(attitude change at the far end: leg 1's view -> leg 2's view, sensor streaming for the guard)")
                tm.phase(f"move:{nm}")
                res, recs, samples = self._straight(self._leg_plan(plan, k)["T_b"], LEG_PHASE, nm, speed=self.v_scan, record=True,
                                                    kind="scan", extra=f"(leg {k} of the back-and-forth, sensor recording, tool pose "
                                                                       f"fixed during the leg)")
                self._set_phase("save")
                tm.phase(f"save:{nm}")
                self._save_leg_at_rest(k, nm, plan, recs, samples, res)    # recorded by the next move's _straight, before its decision
            tm.phase("move:bf_retreat")
            self._straight(plan["T_pre"] if two is None else two["T_pre"], RETREAT_PHASE, "bf_retreat", speed=self.v_pos, record=False,
                           kind="local", extra="(retreat along the plate normal)")
            r.status, r.reason = STATUS_OK, "back-and-forth recorded"
        except _Stop as e:
            try:
                self._join_saved_leg()                  # a leg written meanwhile is recorded first (its place before this stop)
            except Exception as ex:  # noqa: BLE001 - the write failed: as before, that failure ends the run (it came first)
                e = _Stop(STATUS_ERROR, f"{type(ex).__name__}: {ex}", category="internal", safety=True)
                r.notes.append("".join(traceback.format_exception(type(ex), ex, ex.__traceback__, limit=6)))
            self._abort(e)
            if self._partial is not None and not self.dry_run:
                nm, recs, samples = self._partial
                try:
                    k = 1 if nm.startswith("leg1") else 2
                    self._save_leg(k, nm, self._last_plan, recs, samples, None, partial=e.reason)
                except Exception as ex:  # noqa: BLE001 - the partial save is a record
                    r.notes.append(f"partial leg not saved: {type(ex).__name__}: {ex}")
        except Exception as e:  # noqa: BLE001 - an unexpected failure: after an external stop it is that stop's consequence
            try:
                self._join_saved_leg()                  # a leg written meanwhile is recorded first; its own failure came first
            except Exception as ex:  # noqa: BLE001
                e = ex
            ext = self._external_stop()
            st = STATUS_ABORTED if ext in (CANCEL_OPERATOR, CANCEL_SERVER_SHUTDOWN) else (STATUS_ESTOPPED if ext else STATUS_ERROR)
            self._abort(_Stop(st, f"{(ext + ': ') if ext else ''}{type(e).__name__}: {e}", category=None if ext else "internal",
                              safety=True))
            r.notes.append(traceback.format_exc(limit=6))
        finally:
            r.elapsed_s = time.monotonic() - self.t0
            if self._cmd_log is not None:
                end = getattr(self.rs.backend, "end_command_record", None)
                if callable(end):
                    end()
                try:
                    self._write_motion_record()
                except Exception as e:  # noqa: BLE001 - a record
                    r.notes.append(f"motion record not written: {type(e).__name__}: {e}")
                self._cmd_log = None
            tm.phase("retire")
            from scan_l0.operation_retirement import retire_resources
            retirement=retire_resources(self.rs.backend,self._retire_resources,label='scan_back_forth')
            if retirement['state']!='completed':
                r.plan['operation_retirement']=retirement
                r.notes.append('Original feedback/scene/context retained until controller retirement')
                if r.status==STATUS_OK:
                    r.status,r.reason,r.category=STATUS_ABORTED,'Original operation resource cleanup pending/unavailable','motion'
            if self.sess.sensor is not None and self.release_sensor:
                tm.phase("sensor_restore")
                try:
                    r.sensor_restore = self.sess.restore_sensor()
                except Exception as e:  # noqa: BLE001
                    r.notes.append(f"sensor restore failed: {e}")
                try:
                    self.sess.sensor.close()
                except Exception:  # noqa: BLE001
                    pass
                self.sess.sensor = None
                self.sess.sensor_ready = False
            tm.phase("log")
            if not self.dry_run and (self._motion_sent or self.out.exists()):
                try:
                    self._write_log()
                except Exception as e:  # noqa: BLE001
                    r.notes.append(f"run log not written: {type(e).__name__}: {e}")
            else:
                r.out_dir = ""
            n = sum(int(lg["n_frames"]) for lg in r.legs)
            r.summary = (f"back-and-forth {r.status}: " + (r.reason if r.status != STATUS_OK else
                         f"{len(r.legs)} legs, {n} frames, tool pose {r.plan.get('key', '?')} (first end {r.plan.get('first_end', '?')}), "
                         f"arm configuration {(r.plan.get('arm_configuration') or {}).get('chosen', '?')}")
                         + (f" -> {r.out_dir}" if r.out_dir else ""))
            self._p(r.summary)
            if self.dry_run:                                # the dry run writes no run log: its wall split on the log only (record)
                try:
                    self._p(self._timing_text(self._timing_split()))
                except Exception:  # noqa: BLE001 - a record only
                    pass
        return r

    def _timing_split(self) -> dict:
        """The run's wall split so far (scan_l0.run_timing summary of the sections and the moves) + the operator's confirmation wait:
        total = from the server's goal claim (section 'goal') or this object's start; motion = executed moves' t_start -> t_stop;
        acquisition = the recorded legs' commanded pre-roll and recording-stop settle at rest; operator_wait = the confirmation waits;
        computation = total - motion - acquisition - operator_wait. A record only."""
        sp = self._tm.summary(self.res.moves)
        sp["operator_wait_s"] = round(float(self._operator_wait_s), 3)
        sp["computation_s"] = round(float(sp["total_s"]) - float(sp["motion_s"]) - float(sp["acquisition_s"]) - sp["operator_wait_s"], 3)
        sp["definition"] = (_rt.DEFINITION + "; operator_wait = the server's wait for the operator's move confirmations (subtracted from "
                            "computation); total from the server's goal claim when given (section 'goal')")
        sp["unsplit"] = [] if not sp.get("moves_without_times") else [f"motion of {sp['moves_without_times']} executed move(s) without "
                                                                       "MotionResult times"]
        return sp

    @staticmethod
    def _timing_text(sp: dict) -> str:
        top = sorted(((lb, v["computation_s"]) for lb, v in sp["sections"].items()), key=lambda kv: -kv[1])
        return (f"timing: total {sp['total_s']:.2f} s = motion {sp['motion_s']:.2f} + acquisition at rest {sp['acquisition_s']:.2f} + "
                f"operator wait {sp['operator_wait_s']:.2f} + computation {sp['computation_s']:.2f} s; computation by section: "
                + ", ".join(f"{lb} {c:.2f}" for lb, c in top if c >= 0.005))
