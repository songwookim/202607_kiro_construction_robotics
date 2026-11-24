"""Compose existing checked move_to legs through the taught cell reference.

Only used after direct scan approach admission fails. No new geometry planner,
relaxed bound, controller command, or execution is introduced here.
"""

from dataclasses import replace

import numpy as np

from .arm_configuration import path_branch_problem
from .move_plan import MovePlan, move_to


def move_via_reference(targets, context):
    reference = (context.ref or {}).get("q_ref")
    if reference is None:
        return MovePlan(False, "reference approach: no taught reference posture")
    reference = np.asarray(reference, dtype=float)
    if np.max(np.abs(reference - np.asarray(context.q_now))) < 1e-6:
        return MovePlan(False, "reference approach: already at the taught reference")

    first = move_to(reference, context)
    if not first.ok:
        return MovePlan(False, f"reference approach, current -> i: {first.reason}",
                        attempts=first.attempts)
    def waypoints(plan, start):
        return (np.asarray(plan.W, dtype=float) if plan.W is not None
                else np.vstack([start, plan.q_goal]))

    a = waypoints(first, context.q_now)

    def check_suffix(goal, path, label):
        # The real backend admits only paths starting at the measured joints.
        # Validate every hypothetical second leg with its full checked prefix.
        suffix = (np.vstack([reference, goal]) if path is None
                  else np.asarray(path, dtype=float))
        if not np.allclose(suffix[0], reference, atol=1e-9, rtol=0):
            return {"ok": False, "reason": "reference suffix start mismatch"}
        return context.check(goal, np.vstack([a, suffix[1:]]),
                             "reference prefix + " + label)

    second = move_to(targets, replace(context, q_now=reference, check=check_suffix))
    if not second.ok:
        return MovePlan(False, f"reference approach, i -> scan: {second.reason}",
                        attempts=first.attempts + second.attempts)
    b = waypoints(second, reference)
    if (not np.allclose(a[-1], reference, atol=1e-9, rtol=0)
            or not np.allclose(b[0], reference, atol=1e-9, rtol=0)):
        return MovePlan(False, "reference approach: discontinuity at taught i")
    combined = np.vstack([a, b[1:]])
    from scan_core.trajectory import densify_joint_path
    reason = path_branch_problem(
        context.chain, list(context.chain.joint_names),
        densify_joint_path(combined, 0.01), context.ref,
        what="the reference approach",
    )
    if reason:
        return MovePlan(False, reason)
    label = "via taught cell reference i: two unchanged move_to paths, checked together"
    checked = context.check(second.q_goal, combined, label) or {}
    if not checked.get("ok"):
        return MovePlan(False, "reference approach, combined path: "
                        + str(checked.get("reason") or "backend refused"))
    result = MovePlan(
        True, kind=label, q_goal=second.q_goal, W=combined, check=checked,
        lift={"reference_file": context.ref.get("file"),
              "via_joint_positions": reference.tolist(),
              "legs": [first.record(), second.record()]},
        branch_from=first.branch_from, branch_to=second.branch_to,
        attempts=first.attempts + second.attempts,
    )
    describe = context.plan_text
    if describe is None:
        from .motion_confirm import move_plan_text
        describe = move_plan_text
    result.text = label + "; " + describe(result.plan)
    return result
