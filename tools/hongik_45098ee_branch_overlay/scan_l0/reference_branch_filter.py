"""Reject scan candidates that the unchanged approach admission would refuse."""


def filter_reference_branch(platform, candidates):
    from .arm_configuration import branch_problem, reference_branch

    pending = [candidate for candidate in candidates if candidate.get("ok")]
    if not pending:
        return
    try:
        reference = reference_branch(platform)
    except (OSError, ValueError) as error:
        for candidate in pending:
            candidate["ok"] = False
            candidate["reason"] = f"cell reference branch unavailable: {error}"
        return
    chain = platform.chain()
    for candidate in pending:
        reason = branch_problem(
            chain, candidate.get("names") or [], candidate["q"], reference,
            what="the scan candidate",
        )
        if reason:
            candidate["ok"] = False
            candidate["reason"] = reason
