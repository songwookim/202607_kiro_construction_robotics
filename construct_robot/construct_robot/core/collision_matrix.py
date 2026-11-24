"""Scoped MoveIt allowed-collision-matrix (ACM) changes.

MoveIt replaces the whole matrix with a scene diff's, so a change is a full copy of the current matrix with the extra
pairs allowed, and the restore is the saved original applied the same way (as the Hongik adapter's _acm_with).
"""

import copy

from moveit_msgs.msg import AllowedCollisionEntry

# The torch cable is a flexible hose modelled as a rigid body: in some real welding postures (H-beam 1G, 2026-11-22:
# right_manipulator_link4 17 mm "into" it) MoveIt reports a collision that does not exist.
CABLE_LINK = "hongik_torch_cable"


def acm_allowing(base, pairs):
    """Copy of the AllowedCollisionMatrix `base` with each (link_a, link_b) of `pairs` allowed."""
    names = list(base.entry_names)
    rows = [list(entry.enabled) for entry in base.entry_values]
    for a, b in pairs:
        for name in (a, b):
            if name not in names:
                names.append(name)
                for row in rows:
                    row.append(False)
                rows.append([False] * len(names))
        i, j = names.index(a), names.index(b)
        rows[i][j] = rows[j][i] = True
    acm = copy.deepcopy(base)
    acm.entry_names = names
    acm.entry_values = [AllowedCollisionEntry(enabled=row) for row in rows]
    return acm


def cable_only(pairs):
    """True when every contact pair is a robot link against the torch cable model."""
    return bool(pairs) and all(CABLE_LINK in pair for pair in pairs)


# At the touch the wire meets the work by design; any other part touching it (2026-11-22 22:0x: the laser scanner hit
# the H-beam at a planned touch orientation) is a real collision.
WIRE_LINKS = frozenset({"hongik_welding_wire_link", "hongik_wire_tip", "hongik_contact_tip_link"})


def unexpected_contacts(pairs, work_links=("hongik_hbeam_link",)):
    """The contact pairs that are not the wire against the work."""
    work = set(work_links)
    return [(a, b) for a, b in pairs
            if not ((a in WIRE_LINKS and b in work) or (b in WIRE_LINKS and a in work))]


def expected_start_contacts(pairs, work_links=("hongik_hbeam_link",)):
    """True when every contact of a start posture is expected: the torch cable model (flexible) or the wire on the
    work (the operator leaves the wire on the corner; 2026-11-22: wire <-> H-beam 0.2 mm)."""
    return bool(pairs) and all(CABLE_LINK in pair or not unexpected_contacts([pair], work_links) for pair in pairs)


def acm_allowing_everything(base):
    """Copy of `base` with every pair allowed and every link's default allowed (world objects too): MoveIt checks no
    collision at all. Welding sequences (operator 2026-11-23: the H-beam model sits a few mm off the real web)."""
    names = list(base.entry_names)
    if not names:
        raise ValueError("empty allowed collision matrix")
    acm = copy.deepcopy(base)
    acm.entry_values = [AllowedCollisionEntry(enabled=[True] * len(names)) for _ in names]
    acm.default_entry_names = names
    acm.default_entry_values = [True] * len(names)
    return acm


def acm_to_dict(acm):
    return {"entry_names": list(acm.entry_names),
            "entry_values": [[bool(v) for v in entry.enabled] for entry in acm.entry_values],
            "default_entry_names": list(acm.default_entry_names),
            "default_entry_values": [bool(v) for v in acm.default_entry_values]}


def acm_from_dict(data):
    from moveit_msgs.msg import AllowedCollisionMatrix
    acm = AllowedCollisionMatrix()
    acm.entry_names = list(data["entry_names"])
    acm.entry_values = [AllowedCollisionEntry(enabled=[bool(v) for v in row]) for row in data["entry_values"]]
    acm.default_entry_names = list(data["default_entry_names"])
    acm.default_entry_values = [bool(v) for v in data["default_entry_values"]]
    if len(acm.entry_values) != len(acm.entry_names) or any(len(e.enabled) != len(acm.entry_names)
                                                             for e in acm.entry_values):
        raise ValueError("allowed collision matrix backup is not square")
    return acm
