"""Wrist continuity for flat-plate scan and weld transitions."""

import math

import numpy as np


MIN_WRIST_MARGIN_DEG = 5.0
PLATE_WRIST_JOINT = "right_manipulator_joint5"


def wrist_path_bounds(position):
    """The usable J5 interval between the singularities around this joint angle."""
    margin = math.radians(MIN_WRIST_MARGIN_DEG)
    lower_singularity = math.floor(position / math.pi) * math.pi
    return lower_singularity + margin, lower_singularity + math.pi - margin


def check_plate_joint_path(names, samples):
    """Keep the path on the same side of the wrist singularity."""
    q = np.asarray(samples, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(names) or not len(q) or not np.isfinite(q).all():
        raise ValueError("평판 관절 경로를 확인할 수 없습니다.")
    wrist = q[:, list(names).index(PLATE_WRIST_JOINT)]
    signed = np.sin(wrist)
    if np.any(signed * np.sign(signed[0]) < math.sin(math.radians(MIN_WRIST_MARGIN_DEG))):
        raise ValueError("평판 전환 거부 · J5가 손목 특이점 근처에 있거나 팔 구성이 바뀝니다.")
