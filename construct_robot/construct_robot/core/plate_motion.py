"""Joint continuity limits for flat-plate scan and weld transitions."""

import math

import numpy as np


MAX_TRANSITION_DEG = 65.0
MIN_WRIST_MARGIN_DEG = 5.0


def check_plate_joint_path(names, samples):
    """Reject excessive accumulated travel or a wrist-family change."""
    q = np.asarray(samples, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(names) or not len(q) or not np.isfinite(q).all():
        raise ValueError("평판 관절 경로를 확인할 수 없습니다.")
    travel = np.degrees(np.sum(np.abs(np.diff(q, axis=0)), axis=0))
    index = int(np.argmax(travel))
    if travel[index] > MAX_TRANSITION_DEG:
        raise ValueError(f"평판 전환 거부 · {names[index]} 이동량 {travel[index]:.1f}° (한도 {MAX_TRANSITION_DEG:g}°)")
    wrist = q[:, list(names).index("right_manipulator_joint5")]
    signed = np.sin(wrist)
    if np.any(signed * np.sign(signed[0]) < math.sin(math.radians(MIN_WRIST_MARGIN_DEG))):
        raise ValueError("평판 전환 거부 · J5가 손목 특이점 근처에 있거나 팔 구성이 바뀝니다.")
