"""No MoveIt collision checking while a welding sequence runs (operator 2026-11-23).

The H-beam 3G start failed at 'MoveIt planned only 60.0% of the Cartesian path': turning the torch into the weld
attitude at the taught START WAIT pushed the torch body 0.6 .. 1.1 mm into the H-beam model (the model is fitted to
the 1G corners and sits a few mm off at the web; the taught START itself is 1.7 mm 'inside'). The operator: no MoveIt
collision check for welding. So for the whole run of a sequence with weld rows (plan and execute) move_group's allowed
collision matrix allows everything, and the original matrix is put back when the run ends - success, failure, STOP or
exception. The original is also kept in a file until it is back, so a GUI that dies mid-run restores it at the next
sequence run of any kind. Touch / DI0 guards, STOP and the path checks of the Cartesian server are unchanged.
"""

import json
import os
import threading
from pathlib import Path

from construct_robot.core.collision_matrix import acm_allowing_everything, acm_from_dict, acm_to_dict


def backup_path():
    env = os.environ.get("CONSTRUCT_WELDING_ACM_BACKUP")
    return Path(env) if env else Path.home() / ".ros" / "construct_robot_welding_acm_backup.json"


def is_welding_sequence(steps):
    return any(step.get("weld_scenario_id") or step.get("type") in ("digital_weld", "scan_weld_pass")
               for step in steps)


def _log(host, text, error=False):
    post = getattr(host, "post", None)
    target = getattr(host, "error" if error else "log", None)
    if post is not None and target is not None:
        post(target, text)


def _node(host):
    node = getattr(host, "node", None)
    if node is None or not callable(getattr(node, "apply_allowed_collision_matrix", None)):
        return None
    return node


_LOCK = threading.Lock()
_ACTIVE = {"count": 0, "base": None}     # overlapping runs share one switch-off; the last one to end restores


def restore_stale(host):
    """Put back a matrix a previous run left switched off (GUI ended mid-run). True when one was restored."""
    with _LOCK:
        return _restore_stale(host)


def _restore_stale(host):
    path = backup_path()
    node = _node(host)
    if _ACTIVE["count"] or node is None or not path.is_file():
        return False
    try:
        node.apply_allowed_collision_matrix(acm_from_dict(json.loads(path.read_text())))
        path.unlink()
    except Exception as error:
        _log(host, f"MoveIt 충돌 검사 원복 실패 ({path}): {error}", error=True)
        return False
    _log(host, "MoveIt 충돌 검사 원복 · 이전 용접 실행이 끄고 끝나지 않았던 것을 되돌림")
    return True


def collisions_off(host, steps):
    """Welding sequence: allow every collision in move_group. Returns a token for restore(), or None (nothing
    changed: not welding, no node, or move_group refused - then the normal checks stay on)."""
    if not is_welding_sequence(steps):
        return None
    node = _node(host)
    if node is None:
        return None
    with _LOCK:
        if _ACTIVE["count"]:
            _ACTIVE["count"] += 1
            return node
        _restore_stale(host)
        try:
            base = node.read_allowed_collision_matrix()
            off = acm_allowing_everything(base)
            path = backup_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(acm_to_dict(base)))
            node.apply_allowed_collision_matrix(off)
        except Exception as error:
            backup_path().unlink(missing_ok=True)
            _log(host, f"MoveIt 충돌 검사 끄기 실패 (검사 켠 채 진행): {error}", error=True)
            return None
        _ACTIVE.update(count=1, base=base)
    _log(host, "용접 시퀀스 · MoveIt 충돌 검사 끔 (모든 충돌 허용) · 시퀀스가 끝나면 원래대로")
    return node


def restore(host, token):
    if token is None:
        return
    with _LOCK:
        _ACTIVE["count"] -= 1
        if _ACTIVE["count"] > 0:
            return
        base, _ACTIVE["base"] = _ACTIVE["base"], None
        try:
            token.apply_allowed_collision_matrix(base)
            backup_path().unlink(missing_ok=True)
        except Exception as error:
            _log(host, f"MoveIt 충돌 검사 원복 실패 (다음 시퀀스 실행 때 다시 시도): {error}", error=True)
            return
    _log(host, "용접 시퀀스 끝 · MoveIt 충돌 검사 원래대로")
