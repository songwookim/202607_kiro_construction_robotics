"""Optional dry-run-only snapshots for offline approach reproduction."""

import json
import os
import time
from pathlib import Path

import numpy as np


def snapshot(context, candidates, platform):
    folder = os.environ.get("HONGIK_APPROACH_DIAG_DIR")
    if not folder:
        return
    destination = Path(folder) / f"approach_{time.time_ns()}"
    destination.mkdir(parents=True, exist_ok=False)
    values = {
        key: getattr(context, key)
        for key in (
            "q_now", "ref", "up", "near_work", "approach_plane_m", "obstacles",
            "work", "tool_points_flange", "T_flange_tcp", "step_m",
            "max_joint_step_rad", "speed_mps",
        )
    }
    values["joint_names"] = list(context.chain.joint_names)
    values["candidates"] = [candidate["q"] for candidate in candidates]
    (destination / "context.json").write_text(
        json.dumps(values, indent=2, default=lambda value: np.asarray(value).tolist())
    )
    (destination / "robot.urdf").write_text(platform.robot_description)


def checked_seal_diagnostic(backend, check, phase):
    import json, os, time
    from pathlib import Path
    from hongik_scan_ros.moveit_adapter import _command_numeric_bytes, _command_request_bytes, serialize_message
    plan = check.get('_checked_plan')
    if plan is None:return
    seal = plan.get('_checked_command_seal')
    if seal is None:return
    binding = backend._full_model_binding()
    differences = dict(command=seal.command_bytes != bytes(serialize_message(plan['goal'])),
        numeric=seal.numeric_bytes != _command_numeric_bytes(plan),
        model=seal.model_binding != binding,
        constraint=seal.constraint_binding != (plan.get('constraint_context_key','joint'),plan.get('constraint_context'),plan.get('constraint_record')),
        admission=seal.admission_bytes != json.dumps(plan['last_plan'].get('motion_admission'),sort_keys=True,allow_nan=False).encode(),
        request=seal.request_bytes != _command_request_bytes(plan))
    record = dict(phase=phase,differences=differences,
        model_fields_changed=[i for i,(a,b) in enumerate(zip(seal.model_binding,binding)) if a!=b],
        sealed_request=seal.request_bytes.decode(),current_request=_command_request_bytes(plan).decode())
    root = os.environ.get('HONGIK_APPROACH_DIAG_DIR')
    if root:
        stem=Path(root)/('seal_'+str(time.time_ns()))
        current=bytes(serialize_message(plan['goal']))
        stem.with_suffix('.sealed.bin').write_bytes(seal.command_bytes)
        stem.with_suffix('.current.bin').write_bytes(current)
        record['lengths']=[len(seal.command_bytes),len(current)]
        record['different_offsets']=[i for i,(a,b) in enumerate(zip(seal.command_bytes,current)) if a!=b][:100]
        from rclpy.serialization import deserialize_message
        from rosidl_runtime_py.convert import message_to_ordereddict
        old=deserialize_message(seal.command_bytes,type(plan['goal']))
        record['deserialized_equal']=message_to_ordereddict(old)==message_to_ordereddict(plan['goal'])
        record['repeat_serialization_equal']=current==bytes(serialize_message(plan['goal']))
        stem.with_suffix('.json').write_text(json.dumps(record,indent=2))
