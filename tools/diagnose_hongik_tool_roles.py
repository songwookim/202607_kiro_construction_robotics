#!/usr/bin/env python3
"""Offline tool-role probe; loads meshes only, never imports or calls ROS nodes.

This is a reproducer, not a replacement for the scan admission checks.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--construct-description", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.bundle_root.resolve()
    sys.path.insert(0, str(root / "scan_stack/scan_core"))
    from scan_core.weld_clearance import tool_body_from_urdf, tool_roles

    packages = {
        "construct_description": args.construct_description.resolve(),
        "eoat_description": root / "scan_stack/eoat_description",
    }
    used = {}

    def resolve(uri):
        if uri.startswith("package://"):
            package, relative = uri[len("package://"):].split("/", 1)
            path = packages[package] / relative
        elif uri.startswith("file://"):
            path = Path(uri[len("file://"):])
        else:
            path = Path(uri)
            if not path.is_absolute():
                raise ValueError(f"Unresolved relative mesh URI: {uri}")
        used[uri] = {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        return str(path)

    models = {
        "running_model_snapshot": args.robot_urdf,
        "delivered_v4_split": root / (
            "scan_stack/hongik_scan_ros/config/kiro/robot/urdf_0528/"
            "construct_robot_0528_hongik_v4_split.urdf"
        ),
    }
    result = {"purpose": "offline reproduction; no admission policy changed", "models": {}}
    for name, path in models.items():
        record = {"urdf": str(path), "urdf_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        try:
            body = tool_body_from_urdf(
                path.read_text(), "right_manipulator_ee_point", resolve=resolve,
            )
            record.update(full_collision_body_loaded=True, links=list(body.links),
                          triangles=len(body.F))
            try:
                roles = tool_roles(body)
                record.update(role_check_ok=True, roles=roles.describe())
            except ValueError as error:
                record.update(role_check_ok=False, role_error=str(error))
        except Exception as error:
            record.update(full_collision_body_loaded=False,
                          load_error=f"{type(error).__name__}: {error}")
        result["models"][name] = record
    result["mesh_sources"] = used
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if all(r["full_collision_body_loaded"] for r in result["models"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
