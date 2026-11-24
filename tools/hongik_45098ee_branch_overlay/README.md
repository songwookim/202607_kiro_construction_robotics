# KIRO 45098ee local approach overlay

The vendor scan ranker selected elbow_down although the taught reference admitted elbow_up/shoulder-. The existing branch admission is now applied before ranking. No admitted branch, joint bound or collision constraint was relaxed.

Direct Cartesian approach still reached joint4 above its URDF upper bound (6.2830 rad). The straight joint fallback sagged below the required lift plane. Finer Cartesian sampling alone did not resolve this.

After direct admission fails, reference_approach.py composes two unchanged move_to paths through the already taught reference i. Every check of the hypothetical second leg includes the measured-current first-leg prefix. The complete path is checked again, including branch continuity. Execution uses the backend's checked full-path handle. There is no new IK solver, random planner or direct controller command.

The local hongik_kiro_dense.yaml uses 1 mm Cartesian sampling instead of 2 mm. Maximum joint step 0.05 rad, URDF bounds, clearance C 20 mm and approach plane are preserved.

Deployment: the isolated /home/irs/hongik_fine_sensing_45098ee/launch_kiro_min.sh prepends this directory to PYTHONPATH and explicitly selects the local YAML. Other modules come from HONGIK_FS_SOURCE_ROOT; the original scan_back_forth.py SHA is verified at import. Remove the export and platform_config argument and restart only the Hongik launch to revert. The GUI calibration and control servers are not modified. Runtime identity is 45098ee + this overlay, not pristine 45098ee.

Verification: eight focused offline tests pass (check_reference_branch.py and check_reference_approach.py). Use the isolated env, prepend this folder to PYTHONPATH, and set PYTEST_DISABLE_PLUGIN_AUTOLOAD=1. The tests exercise actual saved URDF/reference geometry, prefix checking and refusal propagation. Actual MoveIt dry-run also admitted the complete 1,184-waypoint route: approximately 1.664 m flange travel and 106.1 seconds. Hardware sensing evidence is in /home/irs/Downloads/hongik_approach_45098ee_20261106; consult its result/report for the final outcome. A dry-run is not hardware validation.

Upstream recommendation: move candidate branch admission into the shared scan ranking policy, and implement checked reference-waypoint fallback in the shared motion layer. Review current-start semantics carefully: the backend must receive a complete path from measured joints, never a hypothetical start alone. The attached reference_branch.patch and source files provide a local implementation and reproducible context.

Final hardware attempt: ERROR_MOTION_FAILED before any JTC command was sent. The original vendor checked-command guard refused ROS CDR byte inequality. Diagnostics prove unchanged numeric/model/constraints/request and equal deserialized Goal fields, but repeated serialize_message calls differ in padding. This guard was not bypassed. No scan frames or WeldingPath results were acquired. Upstream must fix stable command identity across sealing, optical proof and replay before repeating physical sensing. See HONGIK_PATCH_REQUEST.md in the evidence folder.
