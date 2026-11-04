# Refractory spray planner interface

Implemented here: `construct_msgs/msg/SprayPath` and `SprayPathStatus` type
definitions. Topic names below are the integration contract. Subscribers,
timed Cartesian planning, status publishers and physical spray I/O are not
implemented by this change. Existing robot/welding execution is unchanged.

| Proposed topic | Type | Publisher / consumer |
| --- | --- | --- |
| `/refractory_spray/path` | `construct_msgs/SprayPath` | External planner / GUI motion adapter |
| `/refractory_spray/planner_status` | `construct_msgs/SprayPathStatus` | External planner / GUI |
| `/refractory_spray/execution_status` | `construct_msgs/SprayPathStatus` | Motion adapter / GUI and planner |

Use reliable delivery, volatile durability and keep-last depth 1 for these
event-driven inputs, with the receiving application running before planning.
`path_id` identifies an immutable result: any geometry, timing or spray-window
change requires a new ID and invalidates the previous preview/approval.
Failure must invalidate the pending result for that request; silence or an
empty path must never select an older successful path automatically.

## Path contract

- `path_id` is nonempty and shared with every related status/error event.
- `observation_stamp` is the original sensor acquisition time, not publish time.
- `trajectory.header.frame_id` identifies the coordinate frame, normally `World`.
  Sensor-frame poses require transformation at `observation_stamp`; apply the
  rigid rotation to any supplied velocity/acceleration vectors too. Missing TF
  is an error. Do not substitute the latest transform for a moving sensor.
- `trajectory.tracked_frame` identifies the physical TCP represented by every
  pose, normally `left_manipulator_ee_point` for `left_manipulator`. Convert a
  nozzle-tip path through the calibrated nozzle-to-TCP transform if necessary.
- `trajectory.header.stamp` is zero. It does not schedule motion. An explicit
  approved execution determines the start; point `time_from_start` is relative
  to that start. The approach from the measured robot state to point 0 needs
  its own collision-checked plan; do not silently prepend it to the timed path.
- At least two finite poses, normalized nonzero quaternions, first point time
  zero, subsequent durations strictly increasing and normalized nanoseconds.
  Distances and derivatives use SI units, not mm or degrees.
- `derivative_order` is 0, 1 or 2. Zero means velocity/acceleration fields are
  ignored and reconstructed by the adapter. One makes every point's Twist
  meaningful; two also makes its Accel meaningful. An explicit zero derivative
  is a constraint, not a missing value. Validate provided derivatives against
  geometry and timing. The adapter's position/orientation interpolation must
  be specified and checked, including motion between samples.
- Input body derivatives must be converted to reference-frame derivatives
  before publication. If a time-varying coordinate frame is required, its
  motion terms need explicit treatment; the initial contract assumes a frozen
  observation transformed into the fixed planning frame.
- `spray_on_segment` has exactly N-1 entries. Entry i refers to the continuous
  interval from input point i to i+1. False intervals include deliberate
  acceleration/deceleration and transfer where appropriate. A true interval is
  a process request, never permission to turn an output on when received.

## Timing, process and approval

Generate the complete trajectory including intended lead-in/out. A fixed
speed straight section with fixed TCP orientation can have zero Cartesian
acceleration. Starting/stopping, curved sections and orientation changes
cannot be assumed to have zero acceleration; joint acceleration can be
nonzero even on a straight constant-TCP-velocity section.

The adapter must check the Cartesian process limits and joint velocity,
acceleration and jerk limits on the interpolated trajectory. Limits remain in
the robot/process configuration; the perception message cannot relax them.
`allow_retime=false` rejects unachievable timing. True permits returning a
revised trajectory and remapped process windows for preview and approval; it
never authorizes silent slowdown during spraying. Stop-required corners need
spray-OFF or an explicitly approved corner/flow policy.

Resampling or retiming must retain the correspondence from input segments to
the approved trajectory. Drive spray transitions from approved trajectory
progress with tracking checks and the process device's known response delay,
not timers from the input path. Stop, cancellation, tracking failure or a
process I/O error must request spray OFF. Readback/acknowledgment, I/O mapping,
lead/lag compensation and speed tolerances must be configured before enabling
physical spray. The physical backend is intentionally not selected here.

The current `CartesianPath.action` accepts poses and speed but no external
point timing. Passing only the poses into it discards the new timing contract.
Do not claim this new interface is integrated until its timed-path adapter and
process execution are implemented and verified.

## Error reporting and Rainbow feedback

Report `state=FAILED`, a nonzero `error_code`, a readable `error_message`, the
same `path_id`, and `waypoint_index` when a particular input point failed.
For example, `TIMING_UNACHIEVABLE` should explain which bound and segment made
the requested timing impossible. `source` identifies the reporting component.
Preserve raw driver/vendor error identifiers and text in `hardware_error_*`
when available; do not invent a numeric hardware code from an unrelated flag.

In the checked-out Rainbow implementation:

- `RBPodoHardwareInterface::read()` exposes joint position and effort states,
  not measured joint/TCP velocity or acceleration state interfaces.
- The active arm JTCs claim position commands. `Robot::write_once_joint_positions()`
  calls `move_servo_j` with position, period/filter/gain parameters, rather than
  forwarding a Cartesian acceleration field to `move_l`.
- `/left_rbpodo_hardware/system_state` carries `time`, `jnt_ref`, `jnt_ang`,
  `tcp_ref`, `tcp_pos`, `default_speed`, and operational/error flags. The
  corresponding right-arm topic has the same layout. TCP translation is in m,
  orientation in Euler angles in rad. These poses use the controller's base
  and configured TCP; verify their calibration against the URDF planning TCP.
- Speed/acceleration can be estimated from fresh timed position samples.
  Deduplicate repeated controller timestamps, handle resets/stale feedback,
  and state the differentiation/filter method. They are estimates, not native
  measured acceleration channels. Reference and measured poses must not be
  confused; actual TCP speed can also be estimated through joint-name-resolved
  FK and the existing TF recorder.
- `/left_rbpodo_hardware/response` (`rbpodo_msgs/Response`) carries the original
  command-response `type`, `category`, `msg` and decoded `error`. Preserve the
  original code/text when adapting this to execution status. The right-arm
  equivalent uses `/right_rbpodo_hardware/response`.

This feedback supports monitoring and fault reporting; it does not by itself
prove the robot can meet an arbitrary externally supplied timing profile.
