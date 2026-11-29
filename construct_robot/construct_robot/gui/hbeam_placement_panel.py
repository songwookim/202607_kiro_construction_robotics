"""H-BEAM PARAMS controls for workpiece placement and scan postures."""

import math
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from construct_robot.application import hbeam_backing_fit as fit_mod
from construct_robot.application import hbeam_sense_poses as sp


SCAN_POSTURE_LABELS = {"reference": "기준 자세 (i)", "start": "시작 자세 (S)", "end": "끝 자세 (E)"}


def _v5_robot():
    """The hongik_v5 URDF (root element) of this cell."""
    name = Path("urdf_0528") / "construct_robot_0528_hongik_v5.urdf"
    candidates = [Path.home() / ".local/share/construct_robot_ros2/hongik_v5_models/construct_description/share"
                  / "construct_description" / name,
                  Path(__file__).resolve().parents[3] / "construct_description" / name]
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates.append(Path(get_package_share_directory("construct_description")) / name)
    except Exception:
        pass
    for path in candidates:
        if path.is_file():
            return ET.parse(path).getroot()
    raise ValueError("hongik_v5 URDF not found: " + ", ".join(str(p) for p in candidates))


def _world_from_base():
    """World <- robot_base_link of the v5 model (a fixed chain)."""
    from construct_robot.core.hbeam_placement import BASE_FRAME, fixed_transform
    return fixed_transform(_v5_robot(), "World", BASE_FRAME)


class HBeamPlacementPanel:
    def __init__(self, host, parent):
        self.host = host
        self.fit = None
        self.touches = None
        self.stickout_mm = None
        self.status = tk.StringVar(value="")
        box = ttk.LabelFrame(parent, text="H형강 위치 캘리브레이션 · 백킹재 (I/O/J) + 보 오른쪽 끝 (K/L)", padding=6)
        box.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(box, wraplength=1000, justify=tk.LEFT, foreground="#5f6368", text=(
            "Welding · 1G에서 와이어로 찍기 - 1G 그루브 백킹재(20 × 240 mm) 윗면 꼭짓점: I = 로봇 쪽 · 오른쪽(오른팔 쪽), "
            "O = 로봇 쪽 · 왼쪽, J = 먼 쪽 · 오른쪽. 상부 보 플랜지 오른쪽(오른팔 쪽) 끝 꼭짓점: K = 먼 쪽, L = 로봇 쪽. "
            "와이어 끝 = TCP + 와이어 돌출(Connection) 토치 축 방향. 위치 + 기울기(6자유도); 보 끝은 실제가 모델보다 "
            "길이 방향으로 다를 수 있어 폭 / 높이 방향만 씀. 로봇은 움직이지 않음. 적용 후 전체 스택 재시작 시 "
            "MoveIt / RViz / TF에 반영.")).pack(anchor=tk.W)
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(row, text="위치 계산 (I/O/J + K/L)", command=self.compute).pack(side=tk.LEFT, padx=(0, 6))
        self.apply_button = ttk.Button(row, text="배치 적용 (재시작 필요)", command=self.apply, state=tk.DISABLED)
        self.apply_button.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(box, textvariable=self.status, wraplength=1000, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))

    def compute(self):
        from datetime import datetime
        from construct_robot.application import tcp_calibration
        from construct_robot.application.welding_tasks import task_config_directory
        self.fit = None
        self.apply_button.configure(state=tk.DISABLED)
        try:
            doc = tcp_calibration.load_offset_doc() or {}
            self.stickout_mm = float(doc.get("stickout_mm") or fit_mod.DEFAULT_STICKOUT_MM)
            self.touches = fit_mod.taught_touches(task_config_directory("1G"), self.stickout_mm, _world_from_base())
            fit = fit_mod.fit_rigid(self.touches)
        except (OSError, ValueError, KeyError) as error:
            self.status.set(f"ERROR · H형강 위치 계산: {error}")
            self.host.error(f"H-beam placement · {error}")
            return
        current = None
        try:
            import yaml
            path = fit_mod.default_placement_path()
            current = fit_mod.placement_translation_yaw(yaml.safe_load(path.read_text())) if path.is_file() else None
        except (OSError, ValueError):
            pass
        stamps = ", ".join(
            f"{k} {datetime.fromtimestamp(t['stamp']):%H:%M:%S}" if t.get("stamp") else f"{k} -"
            for k, t in self.touches.items())
        change = ""
        if current is not None:
            d = np.asarray(fit["translation_mm"]) - np.asarray(current[0])
            change = (f" · 지금 배치 대비 Δ({', '.join(f'{v:+.1f}' for v in d)}) mm, "
                      f"yaw {((fit['yaw_deg'] - current[1] + 180) % 360) - 180:+.2f}°")
        text = (f"H형강 위치 (robot_base) ({', '.join(f'{v:.1f}' for v in fit['translation_mm'])}) mm, roll / pitch / "
                f"yaw ({', '.join(f'{v:.2f}' for v in fit['rpy_deg'])})° (기울기 {fit['tilt_deg']:.2f}°){change} · 잔차 "
                + ", ".join(f"{k} {v:.1f}" for k, v in fit["residual_mm"].items()) + " mm · 보 끝 길이 방향 모델 대비 "
                + ", ".join(f"{k} {v:+.1f}" for k, v in fit["far_along_mm"].items()) + " mm · 찍은 크기 "
                + ", ".join(f"{k} {v:.1f}" for k, v in fit["sizes_mm"].items())
                + f" mm · 와이어 돌출 {self.stickout_mm:g} mm · 찍은 시각 {stamps}")
        if fit["reasons"]:
            self.status.set("ERROR · " + text + " · " + " / ".join(fit["reasons"]))
            self.host.error("H-beam placement · " + " / ".join(fit["reasons"]))
            return
        self.fit = fit
        self.apply_button.configure(state=tk.NORMAL)
        self.status.set(text + " · '배치 적용'으로 저장")
        self.host.log(f"H-beam placement · computed · {text}")

    def apply(self):
        if self.fit is None:
            return
        if not messagebox.askyesno("H형강 배치 적용", (
                "계산한 H형강 위치를 사이트 배치 파일에 저장합니다 (이전 파일은 옆에 백업). 전체 스택을 다시 시작해야 "
                "MoveIt 충돌 모델 / RViz / TF에 반영됩니다. 적용할까요?"), parent=self.host.root):
            return
        try:
            path, backup = fit_mod.apply_fit(self.fit, self.touches, self.stickout_mm)
        except (OSError, ValueError) as error:
            self.status.set(f"ERROR · H형강 배치 적용: {error}")
            self.host.error(f"H-beam placement · {error}")
            return
        self.apply_button.configure(state=tk.DISABLED)
        self.status.set(f"적용됨: {path} (이전: {backup.name if backup else '-'}) · 전체 스택 재시작 필요")
        self.host.log(f"H-beam placement · applied to {path} (previous {backup}) · restart the stack")


class HBeamSensePosePanel:
    """Store both scan teaches and use the shared right-arm recall path."""

    MAX_JOINT_MOVE_DEG = 60.0

    def __init__(self, host, parent, web_parent):
        self.host = host
        self.busy = False
        self.status = tk.StringVar(value="")
        self.saved_rows = {}
        self.saved_status = {}
        for position, page in (("1G", parent), ("3G", web_parent)):
            self._build_saved(page, position)
        box = ttk.LabelFrame(parent, text="H형강 센싱 교시 자세 (상부 플랜지 1G) · 배치 기준 계산", padding=6)
        box.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(box, wraplength=1000, justify=tk.LEFT, foreground="#5f6368", text=(
            "적용된 H형강 배치에서 그루브 양 끝(25 mm 안쪽)에 레이저 중심이 오도록, 센싱 세션의 기준 교시(top_flange "
            "kiro_teach.yaml)와 같은 스캐너 방향으로 위치만 옮긴 자세. 충돌 없는 IK(기준 자세 seed) → 확인 → MoveIt 관절 "
            "계획(충돌 검사)으로 이동. 도착 후 H형강 센싱 탭에서 레이저를 켜고 s / e 키로 교시.")).pack(anchor=tk.W)
        row = ttk.Frame(box)
        row.pack(fill=tk.X, pady=(4, 0))
        ttk.Button(row, text="s 자세로 이동 · 로봇 쪽 끝 (ROBOT MOVES)",
                   command=lambda: self.go("s")).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(row, text="e 자세로 이동 · 먼 쪽 끝 (ROBOT MOVES)",
                   command=lambda: self.go("e")).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(box, textvariable=self.status, wraplength=1000, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))

    def _build_saved(self, parent, position):
        first = next(iter(parent.pack_slaves()), None)
        box = ttk.LabelFrame(parent, text=f"저장된 스캔 자세 ({position})", padding=6)
        box.pack(fill=tk.X, pady=(0, 6), before=first)
        ttk.Button(box, text="센싱 교시 자세 가져와 저장", command=lambda: self.save_teach(position)).pack(anchor=tk.W)
        rows = self.saved_rows[position] = {}
        for role, label in SCAN_POSTURE_LABELS.items():
            row = ttk.Frame(box)
            row.pack(fill=tk.X, pady=(2, 0))
            button = ttk.Button(row, text=f"{label} 이동", command=lambda key=role: self.go_saved(position, key))
            button.pack(side=tk.LEFT, padx=(0, 6))
            ttk.Button(row, text="현재 자세로 지정",
                       command=lambda key=role: self.set_current(position, key)).pack(side=tk.LEFT, padx=(0, 6))
            joints = tk.StringVar(master=box)
            ttk.Label(row, textvariable=joints).pack(side=tk.LEFT)
            rows[role] = (button, joints)
        self.saved_status[position] = status = tk.StringVar(master=box)
        ttk.Label(box, textvariable=status, wraplength=1000, justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))
        self._show_saved(position)

    @staticmethod
    def _joint_degrees(joints):
        return ", ".join(f"{math.degrees(v):.2f}" for v in joints)

    def _show_saved(self, position):
        status = self.saved_status[position]
        try:
            doc = sp.load_scan_postures(position)
        except (OSError, ValueError, yaml.YAMLError) as error:
            for button, joints in self.saved_rows[position].values():
                button.configure(state=tk.DISABLED)
                joints.set("미저장")
            status.set("센싱 교시를 저장한 뒤 가져오세요." if isinstance(error, FileNotFoundError) else str(error))
            return
        for role, (button, joints) in self.saved_rows[position].items():
            saved = doc["poses"][role]["joint_state"]["positions_rad"]
            joints.set(f"J1–J6 ({self._joint_degrees(saved)})°")
            button.configure(state=tk.NORMAL)
        warning = " · 교시 판면 법선 미검출" if not doc.get("plate_normal_measured") else ""
        status.set(f"{position} 교시 {doc['teach_time']} 저장됨{warning}")

    def set_current(self, position, role):
        """The robot's measured right-arm joints become this scan posture (no motion)."""
        status = self.saved_status[position]
        node = self.host.node
        names = [f"right_manipulator_joint{i}" for i in range(1, 7)]
        received = getattr(node, "last_measured_joints_at", {}).get("right")
        try:
            joints = [float(node.latest_joint_positions[name]) for name in names]
        except (KeyError, TypeError, ValueError):
            joints = None
        if joints is None or received is None or time.monotonic() - received > 0.5:
            status.set(f"ERROR · {position} 스캔 자세 지정: 오른팔 관절값이 최신이 아닙니다 (연결 확인)")
            return
        label = f"{position} 스캔 {SCAN_POSTURE_LABELS[role]}"
        if not messagebox.askyesno("H형강 스캔 자세 지정", f"현재 자세를 {label}로 저장할까요?\n관절 "
                                   f"({self._joint_degrees(joints)})°", parent=self.host.root):
            return
        try:
            path = sp.set_scan_posture(position, role, names, joints, source="current robot posture (GUI)")
        except (OSError, ValueError, yaml.YAMLError) as error:
            status.set(f"ERROR · {label} 저장 실패 · {error}")
            return
        self._show_saved(position)
        status.set(f"{label} 지정됨 · {path.name} · " + status.get())
        self.host.log(f"H-beam {position} scan posture {role} set from the current posture · "
                      f"({self._joint_degrees(joints)}) deg · {path}")

    def _session_folder(self):
        panel = getattr(self.host, "hbeam_sensing_panel", None)
        return panel.folder.get() if panel is not None else Path.home() / "scan_data/hbeam_session"

    def save_teach(self, position):
        try:
            path = sp.save_scan_postures(self._session_folder(), position, newest_only=True)
        except (OSError, ValueError, yaml.YAMLError) as error:
            self.saved_status[position].set(f"{position} 스캔 자세 저장 실패 · {error}")
            return
        self._show_saved(position)
        self.host.log(f"H-beam {position} scan postures saved · {path}")

    def go_saved(self, position, role):
        status = self.saved_status[position]
        if blocked := self._blocked():
            status.set(blocked)
            return
        try:
            row = sp.load_scan_postures(position)["poses"][role]
        except (OSError, ValueError, yaml.YAMLError) as error:
            status.set(f"{position} 저장 자세를 읽지 못했습니다 · {error}")
            return
        state = row["joint_state"]
        label = f"{position} 스캔 {SCAN_POSTURE_LABELS[role]}"
        text = f"{label} · 관절 ({self._joint_degrees(state['positions_rad'])})°"
        self.busy = True
        if self._approved(text, status):
            self._move(f"hbeam_scan_{position.lower()}_{role}", label, text, state["names"],
                       state["positions_rad"], status)

    def _blocked(self):
        if self.busy:
            return "이미 계산 / 이동 중"
        return self._blocked_after_solve()

    def go(self, which):
        blocked = self._blocked()
        if blocked:
            self.status.set(f"ERROR · {blocked}")
            return
        self.busy = True
        self.status.set(f"{which} 자세 계산 중 (IK, 로봇 정지 상태)...")
        threading.Thread(target=self._solve, args=(which,), daemon=True).start()

    def _solve(self, which):
        from geometry_msgs.msg import Pose
        from construct_robot.core.hbeam_placement import BASE_FRAME, fixed_transform
        host = self.host
        try:
            robot = _v5_robot()
            world_base = fixed_transform(robot, "World", BASE_FRAME)
            ee_opt = np.linalg.inv(fixed_transform(robot, "right_manipulator_link6", "right_manipulator_ee_point")) @ \
                fixed_transform(robot, "right_manipulator_link6", "hongik_profiler_optical_frame")
            placement = yaml.safe_load(fit_mod.default_placement_path().read_text())
            if placement.get("placeholder"):
                raise ValueError("H형강 배치가 실측이 아님 (placeholder): 위치 캘리브레이션부터")
            base_model = np.asarray(placement["model_in_base"]["matrix"], float)
            reference, T_base_opt = sp.load_reference(self._session_folder())
            found = None
            for standoff, world_ee, hit in sp.candidate_tcp_poses(which, base_model, world_base, ee_opt, T_base_opt):
                R = world_ee[:3, :3]
                w = math.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2.0
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = (float(v) for v in world_ee[:3, 3])
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = (
                    (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w)
                resolved, _reason = host.node._solve_tcp_ik("right_manipulator", pose, reference["names"],
                                                             reference["positions"], avoid_collisions=True)
                if resolved is None:
                    continue
                q = [resolved[n] for n in reference["names"]]
                move = max(abs(a - b) for a, b in zip(q, reference["positions"]))
                if math.degrees(move) <= self.MAX_JOINT_MOVE_DEG:
                    found = (standoff, q, hit, math.degrees(move))
                    break
            if found is None:
                raise ValueError("충돌 없는 IK 해 없음 (모든 거리 후보) - 기준 교시 자세 / 배치 확인")
            standoff, q, hit, move = found
            tcp = host.node._fk_pose_for_joints("right_manipulator", reference["names"], q)
            host.post(self._confirm, which, standoff, q, hit, move, reference["names"], tcp)
        except Exception as error:
            host.post(self._done, f"ERROR · {which} 자세 계산: {error}")

    def _confirm(self, which, standoff, q, hit, move, names, tcp):
        text = (f"{which} 센싱 자세 · 레이저 목표 World ({', '.join(f'{v * 1e3:.1f}' for v in hit)}) mm · 거리 "
                f"{standoff * 1e3:.0f} mm · 관절 ({', '.join(f'{math.degrees(v):.1f}' for v in q)})° · 기준 자세에서 최대 "
                f"{move:.1f}°")
        if self._approved(text, self.status):
            self._move(f"hbeam_sense_{which}", f"H-beam sense {which}", text, names, q, self.status, tcp=tcp,
                       arrival=f" · H형강 센싱 탭에서 레이저를 켜고 {which} 키로 교시")

    def _approved(self, text, status):
        blocked = self._blocked_after_solve()
        if not blocked and messagebox.askyesno(
            "H형강 센싱 자세로 이동", text + "\n\nMoveIt 관절 계획(충돌 검사)으로 이동합니다. 이동할까요? (ROBOT MOVES)",
            parent=self.host.root,
        ):
            blocked = self._blocked_after_solve()
            if not blocked:
                return True
        self._done(f"ERROR · {blocked}" if blocked else f"이동 취소 · {text}", status)
        return False

    def _move(self, name, label, text, names, joints, status, *, tcp=None, arrival=""):
        host = self.host
        try:
            speed = float(host.velocity_percent.get())
            if not math.isfinite(speed):
                raise ValueError("non-finite speed")
        except (ValueError, tk.TclError):
            self._done("ERROR · 유효한 이동 속도를 입력하세요", status)
            return
        scale = max(0.01, min(0.30, speed / 100.0))
        step = {"type": "named_pose", "pose_name": name, "pose_label": label,
                "planning_group": "right_manipulator", "joint_names": tuple(names), "positions": tuple(joints),
                "tcp_pose": tcp, "resolve_tcp_from_joints": tcp is None,
                "use_joint_planning": True, "velocity_scale": scale, "touch_guard": False,
                "continue_after_touch": False}
        host.log(f"H-beam sense pose · moving to {text} · velocity scale {scale:.2f} · ROBOT MOVES")
        status.set(f"이동 중 (ROBOT MOVES) · {text}")

        def worker():
            try:
                ok, result = host.node.run_sequence_named_pose(step, True)
                message = f"도착 · {text}{arrival}" if ok else f"ERROR · {label} 이동 실패 · {result}"
            except Exception as error:
                message = f"ERROR · {label} 이동 실패 · {error}"
            host.post(self._done, message, status)
        threading.Thread(target=worker, daemon=True).start()

    def _blocked_after_solve(self):
        host = self.host
        panel = getattr(host, "hbeam_sensing_panel", None)
        if (host.sequence_running or host.seam_auto_running or host.robot_power_busy or host.node.motion_requests_active()
                or host.node.precision_sensing_test.busy or (panel is not None and panel.command is not None)):
            return "진행 중인 로봇 작업이 끝난 뒤 다시 시도하세요"
        if (host.keyboard_jog_enabled.get() or host.keyboard_velocity_arm is not None
                or host.keyboard_velocity_switching):
            return "키보드 티칭을 먼저 끄세요"
        if not host.execution_allowed or not host.robot_connected.get("right", False):
            return "오른팔 연결 + 실행 허용이 필요합니다"
        return None

    def _done(self, message, status=None):
        self.busy = False
        (self.status if status is None else status).set(message)
        (self.host.error if message.startswith("ERROR") else self.host.log)(f"H-beam sense pose · {message}")
