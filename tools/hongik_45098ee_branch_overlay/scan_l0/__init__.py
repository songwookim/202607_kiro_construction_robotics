"""scan_l0 — 순수 Python (ROS 없음) 스캔 오케스트레이션: 6-axis arm + VC nano 3D-Z 그루브 자동 교시.

의존: scan_core (ScanJob/Calib/path_gen/reconstruct/quality/trajectory), vc3dz_driver (VC3DZClient, INIT_STANDARD; import 만),
      scan_core also provides the shared motion result / settings types, the keyboard kill switch and the URDF chain.
로봇 플랫폼은 MoveIt 어댑터 (hongik_scan_ros.moveit_adapter) 를 ROS 서버가 만들어 ScanSession 으로 넘긴다 (모든 이동은
MoveIt). 시험은 같은 포트의 가상 팔 (tests/sim_arm.py).

모듈
  config        설정 YAML(hongik_scan_ros/config/*.yaml, ros__parameters) → Settings, 캘리브 YAML → Calib, 작업(job) YAML 입출력
  ports         플랫폼 포트 (PoseSource / MotionBackend / StopLatch / PlatformGates / RobotPlatform)
  session       SensorSession (녹화 스레드), ScanSession (로봇 플랫폼 + 센서)
  teach         현재 자세 + 라이브 프로파일 중앙 z → 판 표면 점
  planning      로컬 이동 계획 (포락선 검사)
  executor      구간 실행·센서 도우미
  sensor_guard  스트리밍 중 기울기 인지 안전 감시 (SensorGuard: G0~G4 → StopLatch)
  acquisition   범용 시작의 순수 기하 (착점 → 법선 추정·바닥)
  scan_back_forth / pass_plan_dry_run (+ the lab end-touch module)   서버의 ScanBackForth · PassPlanDryRun 실행
"""
# The package-level names below resolve on first use (PEP 562): importing one submodule (e.g. scan_l0.config in a client process)
# loads only that module. Same objects, same names.
_LAZY = {"DEFAULT_CALIB": "config", "Settings": "config", "job_from_settings": "config",
         "load_calib": "config", "load_job": "config", "load_settings": "config", "save_job": "config",
         "ScanRunResult": "executor"}
__all__ = sorted(_LAZY)


def __getattr__(name):
    mod = _LAZY.get(name)
    if mod is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(f"{__name__}.{mod}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))

__version__ = "0.3.0"

# This overlay changes only scan_back_forth and its candidate filter.
# All other submodules come from the explicitly selected, pinned deployment.
import os as _os
from pathlib import Path as _Path
_base = _Path(_os.environ["HONGIK_FS_SOURCE_ROOT"]) / "scan_stack/scan_l0/scan_l0"
if not _base.is_dir():
    raise ImportError("45098ee source package unavailable")
__path__.append(str(_base))

import hashlib as _hashlib
if _hashlib.sha256((_base / "scan_back_forth.py").read_bytes()).hexdigest() != '5046f260681379c29abe126ccb7ddc567e432945c0f8ed5e3a656504cb21f6c0':
    raise ImportError("Branch overlay requires the exact reviewed 45098ee source")
