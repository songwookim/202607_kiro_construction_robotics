# Hongik v5 — EOAT2 + H형강

`construct_robot_0528_hongik_v5.urdf`는 현재 로컬 v4를 기준으로
`HONGIK_TO_KIRO_01659f8.zip`의 EOAT2와 최종 시험체 CAD를 반영한 모델입니다.
전달본 URDF 전체를 덮어쓰지 않고 EOAT 변경분만 적용했습니다.
원본 v4와 실행 기본 모델(`hongik_v4`)은 유지됩니다.

- EOAT: DIVUS EOAT Bracket ver2.0. 시각 mesh와 부품별 충돌 mesh를 함께 사용합니다.
- 먼지집판: 두께 5 mm. EOAT 기준 Z=55 mm에서 브라켓 평판에, Z=60 mm에서
  스캐너 받침면에 맞닿습니다. 두 원형 돌기는 판 안에 들어갑니다.
- TCP: `hongik_eoat_base_link` 기준 `(-0.237302, 0.000250, 0.426251)` m.
- 와이어: 공칭 길이 18 mm, 지름 1.2 mm. `hongik_wire_tip`과
  `hongik_weld_link`는 TCP +Z 18 mm에 있습니다. 실측 후 와이어 visual/collision,
  두 끝점 프레임, 현장 wire calibration을 함께 수정해야 합니다.
  접촉팁 끝면인 TCP 자체는 유지됩니다. 원본 시각 STL의 20 mm 와이어 48개
  삼각형을 제거한 `eoat2_visual_no_wire.STL`을 사용하고, 와이어 링크에
  18 mm visual/collision 원통을 둡니다. 먼지집판은 시각·충돌 STL에서 분리해
  URDF의 브라켓 링크에 상자로 정의했습니다. 원본 STL과 반입 해시는 보존했습니다.
- 시험체: `hbeam_final_20261106`의 26개 STL과 볼트 구성품 28개 box.
  STL은 STEP 좌표의 mm 단위이므로 `scale="0.001 0.001 0.001"`을 적용했습니다.
  볼트 box와 EOAT mesh는 m 단위입니다. 캐스터는 전달 자료에 없습니다.
- 1G 상부 플랜지: 베벨 용접판과 이어지는 플랜지의 상면을 MODEL Z=1013 mm로
  맞췄습니다. 용접판과 백킹재는 각각 10 mm이며 MODEL Z=1003 mm에서 맞닿습니다.
- 최종 CAD 외곽 치수: 1.030 × 0.800 × 1.516 m. 홈, 백킹재, 전단판을 포함합니다.

## 배치

사용자가 선택한 **기존 v4 작업물 자리**에 바닥과 XY 중심을 맞춰 배치했습니다.
전달 자료의 가상 시험용 `placement.yaml`은 사용하지 않았습니다.
`testbed_link`는 기존 위치의 빈 좌표계이며 기존 작업물 mesh와 관성은 제거했습니다.
새 형상은 `hongik_hbeam_link`에 있습니다.

배치는 URDF의 `hongik_hbeam_joint`에서 조정합니다.

```xml
<origin xyz="0.515 0.4 0" rpy="0 0 3.141592653589793" />
```

부모는 `testbed_link`입니다. `base_link` 기준 MODEL 원점은
`(0.520744, -1.55, 0)` m, yaw 180°입니다.
MODEL 원점은 높은 기둥 받침판의 모서리이고, 빔은 MODEL +X,
전단판은 MODEL +Y에 있습니다. 로봇은 MODEL −Y 쪽에서 접근합니다.
현장 실측 배치와 와이어·hand-eye 보정은 별도로 필요합니다.

## MoveIt 선택

현재 PC의 ROS Humble, 작업공간, 별도 v5 모델 설치 환경을 순서대로 불러옵니다.
새 터미널에서 다음을 한 번 실행하면 `sb`와 `gui`를 사용할 수 있습니다.

```bash
source ~/ros2_ws/src/construct_robot_ros2/setup_env.bash
gui
```

어느 디렉터리에서든 `~/ros2_ws/src/construct_robot_ros2/tools/gui`를 직접 실행할 수도 있습니다.
환경 스크립트는 CAN 설정을 바꾸거나 로봇 노드를 시작하지 않습니다.

v5 전용 xacro와 SRDF를 `robot_model:=hongik_v5`로 함께 선택합니다.
설치에 반영된 뒤 가상 하드웨어로 확인하는 예:

```bash
ros2 launch construct_moveit_config moveit.launch.py \
  robot_model:=hongik_v5 execute_motion:=false \
  use_fake_left_hardware:=true use_fake_right_hardware:=true \
  use_fake_head_hardware:=true
```

SRDF에는 전달 자료의 고정 EOAT/link6 충돌 제외 28쌍을 적용했습니다.
형상이 바뀐 EOAT와 기존 작업물의 예전 충돌 제외 항목은 승계하지 않았습니다.
케이블 대 link4/link5 및 H형강 대 로봇 충돌 검사는 유지됩니다.

이 모델은 H형강을 URDF에 고정한 구성입니다. 전달 자료의 `lab_hbeam` 흐름은
H형강을 측정 위치에 따라 planning scene에 별도로 삽입합니다.
센싱 전용 실행에서는 v5의 고정 형상 대신 측정한 위치의 형상을 사용합니다.
교시·스캔·터치 보정·접근/복귀 명령은 [홍익 H형강 센싱 CLI](../../docs/HONGIK_HBEAM.md)에 정리했습니다.

원본 해시, 반입 mesh 해시, 배치 가정과 변경 내역은
`../config/hongik_v5_model.json`에 기록했습니다.

## 검증 (2026-11-22)

- `check_urdf`: 원본 URDF와 가상 하드웨어 xacro 확장본 파싱 성공.
- `MoveItConfigsBuilder`: v5 URDF/SRDF 이름 일치, 세 하드웨어 모두 mock 구성 확인.
- 초기 v5 모델의 MoveIt PlanningScene/FCL: H형강 충돌 형상 54개 로드, 오른팔 그룹 검사에서
  비간섭 자세와 EOAT scanner–형강 간섭 자세를 모두 검출했습니다. 실제 로봇은 구동하지 않았습니다.
- 18 mm 수정 후: 원본/xacro 확장본 파싱 및 아래 두 파일의 10개 검사를 통과했습니다.
  기존 v4의 `test_active_robot_tree_and_srdf_references_are_consistent[v4]` 1개는 제외했습니다.
  이 검사는 URDF에서 주석 처리된 `hongik_torch_cable`을 v4 SRDF가 참조해
  초기 검증에서 실패한 항목입니다. v4 파일은 이번 작업에서 수정하지 않았습니다.

```bash
source /opt/ros/humble/setup.bash
PYTHONNOUSERSITE=1 OPENBLAS_NUM_THREADS=1 /usr/bin/python3 -m pytest -q \
  construct_robot/test/test_hongik_tool_frames.py \
  construct_robot/test/test_hongik_v5_model.py \
  -k 'not (references_are_consistent and v4)'
```
