# 홍익 H형강 센싱

## GUI

기존 `weld_action_gui.launch.py`로 실행한 GUI의 **TASK → 홍익 H형강 센싱** 탭에서 작업 폴더와 상부 플랜지(1G) 또는 웨브(3G)를 선택합니다. `hongik_v5`와 홍익 설치본을 사용하는 기본 런치는 기존 작업 탭과 H형강 서버를 함께 시작합니다.

```bash
ros2 launch construct_robot weld_action_gui.launch.py
```

`hbeam_sensing:=simulation`은 같은 GUI를 가상 제어기로 실행합니다. 교시 파일의 기준 자세에서 가상 팔을 시작하려면 `hbeam_mock_reference:=<cell_reference_posture.yaml>`을 함께 지정합니다. GUI의 MoveIt은 v5의 고정 H형강 충돌 형상을 유지하며, 센싱 경로는 측정 배치를 추가로 검사합니다. H형강 로봇 작업 중에는 전환을 잠그고 단계가 끝나면 다른 탭을 다시 사용할 수 있습니다.

### H형강 전체 배치 캘리브레이션

두 조인트는 공통 `placement.yaml`을 배치 초기값으로 사용합니다. 기존 **다른 조인트의 배치 사용**은 먼저 계산한 조인트의 위치·자세를 다른 조인트의 초기값으로 재사용하는 기능이었습니다.

1. **H형강 위치·자세 캘리브레이션**의 A~D에 해당하는 실제 CAD 모서리에 와이어 끝을 차례로 댑니다. 팔을 멈춘 뒤 각 점의 **접촉 기록**을 누릅니다. 기본점에서 앞은 로봇 쪽(MODEL −Y), 기둥 바깥은 두 기둥 사이의 반대쪽입니다. 다른 모서리를 사용할 때는 해당 MODEL XYZ(mm)를 먼저 입력합니다.
2. **위치·자세 계산**으로 BASE 기준 XYZ·RPY와 각 점의 잔차를 확인합니다. 접촉점 1σ는 측정 오차 입력값이며, 기본 2 mm와 최대 잔차 3 mm는 초기 설정입니다. 실제 와이어 돌출 길이를 `hongik_wire_tip`과 맞춘 상태에서 기록합니다.
3. **실측 배치 적용**을 누르면 이전 현장 배치를 작업 폴더에 백업하고 `placement.yaml`을 저장합니다. `weld_action_gui.launch.py`를 다시 실행하면 보정된 위치에 v5의 H형강 형상과 충돌 모델이 표시됩니다. 각 조인트의 **배치 계산**을 다시 눌러 스캔 입력에 적용합니다. 새 캘리브레이션을 시작할 때는 새 작업 폴더를 사용합니다.

### 조인트별 센싱

1. **레이저 교시 및 시험체 배치**에서 교시 세션을 열고, 기존 오른팔 Keyboard Teaching으로 자세를 맞추면서 기준 자세·레이저 시작점·끝점을 기록합니다. 교시 저장 후 배치를 계산합니다.
2. **왕복 스캔 및 끝점 추정**에서 Keyboard Teaching을 끄고 **스캔 수집**을 누릅니다. 전체 승인 대기가 표시되면 RViz에서 진입부터 왕복 스캔과 후퇴까지의 경로를 확인하고 **현재 이동 승인 (RUN)**을 한 번 누릅니다. 이동 없이 경로만 보려면 **스캔 계획**을 사용합니다. 수집 결과를 선택해 **끝점 계산**을 눌러 S/E 좌표를 얻습니다.
3. **두 끝점 터치 보정**에서 와이어를 두 접촉 위치에 작업자가 가져가 각각 정지 상태에서 기록합니다. 한쪽 끝만 관측되고 설계 길이가 고정된 경우, 관측 끝을 기준으로 다른 끝을 추정합니다. 계산된 보정은 같은 조인트와 스캔 조건을 만족하는 이후 스캔에 자동으로 적용됩니다. 새 보정을 계산하면 최신 값을 사용하고, 탭에 적용 보정의 원본 스캔과 XYZ를 표시합니다.
4. **보정 위치 접근 및 복귀**에서 목표와 정지 거리를 지정합니다. 접근·복귀 계획을 먼저 확인하고 실행 시 이동마다 **현재 이동 승인 (RUN)**을 누릅니다. **현재 단계 중지**와 GUI 공통 STOP 버튼으로 작업을 중지할 수 있습니다.

### 3G 용접 기준

**H-BEAM PARAMS → H-beam 3G**의 P1 Root와 P2 Cap은 2026-11-23 16:00, 16:27 용접 기록의 조건과 각 패스의 교시 자세를 사용합니다. 기준 파일에는 작업자가 찍은 시작·끝 TCP, 실제 용접 궤적의 시작·끝 TCP, 원본 로그 위치와 해시가 있습니다. [3G 기준 파일](../construct_description/config/hbeam_3g_weld_references.yaml)

웨브의 **끝점 계산**은 새 스캔의 E 위치와 홈 방향을 11:59 기준 스캔과 비교합니다. `ends/weld_reference_comparison.json`에 용접선 방향·가로·법선 이동과 새 배치에서의 P1/P2 시작·끝 TCP 후보를 저장합니다. 기준 스캔과 두 용접 사이에 시편을 다시 끼웠을 수 있으므로, 계산 결과를 검토하고 실제 접촉점에서 확인한 뒤 위치 보정에 사용합니다.

## CLI

홍익 전달본 `01659f8e`의 상부 플랜지(1G)와 웨브(3G) 교시, 배치, 스캔·끝점 추정, 터치 보정, 접근·복귀를 `tools/hbeam`으로 실행합니다.
H형강 전용 ROS 환경의 기본 도메인은 `81`입니다. 같은 세션의 모든 터미널에서 도메인이 같아야 합니다. `HONGIK_HBEAM_DOMAIN`으로 바꿀 수 있습니다.

```bash
cd ~/ros2_ws/src/construct_robot_ros2
./tools/hbeam prepare
./tools/hbeam start
```

`start`의 기본값은 가상 하드웨어입니다. 가상 모드에서 `start`와 `teach`는 `127.0.0.1`을 사용합니다. 가상 스캔으로 프로파일을 수집하려면 루프백에 센서 모사 장치가 필요합니다. `--sensor-ip` 또는 `--sensor-port`를 지정한다면 두 명령에 같은 값을 전달합니다. `--rviz`로 작업 장면을 볼 수 있습니다. `start --mode real`은 실제 제어기에 연결합니다.
기존 교시 기록이 있으면 `start --mock-reference <cell_reference_posture.yaml>`로 가상 팔을 같은 자세에서 시작할 수 있습니다. 실기에서는 기존 GUI/MoveIt 제어 스택을 종료한 뒤 전용 스택을 시작합니다.
센싱 전용 MoveIt에서는 URDF의 `hongik_hbeam_link` 좌표계를 사용하며, 스캔·접근 시 충돌 형상은 배치된 H형강 설계 모델로 구성합니다.

현장 설정은 `~/.local/share/construct_robot_ros2/hongik_hbeam_01659f8/kiro_site/`에 있습니다. `prepare`는 편집한 입력을 보존하고, 반영된 `platform.yaml`과 조인트별 프로그램을 다시 만듭니다.

| 파일 | 입력 |
| --- | --- |
| `placement.yaml` | `robot_base_link` 기준 실측 시험체 자세와 오차. 초깃값은 v5의 공칭 배치이며 `placeholder: true`입니다. |
| `eoat2_mount.yaml` | EOAT2의 실측 hand-eye. 초깃값은 전달본의 공칭 변환입니다. |
| `wire_tip_offset.yaml` | v5 기준 와이어 18 mm. 변경 시 URDF의 와이어 형상과 두 끝점 프레임도 맞춥니다. |
| `arrival.yaml` | 현장 접근 자세와 노즐 거리. 초깃값은 홍익 연구실 자세입니다. |
| `kiro_setup_hbeam.yaml` | 설계 모델과 주변 지그·설비의 충돌 형상. |
| `site.yaml` | 필요 시 `sensor_ip`, `scan_standoff_mm`를 지정합니다. v5 가상 검증에서 사용한 스캔 거리 요청값은 360 mm입니다. 계획기가 배치·시야·간섭 검사에 맞는 거리를 선택합니다. |

현장 입력을 바꾼 뒤 `prepare`를 실행하고 센싱 서버를 다시 시작합니다. 두 조인트는 같은 세션 폴더 아래에 따로 기록합니다.

```bash
HB=~/ros2_ws/src/construct_robot_ros2/tools/hbeam
J=top_flange  # 또는 web
W="$HOME/scan_data/hbeam_session/$J"

"$HB" teach --joint "$J" --dir "$W"
"$HB" place --joint "$J" --teach "$W/kiro_teach.yaml" --out "$W"
"$HB" run --joint "$J" --global-input "$W/global_input_$J.json" \
  --out-root "$W/runs" --cell-reference "$W/cell_reference_posture.yaml"
```

교시에서는 케이블을 풀어 놓은 기준 자세를 `i`로 기록하고, 레이저 선이 조인트를 가로지르는 양끝 부근에서 `s`, `e`를 기록한 후 `q`로 저장합니다. 같은 시험체의 두 번째 조인트를 배치할 때는 `place --body-from`으로 첫 조인트의 `global_input`을 지정할 수 있습니다.
교시의 레이저 단면 검사는 H형강 설계 모델에서 선택한 조인트의 홈 형상을 읽습니다.

`run`, `arrive`, `leave`는 기본적으로 계획만 검사합니다. `--execute`로 요청한 이동은 기본적으로 각 구간을 승인합니다. 실제 장비에서 세 명령을 사용할 때는 `--expected-mode real`도 지정합니다.

GUI의 **스캔 수집**은 접근부터 왕복 스캔과 후퇴까지 검사한 경로를 RViz에 표시합니다. 전체 경로를 확인한 뒤 **RUN**을 한 번 누르면 이 구간들을 이어서 실행합니다. 각 구간은 실행 직전에 MoveIt 검사를 다시 거치며, 직선 이동 중에는 레이저 정지 기능이 작동합니다. CLI에서는 `run --execute --capture-only --confirm once`로 동일한 승인을 사용할 수 있습니다. 수집 기록의 끝점은 `estimate --result "$W/runs" --cell-reference "$W/cell_reference_posture.yaml"`로 계산할 수 있습니다.

스캔 후 양끝을 실제로 접촉한 자세를 각각 기록합니다. `record-touch`는 호출 시점의 신선한 관절 상태와 로봇 모델로 TCP를 계산하며, 접촉 이벤트를 직접 감지하지는 않습니다.

```bash
# 각 위치에서 와이어를 작업자가 접촉시킨 상태로 명령을 한 번씩 실행합니다.
"$HB" record-touch --records "$W/touches.yaml" --label end_a
"$HB" record-touch --records "$W/touches.yaml" --label end_b
"$HB" touch --joint "$J" --result "$W/runs" --records "$W/touches.yaml" \
  --labels end_a end_b --out "$W/touch/correction.json"
"$HB" arrive --result "$W/runs" --node start --point groove_top \
  --correction "$W/touch/correction.json" --cell-reference "$W/cell_reference_posture.yaml" \
  --stop-short-mm 20 --out "$W/arrive/start_check"
```

실제로 접근한 뒤에는 그 접근 기록을 `leave --arrive <접근 결과 폴더> --cell-reference "$W/cell_reference_posture.yaml"`로 지정합니다.
터치 보정은 기록된 조인트·와이어·로봇 모델·스캔 시야에 묶입니다. 접근 자세를 바꿨다면 새 자세에서 터치 보정을 다시 만듭니다.

배포 소스는 `~/.local/share/construct_robot_ros2/hongik_hbeam_01659f8/src/`에 있습니다. 접근 IK는 KIRO URDF의 관절축에 맞춰 MoveIt으로 계산하며, 홍익의 접근·하강·복귀 충돌 검사를 거칩니다. 교시와 접근 변경은 설치본 옆 어댑터에 적용합니다. [교시 패치](../tools/hongik_hbeam_kiro_teach.patch), [KIRO IK 패치](../tools/hongik_hbeam_kiro_ik.patch)
