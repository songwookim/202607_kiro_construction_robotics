from pathlib import Path
import json,csv,hashlib,shutil
import numpy as np,yaml
from construct_robot.io.teaching_yaml import read_pass_teaching_reference
RUN=Path('/home/irs/hongik_fine_sensing_b1d13be/runs/20261106_131313_196_ps');K=RUN/'kiro';W=RUN/'calibration_review';OUT=Path('/home/irs/ros2_ws/weld_feedback/scan_four_pass_hongik_b1d13be_20261106_131313_calibration_review');cap=json.loads((RUN/'capture.json').read_text());log=json.loads((Path(cap['out_dir'])/'run_log.json').read_text());e=json.loads((RUN/'ends/end_estimate.json').read_text());new=json.loads((W/'ends/end_estimate.json').read_text());audit=json.loads((W/'calibration_audit.json').read_text());poses=json.loads((OUT/'pose_comparison.json').read_text());ik=json.loads((OUT/'endpoint_ik_review.json').read_text());result=json.loads(Path('/home/irs/Downloads/hongik_run_b1d13be_184mm_retry_20261106/sensing_result.json').read_text())
for k in range(1,5):
 d=read_pass_teaching_reference(OUT/f'pass_{k}.yaml',k);assert d['requires_ik'];assert all(len(v[0])==6 for v in d['joint_states'].values())
assert all(r['acceptable_endpoint_seed'] for r in ik['records'])
rows=[]
def row(level,stage,seconds,note=''):rows.append({'level':level,'stage':stage,'seconds':float(seconds),'note':note})
row('TOTAL','PrecisionSensing action',result['elapsed_s'],'Original actual run. Nested rows must not be summed again.')
for stage,secs in [('case generation',1.37),('capture action including ROS overhead',47.50),('estimator subprocess',52.08),('KIRO export',.25)]:row('TOP',stage,secs,'From server computation times log; rounded')
ts=log['timing_split'];row('CAPTURE','capture server total',ts['total_s'])
for stage,key in [('actual motion','motion_s'),('sensor acquisition at rest','acquisition_s'),('planning + computation + I/O','computation_s')]:row('CAPTURE_CHILD',stage,ts[key])
for m in log['moves']:
 motion=m['motion'];secs=(motion['t_stop_ns']-motion['t_start_ns'])*1e-9;row('MOTION_CHILD',m['name'],secs,'Controller elapsed, not planned duration')
for stage in ['plan','approach_check','sensor_open','sensor_restore','retire']:
 v=ts['sections'].get(stage)
 if v:row('CAPTURE_DETAIL',stage,v['wall_s'])
t=e['timing_s']
for lg in t['legs']:
 for stage,key in [('raw loading','load_s'),('time sync + reconstruction','reconstruct_s'),('end-window selection','rows_s'),('profile fitting','fit_s')]:row('ESTIMATOR_CHILD',lg['name']+' / '+stage,lg.get(key,0))
for stage,key in [('line fusion + plate-end model','estimate_s'),('pass placement','passes_s'),('write results','write_s'),('estimator internal total','total_s')]:row('ESTIMATOR_CHILD',stage,t[key])
row('SEPARATE_OFFLINE_TRIAL','GUI calibration re-evaluation internal total',new['timing_s']['total_s'],'Separate review calculation, not part of original 101.39 s run')
for dest in [K,OUT]:
 with (dest/'PROCESS_TIMING.csv').open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=['level','stage','seconds','note']);writer.writeheader();writer.writerows(rows)
shutil.copy2(W/'calibration_audit.json',K/'CALIBRATION_REVIEW.json');shutil.copy2(OUT/'pose_comparison.json',K/'POSE_COMPARISON.json')
# Source summary that can be opened without scanning huge raw files.
review={'original_hongik_result':'SUCCESS but nominal optical mount and +Z 20mm wire model','gui_load_folder':str(OUT),'gui_loader':'read_pass_teaching_reference / construct_robot_pass_teaching_v1','loader_validation':'4/4 files pass actual parser; includes 6 poses/pass and World frame','endpoint_ik_validation':'24/24 pass, elbow_up/shoulder-, FK residual checked in current MoveIt scene','trajectory_motion_admission':False,'physical_accuracy_qualified':False,'reason':'Latest GUI hand-eye is posture-specific; this scan posture differs 55.93 degrees. Height requires start touch. Source B2 attitude differs from GUI taught attitude.','calibration_snapshot':str(OUT/'calibration_snapshot'),'nominal_files_preserved':True,'original_total_s':result['elapsed_s'],'review_offline_estimator_s':new['timing_s']['total_s'],'tcp_position_shift_range_mm':[min(r['delta_norm_mm'] for r in poses),max(r['delta_norm_mm'] for r in poses)],'pass_attitude_from_GUI_range_deg':[min(r['source_attitude_difference_from_GUI_taught_deg'] for r in poses),max(r['source_attitude_difference_from_GUI_taught_deg'] for r in poses)],'status':'REVIEW_ONLY_NOT_WELD_QUALIFIED','missing':['Optical validation at automatic Hongik scan attitude, or recapture in GUI-calibrated attitude','Physical wire-tip START/GOAL verification and start-touch height registration','Full approach/line/retreat planning admission with actual fixture geometry','Operator choice/validation of Hongik source attitudes versus GUI taught attitudes'],'no_motion_for_this_review':True}
for dest in [K,OUT]:(dest/'LOAD_REVIEW.json').write_text(json.dumps(review,indent=2))
text=f'''# 4패스 GUI 로드 검토 — 2026-11-06

현재 결론: GUI에서 Load 4 references로 불러와 검토할 파일 세트는 만들었지만, 실제 용접 위치·자세가 맞다고 확정할 근거는 부족합니다. 이 작업에서는 로봇 이동/용접/전역 보정 변경이 없습니다.

## 불러올 폴더

`{OUT}`

Welding의 4-PASS 폴더 선택란에 위 경로를 지정하고 Load 4 references를 누르십시오. 이 원본 kiro 폴더의 pass_*.yaml은 xy_endpoint_review_v1이므로 해당 로더에 직접 호환되지 않습니다. GUI 폴더는 construct_robot_pass_teaching_v1로 변환됐으며 실제 파서로 4개 모두 확인했습니다. 시작/목표 외에 시작·목표 대기(5 mm), weld_wait·weld_finish(100 mm)를 현재 GUI 정책대로 World +Z 방향으로 생성했습니다. Pass 2의 대기는 홈 중심에 맞췄습니다. 로더에서 requires_ik=True이며 기존 교시 관절을 실행 관절로 가장하지 않습니다.

원본 4패스/ends/info/npz는 보존했습니다. 별도 calibration_review 아래에서 원시 데이터의 손실 없는 사본을 만들고, 기록된 관절/시간/프로파일을 유지한 채 센서 외부변환을 교체하여 추정기를 다시 돌렸습니다. 받침 자동 생성 좌표는 보정 후 실측 끝 증거로 승격시키지 않았습니다. 양 끝은 모두 end_face 증거로 다시 추정됐습니다.

## 확인된 기존 캘리브레이션

- eoat_kiro_handeye.yaml: GUI 현장 센서 보정. 최신 13:16 I/J 보정, xyz [0.045618, 0.003226, -0.103171] m, rpy [3.11659954, -0.02107031, 1.57079633] rad.
- wire_tip_offset.yaml: 12:48 pivot 결과. TCP→와이어 끝 [7.2325, -22.7528, 29.1106] mm, 7 samples, RMS 0.610 mm. 이는 보정 샘플 잔차이며 전체 용접 위치 정확도가 아닙니다.
- handeye_reference.yaml: 특정 1G 자세에서 I/J 위치로 보정했으며 높이는 start touch에 맡긴다고 기록돼 있습니다.
- pass_orientations.yaml: GUI가 사용하는 패스별 교시 자세와 IK seed.

이 네 파일은 calibration_snapshot에 SHA와 함께 보존됐습니다. 현재 운영 보정 파일은 변경하지 않았습니다. GUI 파일의 g1 노이즈/광학 모서리 사전값은 연구실 사전값이므로 새 로봇에서 검증됐다고 가정하지 않고 원래 기록의 시간/노이즈 정책을 유지했습니다.

## 원본 결과가 현재 시스템과 다른 이유

원본 홍익 계산은 명목 장착값과 TCP + (0,0,20 mm) 모델을 썼습니다. 센서 변환의 회전 차이는 1.873°, 병진 차이 크기는 약 26 mm입니다. 보정된 와이어 벡터는 명목 벡터와 25.554 mm 다릅니다. 이 두 차이를 함께 반영한 TCP 위치는 원본보다 {review['tcp_position_shift_range_mm'][0]:.2f}~{review['tcp_position_shift_range_mm'][1]:.2f} mm 달라집니다. 세부 좌표는 pose_comparison.json / POSE_COMPARISON.json입니다.

GUI 보정 기준 TCP 자세와 이번 자동 스캔 TCP 자세의 차이는 55.934°입니다. 해당 보정은 자세별 오차가 남는다는 주석이 있고, 사용자도 별도의 홍익 자세 검증 보정은 없다고 확인했습니다. 따라서 이번 재계산은 수학적으로 적용한 후보이며 절대 정확도 검증 결과가 아닙니다. 보정 후에도 physical sigma는 null입니다.

## 자세 기준

이번 GUI 후보는 홍익 원 B2 프로그램의 작업각/진행각/롤을 새 측정 심 틀에 붙인 자세를 유지합니다. GUI I/O/P 교시 자세로 바꾸지 않았습니다. GUI 교시 자세와의 차이는 약 {review['pass_attitude_from_GUI_range_deg'][0]:.2f}~{review['pass_attitude_from_GUI_range_deg'][1]:.2f}°입니다. 이 차이는 '틀렸다'는 판정이 아니라 서로 다른 자세 기준이라는 뜻입니다. 어떤 자세로 실제 용접할지는 확인해야 합니다.

좌표계는 GUI용 pass YAML이 World[m], Hongik action/끝 추정은 robot_base_link 기준입니다. 사용된 World←base 변환은 [0,-0.5,+0.33] m이며 실행 URDF 고정 조인트에서 가져왔습니다. 보정 와이어 목표 = TCP + R @ 보정벡터 식으로 확인했습니다. 교시점은 판 상부 개구, 최종 ends는 홈 루트선 기준이므로 Z 값이 서로 다른 것은 의도된 것입니다.

## 도달 가능성 확인

24개 자세 모두 이동 없는 /compute_ik와 FK 오차 검사, elbow_up/shoulder- 분기 검사를 통과했습니다. 해결한 관절값은 seed로 저장했고 실제 로더로 재검증했습니다. endpoint_ik_review.json에 모든 결과가 있습니다. 이는 현재 MoveIt 장면의 각 점 검사입니다. 실제 지그/클램프가 모두 모델링됐거나 시작→대기→용접선→후퇴의 전체 경로가 충돌 없이 연결된다는 검증은 아닙니다. 기존 robot_start는 임의 생성하지 않았으며 사용자의 현재 셀 교시를 유지합니다. 자동 scan-weld-rescan 사이클의 GUI scan_dir 전용 후처리 형식으로 변환한 것은 아닙니다.

## 처리시간 (원래 실제 스캔 실행)

| 상위 단계 | 시간 |
|---|---:|
| 케이스·설정 생성 | 1.37 s |
| 캡처 action 전체(ROS 호출 포함) | 47.50 s |
| 끝 추정 subprocess | 52.08 s |
| KIRO 파일·결과 변환 | 0.25 s |
| 실제 action 전체 | {result['elapsed_s']:.3f} s |

상위값은 로그 반올림값이며 나머지 약 0.19 s는 action bookkeeping 등입니다.

캡처 서버 내부 43.325 s = 실제 동작 32.087 s + 정지 상태 센서 취득 0.800 s + 계획/검사/I/O 등 10.438 s. 캡처 action 47.50 s와 차이 약 4.18 s는 action 전달/서버 진입 등 바깥 오버헤드이며 동작 시간에 더하면 안 됩니다.

| 동작 | 실제 궤적 시간 |
|---|---:|
| 접근 | 11.852 s |
| 스캔 높이로 하강 | 0.813 s |
| S→E 스캔 | 9.300 s |
| E→S 스캔 | 9.310 s |
| 후퇴 | 0.812 s |

| 원본 추정기 내부 단계 | 시간 |
|---|---:|
| leg1 raw 읽기 / 재구성 / 프로파일 맞춤 | 3.433 / 0.092 / 4.388 s |
| leg2 raw 읽기 / 재구성 / 프로파일 맞춤 | 3.331 / 0.083 / 2.125 s |
| 레그 결합·선/판 끝 모형 | 36.237 s |
| 4패스 배치 | 0.0021 s |
| 결과 쓰기 | 0.0045 s |
| 추정기 내부 합계 | 50.711 s |

이번 별도 GUI 보정 재계산 내부 시간은 {new['timing_s']['total_s']:.3f} s입니다. 원본 101.389 s에 포함되지 않습니다. PROCESS_TIMING.csv의 level을 기준으로 보십시오. 중첩 단계들을 중복 합산하면 안 됩니다.

## 다음 검토

Load 4 references 자체는 가능합니다. 하지만 실제 실행 전에는 GUI 보정이 검증된 자세로 재취득하거나 Hongik 자동 스캔 자세에서 보정을 검증하고, 시작/끝 와이어 착점과 start touch 높이·원하는 토치 자세를 확인해야 합니다. 실행 시에는 전체 경로를 Preview/검사해야 합니다. 이 폴더의 status는 calibration_review_unvalidated이며 execution_qualified=False입니다.
'''
for dest in [K,OUT]:(dest/'GUI_LOAD_REVIEW.md').write_text(text)
link=K/'gui_load_review'
if not link.exists():link.symlink_to(OUT,target_is_directory=True)
manifest={'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.is_file()},'calibration':audit['files'],'motion':False,'load_only_review':True}
(OUT/'MANIFEST.json').write_text(json.dumps(manifest,indent=2));print(str(OUT));print('Original poses unchanged. GUI parser 4/4, IK seeds 24/24; review qualification false.')
