# OMX IK 교차 검증에서 찾은 것 (2026-12-12)

재현: `python3 scripts/export_omx_reference.py && ros2 run omy_motion_cpp omx_ik_compare`

## 1. grasp_node 의 해석적 IK 기구학 모델 오류 (미수정)

- 파일: turtlebot3 레포 `pick&place/omx_cola_grasp/omx_cola_grasp/omx_ik.py` (`fk`, `ik`)
- URDF 에서 joint1 축은 link1 원점에서 x 로 12 mm 떨어져 있음 (`joint1 origin xyz="0.012 0 0.017"`).
  이 파일은 그 12 mm 를 팔 반경에 더함 (`q1 = atan2(y, x)`, `r = hypot(x, y) - 0.012`) → yaw 를 돌리면 회전 중심이 틀림
- 위치 오차 = 0.024·sin(|yaw|/2). 2000 개 목표 모두에서 이 식과 1e-8 mm 안으로 일치

| \|yaw\| | 최대 위치 오차 |
|---|---|
| ≤ 10° | 1.9 mm |
| ≤ 30° | 5.9 mm |
| ≤ 70° | 13.3 mm (`place_yaw_deg` 기본값 70°) |

- 같은 레포 `aruco/turtlebot3_mission/omx_ik.py` (arm_server 사용) 는 `q1 = atan2(y, x - 0.012)` 로 URDF 와 1e-13 mm 안으로 일치
- 기존 단위 테스트 (`test_omx_ik.py`) 는 같은 모델의 fk ↔ ik 왕복만 확인 → 모델 자체 오류는 못 잡음
- 시연에서 드러나지 않은 이유 (추정, 실기 미확인): 집기는 캔을 정면에 두고 접근해 yaw 가 작고, 놓기 오차 ~14 mm 는 통 반지름 95 mm 안
- 수정하지 않은 이유: 팀 코드이고 `target_y_offset`, 놓기 위치 파라미터가 실기에서 이 오차를 보정하도록 튜닝됐을 수 있음 → 수정 시 파라미터 재조정 + 실기 확인 필요

## 2. mission 해석적 IK 의 입력 표현 한계 (버그 아님)

- `(x, y, z, pitch)` 의 pitch 는 "목표 쪽을 향한 방향" 기준 → 손끝이 joint1 축 뒤로 넘어간 자세는 표현 못 함
- 해당 목표 408/2000 중 189 개에서 위치는 맞지만 접근 방향이 반대인 해를 냄. 집기·놓기 영역 (앞쪽) 에서는 1592/1592 정답

## 가정

- 표준 `open_manipulator_x_description` URDF 로 계산. 실물 `turtlebot3_manipulation_description` (ros-humble 2.2.1) 과 비교해
  link1 → end_effector_link 관절 원점이 모두 같음을 확인 (관절 범위만 다름 — 실물 범위는 표본 범위 안에 포함)
