# OMY Motion Planner — 6축 로봇팔 URDF · IK · 경로 계획 C++ 구현

ROBOTIS OpenMANIPULATOR-Y(OMY-F3M) 6축 로봇팔을 **ROS 2 Humble**에서 쓰기 위해 URDF부터 직접 작성하고,
그 위에서 **역기구학(IK) · 충돌 회피 경로 계획(RRT-Connect) · Cartesian 직선 경로 · 시간 매개화**를 C++(Eigen)로 구현한 프로젝트입니다.
MoveIt을 그대로 쓰지 않고, 같은 PlanningScene · 같은 목표 · 같은 검사 간격에서 MoveIt과 단계별로 수치 비교했습니다.

- 학부 수업 · 3인 팀 중 **모션 계획 담당** · 2026.09 ~ 2026.10
- Ubuntu 22.04 · ROS 2 Humble · C++17 · Eigen 3.4 · MoveIt 2 · Gazebo Classic · RViz

## 핵심 결과

| 항목 | 결과 |
|---|---|
| URDF 검증 | 공식 URDF와 순기구학 비교, 무작위 1000 자세에서 오차 0 mm |
| IK (Python → C++) | 중앙 계산 시간 **254.9 ms → 0.35 ms (약 730배)**, 목표 300개 × 시작 자세 2종에서 Python과 결과 **600/600 일치** |
| 충돌 회피 경로 | 검사 간격 0.34 → 0.034 rad로 조정해 **충돌 없는 경로 61% → 100%** (경로 100회 재검사) |
| 픽앤플레이스 | **20/20 성공**, 0.01 s 간격 전체 궤적 재검사 충돌 점 **0**, 직선 구간 최대 이탈 0.08 mm |

<p align="center">
  <img src="src/omy_motion_cpp/docs/ik_median_ms.png" width="48%">
  <img src="src/omy_motion_cpp/docs/rrt_comparison.png" width="48%">
</p>
<p align="center">
  <img src="src/omy_motion_cpp/docs/pick_place_path.png" width="80%">
</p>

## 구조

```
src/
├── omy_description              URDF(xacro) · 메시 · RViz launch  (Humble용으로 새로 작성)
├── omy_bringup                  Gazebo / RViz mock launch, IK·픽앤플레이스 데모, D405 카메라 도구
├── omy_gazebo_plugins           그리퍼 링크 기구를 재현하는 Gazebo 플러그인 (C++)
├── omy_moveit_config            MoveIt 2 설정 (비교 기준)
├── omy_motion_cpp               ★ 모션 계획 C++ 구현
│   ├── src/kinematics.cpp           FK · 야코비안 · DLS IK · 재시작 전략
│   ├── src/collision_checker.cpp    MoveIt PlanningScene 기반 충돌 판정
│   ├── src/rrt_connect.cpp          관절공간 RRT-Connect + shortcut
│   ├── src/cartesian_path.cpp       5 mm 직선 + slerp Cartesian 경로
│   ├── src/trajectory.cpp           관절별 속도·가속도 한계 사다리꼴 시간 매개화
│   ├── apps/                        ik_benchmark · rrt_benchmark · pick_place_pipeline
│   └── test/test_kinematics.cpp     FK·야코비안·IK 단위 테스트
└── mobile_manipulator_description   공용 xacro 매크로 (관성 · Gazebo 링크)
motion_cpp_results/              벤치마크 원본 데이터 (CSV) 와 그래프
docs/                            URDF·bringup 상세 문서, 카메라 인식 이미지
```

단계별 실험 조건과 전체 수치는 [`src/omy_motion_cpp/README.md`](src/omy_motion_cpp/README.md),
URDF 작성 근거(치수 · 관성 · 충돌 형상 출처)는 [`docs/urdf_and_bringup.md`](docs/urdf_and_bringup.md)에 정리했습니다.

## 빌드 · 실행

```bash
# ROS 2 Humble 워크스페이스의 src/ 에 이 저장소를 둔 뒤
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

# RViz mock 으로 픽앤플레이스 실행
ros2 launch omy_moveit_config demo_mock.launch.py
ros2 launch omy_motion_cpp benchmark.launch.py app:=pick_place_pipeline params:='execute:=true'

# 벤치마크 재현
colcon test --packages-select omy_motion_cpp
ros2 launch omy_motion_cpp benchmark.launch.py app:=ik_benchmark
ros2 launch omy_motion_cpp benchmark.launch.py app:=rrt_benchmark params:='trials:=100'
```

ROBOTIS 드라이버(`dynamixel_hardware_interface` 등)는 실기 구동에만 필요하며 이 저장소에 포함하지 않았습니다.

## 라이선스 · 출처
- OMY 형상 메시(STL)는 ROBOTIS 제공 CAD 데이터(Apache 2.0)를 사용했습니다.
- 그 외 URDF · 설정 · C++ 코드는 직접 작성했습니다.
