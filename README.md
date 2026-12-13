# OMY Motion Planner — 6축 로봇팔 URDF · IK · 경로 계획 C++ 구현

ROBOTIS OpenMANIPULATOR-Y(OMY-F3M) 6축 로봇팔을 **ROS 2 Humble**에서 쓰기 위해 URDF부터 직접 작성하고,
그 위에서 **역기구학(IK) · 충돌 회피 경로 계획(RRT-Connect) · Cartesian 직선 경로 · 시간 매개화**를 C++(Eigen)로 구현한 프로젝트입니다.
MoveIt을 그대로 쓰지 않고, 같은 PlanningScene · 같은 목표 · 같은 검사 간격에서 MoveIt과 단계별로 수치 비교했습니다.
이후 관절 수를 일반화해 실제로 운용한 **TurtleBot3 + OpenMANIPULATOR-X (4축)** ([canbot](https://github.com/hyu07311/canbot)) 에 적용하고,
그 로봇의 역기구학과 놓기 동작을 검증했습니다.

- 학부 수업 · 3인 팀 중 **모션 계획 담당** · 2026.09 ~ 2026.10, 실제 로봇 적용 2026.12
- Ubuntu 22.04 · ROS 2 Humble · C++17 · Eigen 3.4 · MoveIt 2 · Gazebo Classic · RViz

<p align="center"><img src="docs/architecture/hero.png" width="86%" alt="OMY planned path in RViz"></p>

| 730 × | 100 % | 20 / 20 |
|:---:|:---:|:---:|
| IK 계산 (Python 254.9 → C++ 0.35 ms) | 충돌 없는 경로 (검사 간격 조정 전 61 %) | 픽앤플레이스, 궤적 재검사 충돌 0 |

## Architecture

<p align="center"><img src="docs/architecture/system.svg" width="100%" alt="omy-motion-planner architecture"></p>

<sub><b>Figure 1.</b> URDF를 직접 쓰고, 그 위에 IK부터 시간 매개화까지 C++로 구현했다. 단계마다 다른 기준(이전 Python 구현 · MoveIt · URDF)과 같은 입력으로 비교해 검증했고, 같은 코드를 6축 OMY와 4축 OMX에 쓴다.</sub>

## 핵심 결과

| 항목 | 결과 |
|---|---|
| URDF 검증 | 공식 URDF와 순기구학 비교, 무작위 1000 자세에서 오차 0 mm |
| IK (Python → C++) | 중앙 계산 시간 **254.9 ms → 0.35 ms (약 730배)**, 목표 300개 × 시작 자세 2종에서 Python과 결과 **600/600 일치** |
| 충돌 회피 경로 | 검사 간격 0.34 → 0.034 rad로 조정해 **충돌 없는 경로 61% → 100%** (경로 100회 재검사) |
| 픽앤플레이스 | **20/20 성공**, 0.01 s 간격 전체 궤적 재검사 충돌 점 **0**, 직선 구간 최대 이탈 0.08 mm |
| 다른 로봇 적용 (4축 OMX) | 관절 수 일반화 + 위치 · 공구 축 IK. 기존 6축 결과 그대로 유지, 4축 2000 목표 재시작 성공 **100 %**, 틀린 해 **0** |
| 실제 로봇 교차 검증 | URDF 기반 FK 로 채점해 turtlebot3 `grasp_node` IK 의 **기구학 모델 오류** 발견 (joint1 오프셋 12 mm, yaw 70° 에서 약 14 mm) |
| 놓기 경로 분석 | 통 위치 314 가지에서 기존 직선 이동이 통에 닿지 않음 → **계획기를 넣지 않기로** 판단 |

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
│   │                                omx_ik_compare · tb3_drop_compare (4축 OMX · TurtleBot3 검증)
│   └── test/                        6축 FK·야코비안·IK / 4축 OMX · 해석적 IK 교차 검증 / TurtleBot3 충돌 모델
└── mobile_manipulator_description   공용 xacro 매크로 (관성 · Gazebo 링크)
motion_cpp_results/              벤치마크 원본 데이터 (CSV) 와 그래프, omx_ik · tb3_drop 의 FINDINGS.md
imitation/                       OMX 캔 집기 · 놓기 모방학습 → 강화학습 미세조정 (MuJoCo, BC · DART · DAgger · PPO)
docs/                            URDF·bringup 상세 문서, 카메라 인식 이미지
```

단계별 실험 조건과 전체 수치는 [`src/omy_motion_cpp/README.md`](src/omy_motion_cpp/README.md),
URDF 작성 근거(치수 · 관성 · 충돌 형상 출처)는 [`docs/urdf_and_bringup.md`](docs/urdf_and_bringup.md)에 정리했습니다.

## 모방학습 · 강화학습 확장 — OMX 캔 집기 · 놓기 (MuJoCo)

canbot 의 집기 · 놓기를 MuJoCo 로 옮기고, scripted expert를 BC · DART · DAgger 로 따라 하게 학습해 비교했습니다 (CPU 만 사용).
학습 에피소드 50개에서 성공률 BC 53% · DART 81% · **DAgger 86%**, 깨끗한 측정으로만 학습하면 측정 오차 2.5 mm 에서 크게 떨어지지만, 학습 때 오차를 섞으면 DAgger 가 53% → 80% 로 회복했습니다.
이 policy를 성공 여부만 보상으로 PPO 미세조정하자 측정 오차 σ 5 mm 에서 **scripted expert(77%)를 넘었고(84%)**, 행동 분석으로 그 원인(캔 아래쪽을 잡고 바로 쥐기)을 찾아 scripted expert에 되돌려 넣었습니다 (86%).

![expert vs 모방학습 + PPO](imitation/figures/rl_compare.gif)

→ [`imitation/README.md`](imitation/README.md)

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

# 4축 OMX · TurtleBot3 검증 (turtlebot3 레포와 ros-humble-turtlebot3-manipulation-description 필요)
python3 src/omy_motion_cpp/scripts/export_omx_reference.py && ros2 run omy_motion_cpp omx_ik_compare
python3 src/omy_motion_cpp/scripts/export_tb3_drop_scenarios.py && ros2 run omy_motion_cpp tb3_drop_compare --hardware-bounds --allow-stow-contacts
```

ROBOTIS 드라이버(`dynamixel_hardware_interface` 등)는 실기 구동에만 필요하며 이 저장소에 포함하지 않았습니다.

## 라이선스 · 출처
- OMY 형상 메시(STL)는 ROBOTIS 제공 CAD 데이터(Apache 2.0)를 사용했습니다.
- 그 외 URDF · 설정 · C++ 코드는 직접 작성했습니다.
