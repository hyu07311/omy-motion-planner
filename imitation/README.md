# OMX 캔 집기 · 놓기 모방학습 → 강화학습 미세조정 (MuJoCo) — BC · DART · DAgger · PPO

[canbot](https://github.com/hyu07311/canbot) (TurtleBot3 + OpenMANIPULATOR-X) 이 실제로 하던
**캔을 집어 옆 받침대에 세워 놓기** 를 MuJoCo 로 옮기고, 규칙 기반 시연자인 **scripted expert**(이하 expert)를 따라 하는
신경망 **policy**(상태 → 행동 함수)를 세 가지 모방학습 방법으로 학습해 비교한 뒤, 가장 좋은 policy를 **성공 여부만 보상으로 하는 PPO 로 미세조정** 했습니다.
GPU 없이 CPU 로 돌아가는 규모입니다.

![같은 측정 오차 에피소드: expert vs 모방학습 + PPO](figures/rl_compare.gif)

*측정 오차 σ 5 mm, 좌우 측정 오차 8 mm 인 같은 에피소드. 왼쪽 scripted expert는 캔 옆면을 쳐서 넘어뜨리고, 오른쪽 PPO 미세조정 policy는 캔 아래쪽을 잡아 받침대에 세운다.
대표 예시 (PPO 시드 3개 모두 성공한 에피소드에서 고름) — 전체 성공률은 77% vs 84%. 팔은 시뮬레이션의 단순화한 충돌 모양 그대로. 고화질 영상: [rl_compare.mp4](figures/rl_compare.mp4)*

![expert 시연](figures/expert_sequence.png)

## 핵심 결과

| | BC | DART | DAgger |
|---|---|---|---|
| 학습 에피소드 50개, 측정 오차 없음 | 53% | 81% | **86%** |
| 학습 에피소드 100개, 측정 오차 없음 | 64% | 86% | **93%** |
| 50개 학습, 측정 오차 σ 2.5 mm (expert 99%) | 13% | 26% | **53%** |
| 위와 같되 학습 때 측정 오차 0~5 mm 섞음 | 69% | 49% | **80%** |

시드 5개 평균, 시드마다 학습에 안 쓴 에피소드 100개로 평가. 전체 표는 [RESULTS.md](RESULTS.md).

1. **BC 는 데이터를 늘려도 불안정하다.** 100개에서도 시드에 따라 18%~100%. 학습한 policy가 조금 벗어나면
   expert 시연에 없던 상태로 들어가고, 거기서 오류가 쌓인다 (운반 중 joint1 이 반대 방향으로 돌아가는 실패를 직접 확인).
2. **DART · DAgger 는 그 상태를 데이터에 넣어서 해결한다.** 에피소드 20개 이상에서 BC 보다 17~33%p 높고, 시드 간 편차도 작다.
   데이터가 아주 적을 때(10개)는 DAgger 의 첫 policy가 너무 서툴러 이점이 없다.
3. **깨끗한 측정으로만 학습하면 측정 오차에 매우 약하다.** σ 2.5 mm 에서 expert는 99% 그대로인데
   policy는 BC 13% · DART 26% · DAgger 53% 로 떨어진다. 편향된 관측이 학습 분포 밖이기 때문이다.
4. **학습 때 측정 오차(0~5 mm)를 섞으면 크게 회복된다 (도메인 무작위화).** 50개 기준 σ 5 mm 에서
   BC 6% → 55%, DAgger 25% → 65%. DAgger 100개는 σ 5 mm 에서 72% 로 expert(80%)에 가깝다.
   BC 는 오차 없는 조건도 53% → 72% 로 올랐다 — 측정 오차가 궤적을 흔들어 DART 와 비슷한 효과를 낸 것으로 본다.
   반대로 DART 는 두 잡음이 겹쳐 오차 없는 조건이 81% → 60% 로 떨어졌다. 잡음은 많을수록 좋은 게 아니었다.
   (학습 오차를 0~10 mm 로 넓힌 예비 실험에서도 DAgger 가 오히려 나빠졌다.)

## 강화학습 미세조정 — expert를 넘을 수 있나

모방학습 policy는 expert를 따라 하도록 배우므로 성능 상한이 expert인데, 측정 오차가 있으면 expert 자신도 실패합니다 (σ 5 mm 77%).
위 표 마지막 줄의 DAgger policy(학습 때 오차 섞음)를 출발점으로, **캔을 받침대에 세웠는가만 보상(+1/0)으로** PPO 미세조정했습니다.

| 평가 에피소드 500개, 시드 3개 평균 | σ 0 mm | σ 2.5 mm | σ 5 mm | σ 10 mm |
|---|---|---|---|---|
| expert | 100% | 99% | 77% | 29% |
| 모방학습만 (DAgger) | 78% | 72% | 52% | 17% |
| **모방학습 + PPO** | **97%** | **95%** | **84%** | **46%** |
| 변형 expert (PPO 가 찾은 전략을 규칙에 넣음) | 96% | 97% | 86% | 39% |

5. **측정 오차가 있을 때 expert를 넘었다** (시드 3개 모두). 오차가 없을 때는 여전히 expert가 낫다. 같은 예산의 PPO 단독(무작위 초기화)은 0% — 성공 보상만으로는 탐색이 시작되지 않아 모방학습 초기화가 필수였다.
6. **행동 분석으로 원인을 찾았다.** expert는 접근 방향 좌우 오차가 6 mm 를 넘으면 손가락으로 캔 옆면 가운데를 쳐서 넘어뜨린다 (성공 94% → 14~30%).
   PPO policy는 **캔 아래쪽(바닥에서 2~4 cm)으로 비스듬히 들어가 닿자마자 쥐는** 전략을 스스로 찾았다 — 접촉점이 낮으면 캔이 넘어지지 않고 미끄러지고, 그리퍼가 닫히며 캔을 가운데로 끌어온다.
   보상에 그런 지시는 없었다. 대신 오차가 작을 때도 같은 전략을 써서 그 조건에서는 expert보다 낮다.
7. **찾은 전략을 규칙에 되돌려 넣으면** (쥐는 높이 −15 mm) expert가 σ 5 mm 에서 77% → 86% 로 PPO 와 비슷해진다. 오차가 큰 σ 10 mm 에서는 PPO 가 여전히 높다 (46% vs 39%).

설정 · 튜닝 과정 · 실패 원인 · 짝 비교 · 접근 궤적 전체는 [RESULTS_RL.md](RESULTS_RL.md).

![강화학습 측정 오차별 성공률](figures/rl_success_vs_noise.png)
![장면 비교](figures/rl_compare_frames.png)
![쥐는 높이 비교](figures/rl_grasp_closeup.png)
![접근 경로](figures/rl_approach.png)

## 그래프 (모방학습)

![데이터 양별 성공률](figures/success_vs_data.png)
![측정 오차별 성공률](figures/success_vs_noise.png)
![학습 때 측정 오차](figures/train_noise.png)

## 구성

| 파일 | 내용 |
|---|---|
| `omx_env.py` | MuJoCo 환경. OMX 치수는 공식 URDF(`../src/omy_motion_cpp/test/data/omx.urdf`) 그대로, 충돌은 캡슐 · 상자로 단순화. 해석적 FK/IK (joint1 축 오프셋 12 mm 를 축 위치로 정확히 반영 — canbot `grasp_node` IK 에서 찾은 오류를 고친 형태) |
| `expert.py` | scripted expert. canbot 순서(열기 → 캔 앞 6 cm → 수평 접근 → 쥐기 → 들기 → 받침대 위 → 수직으로 내려놓기 → 열기 → 뒤로)를 **지금 관측만 보고** 행동을 정하는 규칙으로 작성. 그래서 policy가 엉뚱한 상태로 가도 정답 행동을 물어볼 수 있다 (DAgger 에 필요) |
| `il.py` | MLP policy(2×256), BC · DART(시연 실행에 관절 잡음 σ 0.02 rad, 라벨은 깨끗한 행동) · DAgger(라운드 5회, 첫 라운드 expert 40%, 이후 β = 0.5^r 혼합) |
| `run_experiments.py` | 데이터 양 4단계 × 방법 3개 × 시드 5개 + 측정 오차 4단계 → `results/runs.csv` (CPU 10코어 약 15분). `--train-noise 0.005` 는 학습 때 측정 오차를 섞은 실험 → `results/runs_train_noise.csv` (약 20분) |
| `summarize.py` | 그래프 · `RESULTS.md` |
| `test_imitation.py` | FK 가 MuJoCo 와 일치 (1e-9 m), IK 왕복, expert 성공 |
| `rl.py` | PPO 미세조정: 가우시안(관절) · 베르누이(그리퍼) policy, 비대칭 actor-critic (critic 만 실제 위치 · 시간을 봄), critic 예열, GAE, 병렬 수집 (워커는 numpy 로 policy 계산) |
| `run_rl.py` · `summarize_rl.py` | 모방학습만 · 모방학습 + PPO · PPO 단독 × 시드 3개 → `results/rl_runs.csv`, `rl_curve.csv` (약 1시간) · 그래프 |
| `analyze_rl.py` · `analyze_approach.py` | 실패 원인 · 같은 에피소드 짝 비교 · 좌우 오차별 성공률 / 쥐는 순간의 손끝 높이 · 기울기 · 캔 기울기, 접근 경로 그림 |
| `expert_variants.py` | 쥐는 높이 · 정렬 허용 오차를 바꾼 변형 expert |
| `render_rl.py` | 같은 에피소드의 expert · PPO 비교 영상(GIF · MP4), 장면 띠, 쥐는 순간 옆 모습 (`MUJOCO_GL=osmesa`) |
| `test_rl.py` | 병렬 평가가 `il.evaluate` 와 같음, critic 예열 중 policy 불변, 변형 expert 성공 |

**과제 설정**

- 관측 20차원: 관절각 4 · 그리퍼 · 손끝 위치 · 캔 위치 · 캔 기울기 · 받침대 위치 · 상대 벡터 2개
- 행동: 관절 목표 변화량 4개 (한 주기 최대 0.06 rad) + 그리퍼 열기/닫기, 20 Hz, 13 s
- 캔: 지름 66 mm, 전방 ±30° · 0.25~0.32 m 무작위. 받침대: 왼쪽 55~80° · 0.24~0.30 m 무작위
- 성공: 캔이 받침대 중심 2 cm 안에 15° 이내로 서 있고 그리퍼가 놓은 상태
- 측정 오차: 에피소드마다 캔 · 받침대 위치에 고정 편향 (카메라 · 손눈 보정 오차에 해당)

그리퍼를 연 상태에서 캔과 손가락 사이 여유가 한쪽 4 mm 라, scripted expert도 측정 오차 5 mm 에서 80%, 10 mm 에서 32% 로 떨어집니다.
실제 canbot 에서 손눈 보정과 접근 확인 단계가 중요했던 이유와 같습니다.

## 진행 중 찾은 문제

- MuJoCo MJCF 의 기본 각도 단위가 도(degree)라 관절 범위가 ±1.5° 로 잡혀 있었음 → `<compiler angle="radian"/>`
- DAgger 가 처음엔 0% — expert가 낯선 자세에서 한 주기에 실행할 수 없는 큰 관절 변화(최대 3.1 rad)를 정답으로 줬기 때문.
  라벨을 실행 가능한 크기로 줄이고(방향 유지) joint1 각도 감김을 처리한 뒤, β 혼합으로 첫 policy의 서툰 상태가 데이터를 덮지 않게 함

## 실행

```bash
python3 -m venv ~/venvs/imitation
~/venvs/imitation/bin/pip install -r imitation/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu
cd imitation
# ROS 를 source 한 셸이면 PYTHONPATH 를 비워서 실행
env -u PYTHONPATH ~/venvs/imitation/bin/python test_imitation.py
env -u PYTHONPATH ~/venvs/imitation/bin/python run_experiments.py --seeds 5 --workers 10
env -u PYTHONPATH ~/venvs/imitation/bin/python run_experiments.py --train-noise 0.005
env -u PYTHONPATH ~/venvs/imitation/bin/python summarize.py
# 강화학습 미세조정 (RESULTS_RL.md 맨 위에 전체 명령)
env -u PYTHONPATH ~/venvs/imitation/bin/python test_rl.py
env -u PYTHONPATH ~/venvs/imitation/bin/python run_rl.py          # 약 1시간
env -u PYTHONPATH ~/venvs/imitation/bin/python summarize_rl.py
```

## 한계

- 시뮬레이션만. 충돌 모양 단순화, 실제 그리퍼 링크 기구 · 모터 응답과 다름
- 관측에 캔 위치를 직접 넣었음 (실물은 카메라 + YOLO + 뎁스). 이미지 입력 policy는 다루지 않음
- expert가 규칙 기반이라 모방학습 policy 성능의 상한이 expert. 실제 사람 시연(원격조종)은 아님
- PPO policy의 '캔 아래쪽을 밀면서 잡기' 는 단순화한 접촉 · 마찰 · 캔 질량(50 g)에 의존할 수 있고, 실물에서는 손가락이 바닥에 닿을 위험이 있음
- PPO 개선 폭은 측정 오차 가정에 달려 있음 (보정 오차가 2 mm 이하라면 원래 expert가 나음). 하이퍼파라미터는 시드 0 으로 골랐고 본 실험은 시드 3개
