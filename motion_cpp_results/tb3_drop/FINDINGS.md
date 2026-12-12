# turtlebot3 놓기 동작: 관절 직선 보간 vs RRT-Connect (2026-12-12)

재현:
```
python3 scripts/export_tb3_drop_scenarios.py
ros2 run omy_motion_cpp tb3_drop_compare                                            # strict
ros2 run omy_motion_cpp tb3_drop_compare --hardware-bounds --allow-stow-contacts    # hw_stow
```

## 결론: 이 시나리오에서는 지금 방식 (충돌 검사 없는 관절 직선 보간) 으로 충분

| 모드 | nominal 200 장면 | wide 114 장면 |
|---|---|---|
| strict (URDF 그대로) | 직선 100 % 충돌, RRT 0 % | 직선 100 % 충돌, RRT 0 % |
| hw_stow (실물 관절 범위 + 접은 자세 접촉 두 쌍 허용) | **직선 0 % 충돌**, RRT 100 % | **직선 0 % 충돌**, RRT 100 % |

- strict 의 100 % 는 모두 접은 자세 끝점에서 생긴 것 (아래 모델 불일치). 통과의 실제 충돌은 0
- 팔이 접은 자세에서 통 위로 올라갔다가 내려가는 경로라, 관절 직선으로도 통 테두리에 안 닿음.
  정렬이 ±15 도, 0.18~0.30 m 까지 어긋나도 (wide) 같음
- 그래서 arm_server 에 계획기를 넣는 것은 지금 관찰된 문제를 고치지 않음. 넣지 않음

## 모델과 실물이 안 맞는 곳 (실물 확인 필요)

1. **접은 자세 (stow) 자기 충돌**: URDF 메쉬상 link5 가 link2 에 10.9 mm 겹침.
   실물에서 접을 때 손목이 상완에 눌려 닿는지 (서보 부하, arm_server 의 넉넉한 reach_tol 과 관련?) 확인
2. **쥔 캔과 라이다**: 접은 자세에서 손끝 (0.027, 0, 0.193) 과 base_scan (-0.024, 0, 0.132).
   캔 (지름 66 mm) 을 손끝 중심으로 두면 라이다 메쉬와 겹침. URDF 메쉬는 LDS-01, 실물은 LDS-03 이고
   캔을 손가락 어디로 쥐는지도 가정 → 실물 간격 확인
3. **관절 범위**: mission omx_ik LIMITS (joint3 ≥ -1.5) 가 URDF (joint3 ≥ -0.94) 보다 넓음.
   nominal 놓기 자세 41.5 % 가 URDF 범위 밖 → MoveIt 으로는 거부됨. 팀이 MoveIt 을 우회한 이유와 같은 계열
4. 실물 손목의 D435i 는 URDF 에 없음 (충돌 모델에 빠져 있음)

## 고친 것 (우리 코드)

- `CollisionChecker::contacts()` 가 관절 범위 밖 자세를 받으면 상태를 바꾸지 않고 직전 자세를 검사하던 문제.
  이 때문에 처음에는 접은 자세가 충돌 없다고 잘못 판단했음 → 수정, 테스트 추가
