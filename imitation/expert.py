"""스크립트 전문가 — canbot grasp_node 의 집기 · 놓기 순서를 상태 기반 규칙으로 옮긴 것

시간 순서가 아니라 *지금 관측* 만 보고 행동을 정한다. 그래서 학습 정책이 엉뚱한 상태로 가도
그 상태에서의 정답 행동을 물어볼 수 있다 (DAgger 에 필요).

순서 (canbot 과 같음): 그리퍼 열기 → 캔 앞 6 cm (pregrasp) → 수평으로 접근 → 쥐기 →
위로 올리기 → 받침대 위로 이동 → 수직으로 내려놓기 → 열기 → 뒤로 빠지기
"""
import numpy as np

from omx_env import CAN_HH, DQ_MAX, J1_OFF, OBS_NAMES, STAND_HH, ik

I = {n: i for i, n in enumerate(OBS_NAMES)}
STEP = 0.008          # 한 주기 최대 손끝 이동 [m] (0.16 m/s)
PRE = 0.06            # pregrasp 거리
CARRY = 0.06          # 받침대 위 접근 높이


def _slice(o, a, b):
    return o[I[a]:I[b] + 1]


def expert_action(o, grasp_dz=0.0, perp_tol=0.006):
    """grasp_dz: 쥐는 높이를 캔 중심에서 얼마나 내릴지 [m] (음수 = 아래). perp_tol: 쥐기 전 좌우 정렬 허용 [m].
    기본값이 원래 전문가. 변형 전문가 실험(expert_variants.py)에서만 바꿔 씀."""
    q = _slice(o, "q1", "q4")
    g = o[I["grip_q"]]
    grip = _slice(o, "grip_x", "grip_z")
    can = _slice(o, "can_x", "can_z")
    stand = _slice(o, "stand_x", "stand_z")
    place_z = 2 * STAND_HH + CAN_HH + (stand[2] - STAND_HH)      # 받침대 위 캔 중심 높이 (측정 기준)
    gdz = grasp_dz                                               # 손끝 높이 = 캔 중심 높이 + gdz

    near_can = np.linalg.norm(can[:2] - grip[:2]) < 0.02 and abs(can[2] + gdz - grip[2]) < 0.03
    holding = near_can and 0.004 < g < 0.0165
    can_on_stand = np.linalg.norm(can[:2] - stand[:2]) < 0.02 and abs(can[2] - place_z) < 0.012

    close = -1.0
    if can_on_stand and not holding and g > 0.0165:
        # 놓은 뒤: 받침대 반대 방향(팔 쪽)으로 뒤로 + 위로 빠짐
        u = _radial(stand)
        target = stand[:2] - u * 0.10
        tgt = np.array([target[0], target[1], place_z + gdz + 0.05])
    elif holding and can_on_stand and abs(grip[2] - place_z - gdz) < 0.012:
        return _hold(q, close=-1.0)                                 # 내려놓았으면 연다
    elif holding:
        close = 1.0
        carry_z = place_z + gdz + CARRY
        dxy = np.linalg.norm(grip[:2] - stand[:2])
        if dxy > 0.008:
            if grip[2] < carry_z - 0.01:
                tgt = np.array([grip[0], grip[1], carry_z])          # 먼저 위로
            else:
                tgt = np.array([stand[0], stand[1], carry_z])        # 받침대 위로
        else:
            tgt = np.array([stand[0], stand[1], place_z + gdz])      # 수직으로 내려놓기
    else:
        # 집기 전: 캔 중심 쪽으로 수평 접근
        u = _radial(can)
        gz = can[2] + gdz
        rel = grip - can - np.array([0, 0, gdz])
        s = rel[:2] @ u                                              # 접근축 위치 (음수 = 캔 앞)
        perp = np.linalg.norm(rel[:2] - s * u)
        aligned = perp < perp_tol and abs(rel[2]) < 0.008
        if g < 0.0165:
            return _hold(q, close=-1.0)                             # 빈손으로 닫혔으면 다시 연다
        if not aligned:
            if s > -PRE + 0.015 and np.linalg.norm(rel[:2]) < PRE:
                tgt = np.array([grip[0], grip[1], grip[2]]) - np.append(u, 0) * STEP   # 캔에서 먼저 물러남
                tgt[2] = gz
            else:
                tgt = _pre(can, u, gz)
        elif s < -0.004:
            tgt = np.array([can[0], can[1], gz])                    # 접근
        else:
            return _hold(q, close=1.0)                              # 쥐기
    return _move(q, grip, tgt, close)


def _radial(p):
    v = p[:2] - J1_OFF[:2]
    return v / np.linalg.norm(v)


def _pre(can, u, gz):
    return np.array([can[0] - u[0] * PRE, can[1] - u[1] * PRE, gz])


def _hold(q, close):
    return np.array([0, 0, 0, 0, close], dtype=np.float32)


def _move(q, grip, tgt, close):
    d = tgt - grip
    n = np.linalg.norm(d)
    nxt = grip + (d if n < STEP else d / n * STEP)
    qn = ik(nxt, 0.0)
    if qn is None:                                                   # 직선 경로가 작업공간 밖이면 목표로 관절공간 이동
        qn = ik(tgt, 0.0)
        if qn is None:
            return _hold(q, close)
    dq = qn - q
    dq[0] = (dq[0] + np.pi) % (2 * np.pi) - np.pi
    # 한 주기에 실행 가능한 크기로 (방향 유지). 낯선 자세에서도 라벨이 실행 가능해야 DAgger 가 배운다
    dq *= min(1.0, 0.95 * DQ_MAX / (np.abs(dq).max() + 1e-9))
    return np.append(dq, close).astype(np.float32)
