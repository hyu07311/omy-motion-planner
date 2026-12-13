"""기본 검사 — `python test_imitation.py` (pytest 로도 실행 가능)

1. 해석적 FK 가 MuJoCo 모델의 손끝 위치와 일치
2. IK → FK 왕복 오차
3. 스크립트 전문가가 측정 오차 없이 집기 · 놓기를 해냄
"""
import mujoco
import numpy as np

from expert import expert_action
from omx_env import Q_LIM, OmxCanEnv, fk, ik


def test_fk_matches_mujoco():
    env = OmxCanEnv()
    env.reset(0)
    rng = np.random.default_rng(1)
    for _ in range(300):
        q = rng.uniform(Q_LIM[:, 0] * 0.8, Q_LIM[:, 1] * 0.8)
        env.data.qpos[env.qadr] = q
        mujoco.mj_forward(env.model, env.data)
        assert np.linalg.norm(fk(q)[0] - env.grip_pos()) < 1e-9


def test_ik_roundtrip():
    rng = np.random.default_rng(2)
    n = 0
    for _ in range(300):
        q = rng.uniform(Q_LIM[:, 0] * 0.8, Q_LIM[:, 1] * 0.8)
        p, pitch = fk(q)
        q2 = ik(p, pitch)
        if q2 is not None:
            n += 1
            assert np.linalg.norm(fk(q2)[0] - p) < 1e-9
    assert n > 200


def test_expert_succeeds():
    env = OmxCanEnv()
    ok = 0
    for i in range(20):
        o = env.reset(seed=5000 + i)
        done = False
        while not done:
            o, done = env.step(expert_action(o))
        ok += env.success()
    assert ok >= 19, ok


if __name__ == "__main__":
    for f in [test_fk_matches_mujoco, test_ik_roundtrip, test_expert_succeeds]:
        f()
        print("ok", f.__name__)
