"""강화학습 부분 검사 — `python test_rl.py` (pytest 로도 실행 가능, 약 10초)

1. rl.evaluate_actor (병렬 · numpy 정책) 가 il.evaluate (torch 정책) 와 같은 성공 여부를 낸다
2. critic 예열 중에는 정책이 바뀌지 않는다
3. 변형 전문가(낮게 잡기)도 측정 오차 없이 집기 · 놓기를 해낸다
"""
from multiprocessing import Pool

import torch

import rl
from expert import expert_action
from il import Policy, collect, evaluate, train
from omx_env import OmxCanEnv


def _small_policy():
    O, A, _ = collect(3, seed0=777)
    return train(O, A, steps=300, seed=0)


def test_evaluate_matches_il():
    pi = _small_policy()
    with Pool(2, initializer=rl._init_worker) as pool:
        for z in (0.0, 0.005):
            assert rl.evaluate_actor(rl.Actor(pi), pool, n=6, noise=z, seed0=123, workers=2) \
                == evaluate(pi, n=6, noise=z, seed0=123)


def test_warmup_keeps_policy():
    pi = _small_policy()
    before = {k: v.clone() for k, v in pi.state_dict().items()}
    with Pool(2, initializer=rl._init_worker) as pool:
        actor, hist = rl.ppo(pi, pool, iters=1, eps_per_iter=2, warmup=5, workers=2, log=lambda s: None)
    for k, v in actor.pi.state_dict().items():
        assert torch.equal(v, before[k]), k
    assert isinstance(actor.pi, Policy) and len(hist) == 1


def test_low_grasp_expert_succeeds():
    env = OmxCanEnv()
    ok = 0
    for i in range(10):
        o = env.reset(seed=5000 + i)
        done = False
        while not done:
            o, done = env.step(expert_action(o, grasp_dz=-0.015, perp_tol=0.010))
        ok += env.success()
    assert ok >= 9, ok


if __name__ == "__main__":
    for f in [test_evaluate_matches_il, test_warmup_keeps_policy, test_low_grasp_expert_succeeds]:
        f()
        print("ok", f.__name__)
