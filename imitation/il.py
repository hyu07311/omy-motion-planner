"""모방학습: 행동 복제(BC) · DART · DAgger

- BC     : 전문가가 직접 수행한 에피소드의 (관측, 행동) 으로 지도학습
- DART   : 전문가 수행 중 실제 실행 행동에 잡음을 섞어 궤적을 흔들고, 라벨은 깨끗한 전문가 행동
           (Laskey et al. 2017) — 정책이 실수했을 때의 상태를 미리 보여준다
- DAgger : 학습 정책이 직접 움직여 생긴 상태들에 전문가 라벨을 붙여 데이터에 더하고 재학습
           (Ross et al. 2011) — 정책이 실제로 가는 상태 분포에서 배운다

세 방법 모두 같은 에피소드 수(= 전문가 라벨 수, 에피소드 길이 고정)로 비교한다.
"""
import numpy as np
import torch
from torch import nn

from expert import expert_action
from omx_env import DQ_MAX, OmxCanEnv

torch.set_num_threads(4)


class Policy(nn.Module):
    def __init__(self, n_obs, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_obs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 5))
        self.register_buffer("mu", torch.zeros(n_obs))
        self.register_buffer("sd", torch.ones(n_obs))

    def forward(self, o):
        return self.net((o - self.mu) / self.sd)

    @torch.no_grad()
    def act(self, o):
        y = self(torch.as_tensor(o, dtype=torch.float32)[None])[0].numpy()
        return np.append(np.tanh(y[:4]) * DQ_MAX, 1.0 if y[4] > 0 else -1.0)


def train(obs, act, steps=4000, seed=0, lr=1e-3, batch=256):
    torch.manual_seed(seed)
    obs = torch.as_tensor(np.asarray(obs), dtype=torch.float32)
    act = torch.as_tensor(np.asarray(act), dtype=torch.float32)
    pi = Policy(obs.shape[1])
    pi.mu.copy_(obs.mean(0))
    pi.sd.copy_(obs.std(0) + 1e-3)
    dq_t = torch.clamp(act[:, :4] / DQ_MAX, -0.999, 0.999)
    g_t = (act[:, 4] > 0).float()
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(obs), (min(batch, len(obs)),), generator=gen)
        y = pi(obs[idx])
        loss = nn.functional.mse_loss(torch.tanh(y[:, :4]), dq_t[idx]) * 10 \
            + nn.functional.binary_cross_entropy_with_logits(y[:, 4], g_t[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    pi.eval()
    return pi


def rollout(env, seed, policy=None, act_noise=0.0, rng=None, beta=0.0):
    """한 에피소드. 실행: policy 가 있으면 매 주기 확률 beta 로 전문가, 아니면 policy.
    policy 가 없으면 전문가(+선택적 잡음). 라벨: 항상 전문가. 반환: 관측들, 전문가 행동들, 성공 여부"""
    o = env.reset(seed=seed)
    O, A = [], []
    done = False
    while not done:
        a_exp = expert_action(o)
        O.append(o)
        A.append(a_exp)
        if policy is not None and not (beta > 0 and rng.random() < beta):
            a = policy.act(o)
        elif policy is not None:
            a = a_exp.copy()
        else:
            a = a_exp.copy()
            if act_noise > 0:
                a[:4] += rng.normal(0, act_noise, 4)
        o, done = env.step(a)
    return O, A, env.success()


def collect(n, seed0, noise=0.0, policy=None, act_noise=0.0, rng=None, beta=0.0, noise_max=0.0):
    """noise_max > 0 이면 에피소드마다 측정 오차 σ 를 U(0, noise_max) 로 뽑는다 (학습용 도메인 무작위화).
    전문가 라벨도 같은 오차가 든 관측으로 낸다 — 정책이 배우는 것은 '이 관측이면 전문가는 이렇게 한다'."""
    env = OmxCanEnv(noise=noise)
    nrng = np.random.default_rng(seed0 + 7)
    O, A, S = [], [], []
    for i in range(n):
        if noise_max > 0:
            env.noise = nrng.uniform(0, noise_max)
        o, a, s = rollout(env, seed0 + i, policy, act_noise, rng, beta)
        O += o
        A += a
        S.append(s)
    return O, A, S


def evaluate(policy, n=100, noise=0.0, seed0=900_000):
    """학습에 쓰지 않은 시드로 성공률. policy=None 이면 전문가."""
    env = OmxCanEnv(noise=noise)
    ok = 0
    for i in range(n):
        o = env.reset(seed=seed0 + i)
        done = False
        while not done:
            a = expert_action(o) if policy is None else policy.act(o)
            o, done = env.step(a)
        ok += env.success()
    return ok / n


def run_bc(n_eps, seed, steps=4000, noise_max=0.0):
    O, A, _ = collect(n_eps, seed0=seed * 10_000, noise_max=noise_max)
    return train(O, A, steps=steps, seed=seed)


def run_dart(n_eps, seed, act_noise=0.02, steps=4000, noise_max=0.0):
    rng = np.random.default_rng(seed)
    O, A, _ = collect(n_eps, seed0=seed * 10_000, act_noise=act_noise, rng=rng, noise_max=noise_max)
    return train(O, A, steps=steps, seed=seed)


def run_dagger(n_eps, seed, rounds=5, steps=4000, first=0.4, noise_max=0.0):
    """첫 라운드는 전문가 시연(n_eps 의 first 비율), 이후 라운드는 나머지를 나눠 현재 정책으로 움직이고 전문가 라벨.
    라운드 r 에서는 매 주기 확률 0.5^r 로 전문가가 대신 움직인다 (Ross et al. 의 β 혼합)."""
    rng = np.random.default_rng(seed)
    n0 = max(1, round(n_eps * first))
    per = max(1, (n_eps - n0) // (rounds - 1))
    O, A, _ = collect(n0, seed0=seed * 10_000, noise_max=noise_max)
    pi = train(O, A, steps=steps, seed=seed)
    for r in range(1, rounds):
        o, a, _ = collect(per, seed0=seed * 10_000 + r * 1000, policy=pi, rng=rng, beta=0.5 ** r,
                       noise_max=noise_max)
        O += o
        A += a
        pi = train(O, A, steps=steps, seed=seed)
    return pi
