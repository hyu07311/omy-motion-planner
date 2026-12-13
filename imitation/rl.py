"""강화학습 미세조정: 모방학습 정책 → PPO (성공 / 실패만 보상)

모방학습 정책은 전문가를 따라 하도록 배웠으므로 성능 상한이 전문가다. 그런데 측정 오차가 있으면
스크립트 전문가 자신도 실패한다 (σ 5 mm 에서 80%). 여기서는 모방학습 정책을 출발점으로,
'캔을 받침대에 세웠는가' 만을 보상으로 PPO 미세조정해 전문가를 넘을 수 있는지 본다.

- 행동: 관절 4개는 tanh 앞 값 z 에 가우시안 (실행 = tanh(z)·DQ_MAX), 그리퍼는 베르누이(로짓)
  → 평균 = 모방학습 정책 출력 그대로라 시작 시점의 성능을 유지
- 보상: 에피소드 끝(평가와 같은 시점)에 성공이면 +1, 그 외 0. 모양 보상 없음
- 비대칭 actor-critic: actor 는 측정값(오차 포함)만, critic 은 시뮬레이터의 실제 캔 · 받침대 위치와
  시간도 본다 (학습 때만 쓰는 특권 정보, 실행 때는 actor 만 필요)
- critic 예열: 처음 몇 회는 정책을 고정하고 critic 만 학습 — 엉터리 가치 추정으로 좋은 초기 정책이 망가지는 것을 막음
- 관측 정규화(mu, sd)는 모방학습 때 값으로 고정
"""
import math

import numpy as np
import torch
from torch import nn

from il import Policy
from omx_env import DQ_MAX, OmxCanEnv

N_PRIV = 21 + 6 + 1          # critic 입력: 관측 21 + 실제 캔 · 받침대 위치 + 남은 시간


# ---------------- 워커 (프로세스마다 환경 1개, numpy 로 정책 계산) ----------------
_env = None


def _init_worker():
    global _env
    torch.set_num_threads(1)
    _env = OmxCanEnv()


def _np_forward(P, o):
    x = (o - P["mu"]) / P["sd"]
    x = np.maximum(P["w0"] @ x + P["b0"], 0)
    x = np.maximum(P["w2"] @ x + P["b2"], 0)
    return P["w4"] @ x + P["b4"]


def priv(env, o):
    return np.concatenate([o, env.can_pos(), env.stand_pos(), [1 - env.t / env.horizon]]).astype(np.float32)


def run_episodes(args):
    """정책 파라미터 P, 시드들 → 궤적. stochastic=False 면 평균 행동 (평가용)."""
    P, seeds, noise_max, noise_fixed, stochastic = args
    env = _env
    out = []
    for s in seeds:
        rng = np.random.default_rng(s + 12345)
        env.noise = noise_fixed if noise_fixed is not None else rng.uniform(0, noise_max)
        o = env.reset(seed=s)
        O, C, Z, G, LP = [], [], [], [], []
        done = False
        std = np.exp(P["log_std"])
        while not done:
            y = _np_forward(P, o)
            if stochastic:
                z = y[:4] + std * rng.standard_normal(4)
                p1 = 1 / (1 + math.exp(-y[4]))
                g = 1.0 if rng.random() < p1 else 0.0
                lp = (-0.5 * (((z - y[:4]) / std) ** 2) - np.log(std) - 0.5 * math.log(2 * math.pi)).sum() \
                    + math.log(max(p1 if g else 1 - p1, 1e-12))
            else:
                z, g, lp = y[:4], float(y[4] > 0), 0.0
            O.append(o)
            C.append(priv(env, o))
            Z.append(z)
            G.append(g)
            LP.append(lp)
            o, done = env.step(np.append(np.tanh(z) * DQ_MAX, 1.0 if g else -1.0))
        out.append(dict(obs=np.array(O, np.float32), cobs=np.array(C, np.float32), z=np.array(Z, np.float32),
                        g=np.array(G, np.float32), logp=np.array(LP, np.float32), success=float(env.success()),
                        noise=env.noise))
    return out


# ---------------- 학습자 ----------------
class Actor(nn.Module):
    def __init__(self, base: Policy, log_std=-1.0):
        super().__init__()
        self.pi = base
        self.log_std = nn.Parameter(torch.full((4,), float(log_std)))

    def dist(self, o):
        y = self.pi(o)
        return torch.distributions.Normal(y[:, :4], self.log_std.exp()), torch.distributions.Bernoulli(logits=y[:, 4])

    def numpy_params(self):
        sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in self.pi.state_dict().items()}
        P = {"mu": sd["mu"], "sd": sd["sd"], "log_std": self.log_std.detach().numpy().astype(np.float64)}
        for i in (0, 2, 4):
            P[f"w{i}"], P[f"b{i}"] = sd[f"net.{i}.weight"], sd[f"net.{i}.bias"]
        return P


class Critic(nn.Module):
    def __init__(self, mu, sd, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_PRIV, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))
        self.register_buffer("mu", mu)
        self.register_buffer("sd", sd)

    def forward(self, c):
        return self.net((c - self.mu) / self.sd)[:, 0]


def critic_norm(actor_mu, actor_sd):
    # 실제 캔 · 받침대 위치는 측정값과 같은 척도, 남은 시간은 [0, 1]
    mu = torch.cat([actor_mu, actor_mu[8:11], actor_mu[12:15], torch.tensor([0.5])])
    sd = torch.cat([actor_sd, actor_sd[8:11], actor_sd[12:15], torch.tensor([0.3])])
    return mu, sd


def gae(eps, critic, gamma, lam):
    """보상은 마지막 주기의 성공 여부 하나. 에피소드 끝 = 종료(평가 시점)."""
    C = torch.as_tensor(np.concatenate([e["cobs"] for e in eps]))
    with torch.no_grad():
        V = critic(C).numpy()
    adv, ret, i = [], [], 0
    for e in eps:
        T = len(e["z"])
        v = V[i:i + T]
        i += T
        r = np.zeros(T, np.float32)
        r[-1] = e["success"]
        a = np.zeros(T, np.float32)
        last = 0.0
        for t in reversed(range(T)):
            nv = v[t + 1] if t + 1 < T else 0.0
            delta = r[t] + gamma * nv - v[t]
            last = delta + gamma * lam * last
            a[t] = last
        adv.append(a)
        ret.append(a + v)
    return np.concatenate(adv), np.concatenate(ret)


def ppo(base: Policy, pool, iters=60, eps_per_iter=40, noise_max=0.005, seed=0, warmup=5, log_std=-1.0,
        lr_actor=3e-5, lr_critic=3e-4, epochs=4, minibatch=2048, clip=0.2, gamma=0.995, lam=0.95,
        workers=10, log=print, on_iter=None):
    torch.manual_seed(seed)
    actor = Actor(base, log_std)
    critic = Critic(*critic_norm(base.mu, base.sd))
    opt_a = torch.optim.Adam(actor.parameters(), lr=lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), lr=lr_critic)
    seed_ctr = 5_000_000 + seed * 1_000_000
    hist = []
    for it in range(iters):
        P = actor.numpy_params()
        seeds = list(range(seed_ctr, seed_ctr + eps_per_iter))
        seed_ctr += eps_per_iter
        chunks = [seeds[k::workers] for k in range(workers)]
        eps = [e for out in pool.map(run_episodes, [(P, c, noise_max, None, True) for c in chunks if c])
               for e in out]
        sr = float(np.mean([e["success"] for e in eps]))
        adv, ret = gae(eps, critic, gamma, lam)
        O = torch.as_tensor(np.concatenate([e["obs"] for e in eps]))
        C = torch.as_tensor(np.concatenate([e["cobs"] for e in eps]))
        Zt = torch.as_tensor(np.concatenate([e["z"] for e in eps]))
        Gt = torch.as_tensor(np.concatenate([e["g"] for e in eps]))
        LP = torch.as_tensor(np.concatenate([e["logp"] for e in eps]))
        A = torch.as_tensor(adv)
        R = torch.as_tensor(ret)
        A = (A - A.mean()) / (A.std() + 1e-8)
        n = len(O)
        kls, cfs = [], []
        train_actor = it >= warmup
        for _ in range(epochs):
            perm = torch.randperm(n)
            for k in range(0, n, minibatch):
                idx = perm[k:k + minibatch]
                vloss = ((critic(C[idx]) - R[idx]) ** 2).mean()
                opt_c.zero_grad()
                vloss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                opt_c.step()
                if not train_actor:
                    continue
                dz, dg = actor.dist(O[idx])
                lp = dz.log_prob(Zt[idx]).sum(-1) + dg.log_prob(Gt[idx])
                ratio = (lp - LP[idx]).exp()
                l1, l2 = ratio * A[idx], ratio.clamp(1 - clip, 1 + clip) * A[idx]
                aloss = -torch.min(l1, l2).mean()
                opt_a.zero_grad()
                aloss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt_a.step()
                with torch.no_grad():
                    kls.append(float((LP[idx] - lp).mean()))
                    cfs.append(float(((ratio - 1).abs() > clip).float().mean()))
        h = dict(iter=it, steps=(it + 1) * eps_per_iter * 260, train_success=sr,
                 std=float(actor.log_std.detach().exp().mean()), kl=float(np.mean(kls)) if kls else 0.0,
                 clipfrac=float(np.mean(cfs)) if cfs else 0.0)
        hist.append(h)
        log(f"[ppo s{seed}] it {it:3d} 학습 성공 {sr:.2f} std {h['std']:.3f} kl {h['kl']:.4f} clip {h['clipfrac']:.2f}")
        if on_iter:
            on_iter(it, actor)
    return actor, hist


def evaluate_actor(actor, pool, n=100, noise=0.0, seed0=900_000, workers=10):
    """평균 행동(결정적)으로, il.evaluate 와 같은 시드 · 조건."""
    P = actor.numpy_params()
    seeds = list(range(seed0, seed0 + n))
    chunks = [seeds[k::workers] for k in range(workers)]
    eps = [e for out in pool.map(run_episodes, [(P, c, 0, noise, False) for c in chunks if c]) for e in out]
    return float(np.mean([e["success"] for e in eps]))
