"""강화학습 미세조정 실험: 모방학습만 · 모방학습 + PPO · PPO 단독 · 전문가

  env -u PYTHONPATH ~/venvs/imitation/bin/python run_rl.py [--seeds 3] [--iters 300] [--workers 10]
  → results/rl_runs.csv (최종 성공률), results/rl_curve.csv (학습 곡선)

- 출발 정책: DAgger, 학습 에피소드 50개, 학습 때 측정 오차 σ ~ U(0, 5 mm) (모방학습 실험의 최고 설정)
- PPO: 학습률 3e-4, 회당 에피소드 60개, 학습 측정 오차 σ ~ U(0, 5 mm), 보상 = 마지막 성공 여부만
  (학습률 · 회당 에피소드 수는 seed 0, 평가 시드 900000~ 에서 3가지를 비교해 골랐음 — RESULTS_RL.md)
- PPO 단독: 같은 구조 · 같은 설정, 무작위 초기화 (관측 정규화 값만 모방학습 데이터의 것을 씀)
- 최종 평가: 튜닝에 안 쓴 시드 2000000~ 의 에피소드 500개, 평균 행동(결정적)
- 학습 곡선: 25회마다 시드 3000000~ 의 에피소드 100개 (σ 0 · 5 mm)
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

import torch

from il import Policy, evaluate, run_dagger
from rl import Actor, _init_worker, evaluate_actor, ppo

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "ckpt")
RES = os.path.join(HERE, "results")
NOISES = [0.0, 0.0025, 0.005, 0.01]
FINAL_SEED0, FINAL_N = 2_000_000, 500
CURVE_SEED0, CURVE_N, CURVE_EVERY = 3_000_000, 100, 25
PPO_CFG = dict(lr_actor=3e-4, eps_per_iter=60, noise_max=0.005)


def _expert_chunk(args):
    z, s0, n = args
    return evaluate(None, n, z, seed0=s0) * n


def pretrained(seed):
    path = os.path.join(CKPT, f"dagger_dr50_s{seed}.pt")
    if not os.path.exists(path):
        torch.save(run_dagger(50, seed, noise_max=0.005), path)
    return torch.load(path, weights_only=False)


def scratch_like(base, seed):
    torch.manual_seed(10_000 + seed)
    pi = Policy(base.mu.shape[0])
    pi.mu.copy_(base.mu)
    pi.sd.copy_(base.sd)
    return pi


def final_rows(pool, actor, method, seed, workers, extra=None):
    rows = []
    for z in NOISES:
        rows.append({"method": method, "seed": seed, "noise": z,
                     "success": evaluate_actor(actor, pool, FINAL_N, z, FINAL_SEED0, workers), **(extra or {})})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(CKPT, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    rows, curve = [], []
    with Pool(a.workers, initializer=_init_worker) as pool:
        # 전문가
        n_chunk = FINAL_N // a.workers
        for z in NOISES:
            ok = sum(pool.map(_expert_chunk, [(z, FINAL_SEED0 + k * n_chunk, n_chunk) for k in range(a.workers)]))
            rows.append({"method": "expert", "seed": 0, "noise": z, "success": ok / FINAL_N})
            print(f"expert σ{z * 1000:.1f}mm {ok / FINAL_N:.3f}", flush=True)

        for seed in range(a.seeds):
            base = pretrained(seed)
            rows += final_rows(pool, Actor(base), "il", seed, a.workers)
            print(f"[s{seed}] 모방학습만 " + " ".join(f"{r['success']:.3f}" for r in rows[-4:]), flush=True)

            for method, init in (("il_ppo", pretrained(seed)), ("ppo", scratch_like(base, seed))):
                ck = os.path.join(CKPT, f"{method}_s{seed}.pt")

                def cb(it, actor, method=method, seed=seed):
                    if it == 0 or (it + 1) % CURVE_EVERY == 0:
                        r = {z: evaluate_actor(actor, pool, CURVE_N, z, CURVE_SEED0, a.workers) for z in (0.0, 0.005)}
                        curve.append({"method": method, "seed": seed, "iter": it + 1,
                                      "episodes": (it + 1) * PPO_CFG["eps_per_iter"],
                                      "success_0": r[0.0], "success_5mm": r[0.005]})
                        print(f"[s{seed}] {method} it {it + 1}: σ0 {r[0.0]:.2f} σ5mm {r[0.005]:.2f}", flush=True)

                t = time.time()
                actor, hist = ppo(init, pool, iters=a.iters, seed=seed, workers=a.workers, log=lambda s: None,
                                  on_iter=cb, **PPO_CFG)
                train_s = round(time.time() - t)
                torch.save(actor, ck)
                rows += final_rows(pool, actor, method, seed, a.workers, {"train_s": train_s})
                print(f"[s{seed}] {method} 최종 " + " ".join(f"{r['success']:.3f}" for r in rows[-4:])
                      + f" ({train_s}s)", flush=True)

                # 중간 결과도 매번 저장
                for name, data in (("rl_runs.csv", rows), ("rl_curve.csv", curve)):
                    keys = sorted({k for r in data for k in r}, key=lambda k: list(data[0]).index(k)
                                  if k in data[0] else 99)
                    with open(os.path.join(RES, name), "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=keys)
                        w.writeheader()
                        w.writerows(data)
    print("→ results/rl_runs.csv, results/rl_curve.csv")


if __name__ == "__main__":
    main()
