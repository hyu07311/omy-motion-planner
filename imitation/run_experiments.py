"""실험 실행: 데이터 양별 성공률 (BC · DART · DAgger) + 측정 노이즈별 성공률

  ~/venvs/imitation/bin/python run_experiments.py [--seeds 5] [--workers 10]
  → results/runs.csv  (그래프 · 표는 summarize.py)

평가: 학습에 안 쓴 시드의 에피소드 100개, 성공 = 캔이 받침대 위에 서 있고 그리퍼가 놓은 상태.
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

N_EPS = [10, 20, 50, 100]
NOISES = [0.0, 0.0025, 0.005, 0.01]
NOISE_N = 50                      # 노이즈 실험에 쓰는 학습 에피소드 수
METHODS = ["bc", "dart", "dagger"]
HERE = os.path.dirname(os.path.abspath(__file__))


def job(args):
    import torch
    torch.set_num_threads(1)
    from il import evaluate, run_bc, run_dagger, run_dart
    method, n, seed = args
    t = time.time()
    pi = {"bc": run_bc, "dart": run_dart, "dagger": run_dagger}[method](n, seed)
    train_s = time.time() - t
    rows = [{"method": method, "n_eps": n, "seed": seed, "noise": 0.0,
             "success": evaluate(pi, 100, 0.0), "train_s": round(train_s, 1)}]
    if n == NOISE_N:
        for z in NOISES[1:]:
            rows.append({"method": method, "n_eps": n, "seed": seed, "noise": z,
                         "success": evaluate(pi, 100, z), "train_s": round(train_s, 1)})
    print(f"{method:6s} n={n:3d} seed={seed} 성공 {rows[0]['success']:.2f} ({train_s:.0f}s)", flush=True)
    return rows


def expert_job(z):
    from il import evaluate
    return {"method": "expert", "n_eps": 0, "seed": 0, "noise": z, "success": evaluate(None, 500, z), "train_s": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    jobs = [(m, n, s) for n in N_EPS for m in METHODS for s in range(a.seeds)]
    jobs.sort(key=lambda j: -j[1])                       # 오래 걸리는 것부터
    with Pool(a.workers) as pool:
        expert = pool.map(expert_job, NOISES)
        rows = [r for rs in pool.imap_unordered(job, jobs) for r in rs]
    rows = expert + sorted(rows, key=lambda r: (r["method"], r["n_eps"], r["seed"], r["noise"]))
    with open(os.path.join(HERE, "results", "runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("→ results/runs.csv")


if __name__ == "__main__":
    main()
