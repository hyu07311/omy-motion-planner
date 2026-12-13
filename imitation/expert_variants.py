"""변형 전문가 실험: PPO 가 찾은 전략(낮게 잡기 + 덜 정렬돼도 바로 쥐기)을 규칙에 넣으면 어떻게 되나

  env -u PYTHONPATH ~/venvs/imitation/bin/python expert_variants.py
  → results/expert_variants.csv, 표(표준출력)

1) 고르기: 쥐는 높이 grasp_dz × 정렬 허용 perp_tol 조합을 튜닝용 시드(900000~, 200개, σ 5 mm)에서 비교
2) 보고: σ 5 mm 에서 가장 좋은 조합과 원래 전문가를 최종 평가 시드(2000000~, 500개)에서 σ 0 · 2.5 · 5 · 10 mm 로 평가
"""
import csv
import os
from multiprocessing import Pool


from expert import expert_action
from omx_env import OmxCanEnv

HERE = os.path.dirname(os.path.abspath(__file__))
DZ = [0.0, -0.015, -0.025, -0.035, -0.045]
TOL = [0.006, 0.010, 0.015]
NOISES = [0.0, 0.0025, 0.005, 0.01]
TUNE_SEED0, FINAL_SEED0 = 900_000, 2_000_000


def chunk(args):
    dz, tol, noise, seeds = args
    env = OmxCanEnv(noise=noise)
    ok = 0
    for s in seeds:
        o = env.reset(seed=s)
        done = False
        while not done:
            o, done = env.step(expert_action(o, grasp_dz=dz, perp_tol=tol))
        ok += env.success()
    return ok


def evaluate(pool, dz, tol, noise, seed0, n, workers=10):
    seeds = list(range(seed0, seed0 + n))
    return sum(pool.map(chunk, [(dz, tol, noise, seeds[k::workers]) for k in range(workers)])) / n


def main():
    rows = []
    with Pool(10) as pool:
        print("## 1) 고르기: 튜닝용 시드 200개, σ 5 mm\n")
        print("| 쥐는 높이 (캔 중심 기준) | " + " | ".join(f"정렬 허용 {t * 1000:g} mm" for t in TOL) + " |")
        print("|---|" + "---|" * len(TOL))
        best = (-1, None)
        for dz in DZ:
            cells = []
            for tol in TOL:
                sr = evaluate(pool, dz, tol, 0.005, TUNE_SEED0, 200)
                rows.append({"stage": "tune", "grasp_dz": dz, "perp_tol": tol, "noise": 0.005, "success": sr})
                cells.append(f"{sr:.0%}")
                if sr > best[0]:
                    best = (sr, (dz, tol))
            print(f"| {dz * 1000:+g} mm | " + " | ".join(cells) + " |", flush=True)
        dz, tol = best[1]
        print(f"\n선택: 쥐는 높이 {dz * 1000:+g} mm, 정렬 허용 {tol * 1000:g} mm\n")
        print("## 2) 보고: 최종 평가 시드 500개\n")
        print("| expert | " + " | ".join(f"σ {z * 1000:g} mm" for z in NOISES) + " |")
        print("|---|" + "---|" * len(NOISES))
        for name, (d, t) in (("원래", (0.0, 0.006)), ("변형", (dz, tol))):
            cells = []
            for z in NOISES:
                sr = evaluate(pool, d, t, z, FINAL_SEED0, 500)
                rows.append({"stage": "final", "grasp_dz": d, "perp_tol": t, "noise": z, "success": sr})
                cells.append(f"{sr:.1%}")
            print(f"| {name} (높이 {d * 1000:+g} mm, 허용 {t * 1000:g} mm) | " + " | ".join(cells) + " |", flush=True)
    with open(os.path.join(HERE, "results", "expert_variants.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n→ results/expert_variants.csv")


if __name__ == "__main__":
    main()
