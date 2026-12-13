"""행동 분석: 측정 오차가 있을 때 전문가와 모방학습 + PPO 정책은 무엇이 다른가

  env -u PYTHONPATH ~/venvs/imitation/bin/python analyze_rl.py [--noise 0.005] [--n 500]
  → results/rl_behavior.csv (에피소드별), 요약 표(표준출력), figures/rl_bias.png

같은 평가 에피소드(시드 2000000~, 캔 · 받침대 위치와 측정 편향이 같음)를 전문가와 각 정책으로 실행해 비교한다.
- 실패 원인: 캔 넘어짐 / 못 집음(들어 올린 적 없음) / 들었지만 잘못 놓음 / 받침대 위인데 안 놓음
- 쥐기 시도 = 그리퍼 열림 → 닫힘 명령 전환 횟수 (2번 이상이면 재시도)
- 집기 전 캔 밀림 = 처음 들어 올리기 전까지 캔이 바닥에서 움직인 최대 거리
- 측정 편향을 접근 방향(팔 → 캔) 기준 좌우 · 앞뒤 성분으로 나눔
"""
import argparse
import csv
import math
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np
import torch

import rl
from expert import expert_action
from omx_env import CAN_HH, DQ_MAX, J1_OFF

HERE = os.path.dirname(os.path.abspath(__file__))
SEED0 = 2_000_000
CAUSES = ["success", "tipped", "not_grasped", "misplaced", "not_released"]
CAUSE_KO = {"success": "성공", "tipped": "캔 넘어짐", "not_grasped": "못 집음",
            "misplaced": "들었지만 잘못 놓음", "not_released": "안 놓음"}


def episode(args):
    P, seed, noise = args
    env = rl._env
    env.noise = noise
    o = env.reset(seed=seed)
    can0 = env.can_pos()
    u = (can0[:2] - J1_OFF[:2]) / np.linalg.norm(can0[:2] - J1_OFF[:2])
    bias_rad = float(env.can_bias[:2] @ u)
    bias_lat = float(env.can_bias[0] * -u[1] + env.can_bias[1] * u[0])
    closes, prev_g, push, lifted, min_up, t_lift = 0, -1.0, 0.0, False, 1.0, None
    done = False
    while not done:
        if P is None:
            a = expert_action(o)
        else:
            y = rl._np_forward(P, o)
            a = np.append(np.tanh(y[:4]) * DQ_MAX, 1.0 if y[4] > 0 else -1.0)
        if a[4] > 0 and prev_g <= 0:
            closes += 1
        prev_g = a[4]
        o, done = env.step(a)
        c = env.can_pos()
        min_up = min(min_up, env.can_up_z())
        if not lifted:
            if c[2] > CAN_HH + 0.015:
                lifted, t_lift = True, env.t
            else:
                push = max(push, float(np.linalg.norm(c[:2] - can0[:2])))
    succ = env.success()
    c, s = env.can_pos(), env.stand_pos()
    if succ:
        cause = "success"
    elif min_up < math.cos(math.radians(45)):
        cause = "tipped"
    elif not lifted:
        cause = "not_grasped"
    elif np.linalg.norm(c[:2] - s[:2]) < 0.02 and env.can_up_z() > 0.96:
        cause = "not_released"
    else:
        cause = "misplaced"
    return dict(seed=seed, success=int(succ), cause=cause, grasp_attempts=closes, push_mm=round(push * 1000, 1),
                t_lift=t_lift if t_lift is not None else "", bias_lat_mm=round(bias_lat * 1000, 2),
                bias_rad_mm=round(bias_rad * 1000, 2))


def run(pool, P, n, noise):
    return pool.map(episode, [(P, SEED0 + i, noise) for i in range(n)], chunksize=10)


def summary(name, eps):
    n = len(eps)
    cnt = Counter(e["cause"] for e in eps)
    att = [e["grasp_attempts"] for e in eps]
    lifts = [e["t_lift"] for e in eps if e["t_lift"] != ""]
    return (f"| {name} | {cnt['success'] / n:.1%} | "
            + " | ".join(f"{cnt[c] / n:.1%}" for c in CAUSES[1:])
            + f" | {np.mean([x >= 2 for x in att]):.1%} | {np.mean([e['push_mm'] for e in eps]):.1f}"
            + f" | {np.mean(lifts) * 0.05:.1f} s |")


def lateral_table(results, bins=(0, 2, 4, 6, 8, 30)):
    out = ["| 좌우 측정 오차 크기 [mm] | 에피소드 수 | " + " | ".join(results) + " |",
           "|---|---|" + "---|" * len(results)]
    for lo, hi in zip(bins[:-1], bins[1:]):
        idx = [i for i, e in enumerate(next(iter(results.values()))) if lo <= abs(e["bias_lat_mm"]) < hi]
        cells = [f"{np.mean([eps[i]['success'] for i in idx]):.0%}" for eps in results.values()]
        out.append(f"| {lo}~{hi} | {len(idx)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def fig_bias(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from summarize import GRID, TEXT2, setup_font
    setup_font()
    names = list(results)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4.0), dpi=150, sharey=True)
    for ax, nm in zip(axes, names):
        eps = results[nm]
        for ok, col, lab in ((1, "#00b894", "성공"), (0, "#e0245e", "실패")):
            xs = [e["bias_lat_mm"] for e in eps if e["success"] == ok]
            ys = [e["bias_rad_mm"] for e in eps if e["success"] == ok]
            ax.scatter(xs, ys, s=7, color=col, alpha=0.6, lw=0, label=lab)
        ax.axvspan(-4, 4, color=GRID, alpha=0.5, lw=0)
        ax.set_title(f"{nm} ({np.mean([e['success'] for e in eps]):.0%})", color=TEXT2, fontsize=10)
        ax.set_xlabel("캔 측정 오차, 접근 방향의 좌우 [mm]")
        ax.set_aspect("equal")
        ax.set_xlim(-16, 16)
        ax.set_ylim(-16, 16)
    axes[0].set_ylabel("캔 측정 오차, 접근 방향의 앞뒤 [mm]")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("회색 띠 = 그리퍼를 연 상태의 한쪽 여유 4 mm", color=TEXT2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    results = {}
    with Pool(a.workers, initializer=rl._init_worker) as pool:
        results["expert"] = run(pool, None, a.n, a.noise)
        for s in range(a.seeds):
            base = torch.load(os.path.join(HERE, "ckpt", f"dagger_dr50_s{s}.pt"), weights_only=False)
            results[f"모방학습 s{s}"] = run(pool, rl.Actor(base).numpy_params(), a.n, a.noise)
            actor = torch.load(os.path.join(HERE, "ckpt", f"il_ppo_s{s}.pt"), weights_only=False)
            results[f"+PPO s{s}"] = run(pool, actor.numpy_params(), a.n, a.noise)
    rows = [dict(policy=k, **e) for k, v in results.items() for e in v]
    with open(os.path.join(HERE, "results", "rl_behavior.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"## 측정 오차 σ {a.noise * 1000:g} mm, 평가 에피소드 {a.n}개\n")
    print("| policy | " + " | ".join(CAUSE_KO[c] for c in CAUSES)
          + " | 쥐기 재시도 | 집기 전 캔 밀림 [mm] | 들어 올린 시각 |")
    print("|---|" + "---|" * (len(CAUSES) + 3))
    for k, v in results.items():
        print(summary(k, v))

    exp = results["expert"]
    print("\n## 같은 에피소드 짝 비교 (expert 기준)\n")
    print("| policy | expert 실패 → policy 성공 | expert 성공 → policy 실패 |")
    print("|---|---|---|")
    for k, v in results.items():
        if k == "expert":
            continue
        fix = sum(1 for e, p in zip(exp, v) if not e["success"] and p["success"])
        brk = sum(1 for e, p in zip(exp, v) if e["success"] and not p["success"])
        print(f"| {k} | {fix} / {sum(1 - e['success'] for e in exp)} | {brk} / {sum(e['success'] for e in exp)} |")

    print("\n## 좌우 측정 오차별 성공률\n")
    keep = {k: v for k, v in results.items() if k == "expert" or k.endswith("s0") or k.startswith("+PPO")}
    print(lateral_table(keep))
    fig_bias({k: results[k] for k in ["expert", "모방학습 s0", "+PPO s0"]},
             os.path.join(HERE, "figures", "rl_bias.png"))
    print("\n→ results/rl_behavior.csv, figures/rl_bias.png")


if __name__ == "__main__":
    main()
