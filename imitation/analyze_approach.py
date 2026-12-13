"""접근 궤적 비교: 좌우 측정 오차가 클 때 전문가는 캔을 넘어뜨리고 PPO 정책은 왜 안 넘어뜨리나

  env -u PYTHONPATH ~/venvs/imitation/bin/python analyze_approach.py [--min-lat 6]
  → 표(표준출력), figures/rl_approach.png

analyze_rl.py 와 같은 평가 에피소드(σ 5 mm, 시드 2000000~) 중 좌우 측정 오차가 min-lat mm 이상인 것만.
손끝 위치는 캔의 *실제* 처음 위치 기준, 접근 방향 좌표 (앞뒤 s: 음수 = 캔 앞, 좌우, 높이 = 캔 중심 기준).
'쥐는 순간' = 처음으로 그리퍼 닫기 명령을 낸 주기.
"""
import argparse
import math
import os
from multiprocessing import Pool

import numpy as np
import torch

import rl
from expert import expert_action
from omx_env import CAN_HH, DQ_MAX, J1_OFF

HERE = os.path.dirname(os.path.abspath(__file__))
SEED0 = 2_000_000


def episode(args):
    P, seed, noise = args
    env = rl._env
    env.noise = noise
    o = env.reset(seed=seed)
    can0 = env.can_pos()
    u = (can0[:2] - J1_OFF[:2]) / np.linalg.norm(can0[:2] - J1_OFF[:2])
    v = np.array([-u[1], u[0]])
    lat_bias = float(env.can_bias[:2] @ v)
    sgn = 1.0 if lat_bias >= 0 else -1.0          # 좌우는 '측정이 틀린 방향' 을 + 로 맞춤
    traj, close_t, min_up = [], None, 1.0
    done = False
    while not done:
        if P is None:
            a = expert_action(o)
        else:
            y = rl._np_forward(P, o)
            a = np.append(np.tanh(y[:4]) * DQ_MAX, 1.0 if y[4] > 0 else -1.0)
        g = env.grip_pos()
        rel = g - can0
        q = env.q()
        traj.append((rel[:2] @ u, sgn * (rel[:2] @ v), rel[2], q[1] + q[2] + q[3],
                     float(np.linalg.norm(env.can_pos()[:2] - can0[:2])), env.can_up_z()))
        if close_t is None and a[4] > 0:
            close_t = env.t
        o, done = env.step(a)
        min_up = min(min_up, env.can_up_z())
        if close_t is not None and env.t > close_t + 10:
            pass
    tr = np.array(traj)
    k = close_t if close_t is not None else len(tr) - 1
    # 쥐기 직전 5주기(0.25 s) 손끝 속도
    k0 = max(0, k - 5)
    speed = float(np.linalg.norm(np.diff(tr[k0:k + 1, :3], axis=0), axis=1).mean() / 0.05) if k > k0 else 0.0
    # 접근 중(손끝이 캔 앞 6 cm 안에 들어온 뒤 ~ 쥐기 전) 캔이 기울어진 최대 각
    near = [i for i in range(k + 1) if tr[i, 0] > -0.06 and abs(tr[i, 2]) < 0.05]
    tilt = max((math.degrees(math.acos(min(1.0, tr[i, 5]))) for i in near), default=0.0)
    return dict(success=int(env.success()), tipped=int(min_up < math.cos(math.radians(45))),
                lat_bias=abs(lat_bias) * 1000, s=tr[k, 0] * 1000, lat=tr[k, 1] * 1000, z=tr[k, 2] * 1000,
                pitch=math.degrees(tr[k, 3]), push=tr[k, 4] * 1000, speed=speed * 1000, tilt=tilt,
                close_t=k * 0.05, path=tr[:k + 1, :3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--noise", type=float, default=0.005)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--min-lat", type=float, default=6.0)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    pols = {"expert": None}
    for s in range(3):
        pols[f"+PPO s{s}"] = torch.load(os.path.join(HERE, "ckpt", f"il_ppo_s{s}.pt"), weights_only=False).numpy_params()
    res = {}
    with Pool(a.workers, initializer=rl._init_worker) as pool:
        for name, P in pols.items():
            res[name] = pool.map(episode, [(P, SEED0 + i, a.noise) for i in range(a.n)], chunksize=10)
    sel = [i for i, e in enumerate(res["expert"]) if e["lat_bias"] >= a.min_lat]
    print(f"## 좌우 측정 오차 {a.min_lat:g} mm 이상인 에피소드 {len(sel)}개 (σ {a.noise * 1000:g} mm), 쥐는 순간 기준 평균\n")
    cols = [("success", "성공", "{:.0%}"), ("tipped", "캔 넘어짐", "{:.0%}"),
            ("s", "앞뒤 [mm]", "{:+.1f}"), ("lat", "좌우 (오차 방향 +) [mm]", "{:+.1f}"),
            ("z", "높이 (캔 중심 기준) [mm]", "{:+.1f}"), ("pitch", "손끝 아래 기울기 [°]", "{:+.1f}"),
            ("speed", "직전 손끝 속도 [mm/s]", "{:.0f}"), ("push", "캔 밀림 [mm]", "{:.1f}"),
            ("tilt", "접근 중 캔 최대 기울기 [°]", "{:.1f}"), ("close_t", "쥐는 시각 [s]", "{:.2f}")]
    print("| policy | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for name, eps in res.items():
        print(f"| {name} | " + " | ".join(c[2].format(np.mean([eps[i][c[0]] for i in sel])) for c in cols) + " |")

    print("\n## 비교: 좌우 측정 오차 2 mm 미만 (오차가 작을 때)\n")
    small = [i for i, e in enumerate(res["expert"]) if e["lat_bias"] < 2]
    print("| policy | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for name, eps in res.items():
        print(f"| {name} | " + " | ".join(c[2].format(np.mean([eps[i][c[0]] for i in small])) for c in cols) + " |")

    # 그림: 위에서 본 접근 경로 (캔 실제 위치 기준, 좌우는 오차 방향 +) + 옆에서 본 높이
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from summarize import GRID, TEXT2, setup_font
    setup_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), dpi=150)
    for name, col in (("expert", "#191919"), ("+PPO s1", "#7c4dff")):
        for j, i in enumerate(sel[:40]):
            p = res[name][i]["path"] * 1000
            m = p[:, 0] > -90
            kw = dict(color=col, lw=0.8, alpha=0.35, label=name if j == 0 else None)
            axes[0].plot(p[m, 0], p[m, 1], **kw)
            axes[1].plot(p[m, 0], p[m, 2], **kw)
    for ax in axes:
        ax.axvline(0, color=GRID, lw=1)
        ax.set_xlabel("손끝 앞뒤 위치, 캔 실제 중심 기준 [mm] (음수 = 캔 앞)")
    axes[0].axhspan(-4, 4, color=GRID, alpha=0.5, lw=0)
    axes[0].set_ylabel("좌우 [mm] (측정이 틀린 방향 +)")
    axes[1].set_ylabel("높이, 캔 중심 기준 [mm]")
    axes[0].set_title("위에서 본 접근 경로 (회색 띠 = 여유 ±4 mm)", color=TEXT2, fontsize=10)
    axes[1].set_title("옆에서 본 접근 경로", color=TEXT2, fontsize=10)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "rl_approach.png"))
    print("\n→ figures/rl_approach.png")


if __name__ == "__main__":
    main()
