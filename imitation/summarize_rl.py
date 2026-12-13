"""results/rl_runs.csv · rl_curve.csv → figures/rl_*.png + 표(마크다운, 표준출력)"""
import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from summarize import GRID, TEXT2, setup_font, style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
COLOR = {"il": "#00b894", "il_ppo": "#7c4dff", "expert": "#191919"}
LABEL = {"il": "모방학습만 (DAgger)", "il_ppo": "모방학습 + PPO", "expert": "scripted expert"}
NOISES = [0.0, 0.0025, 0.005, 0.01]


def load(name):
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", name))))
    for r in rows:
        for k, v in r.items():
            if k != "method" and v != "":
                r[k] = float(v)
    return rows


def agg(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["noise"])].append(r["success"] * 100)
    return {k: (statistics.mean(v), min(v), max(v), len(v)) for k, v in g.items()}


def table(a):
    out = ["| 방법 | " + " | ".join(f"σ {z * 1000:g} mm" for z in NOISES) + " |",
           "|---|" + "---|" * len(NOISES)]
    for m in ["expert", "il", "il_ppo"]:
        cells = []
        for z in NOISES:
            mean, lo, hi, n = a[(m, z)]
            cells.append(f"{mean:.0f}%" if n == 1 else f"{mean:.0f}% [{lo:.0f}~{hi:.0f}]")
        out.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def fig_noise(a):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    xs = [z * 1000 for z in NOISES]
    for m in ["expert", "il", "il_ppo"]:
        mean = [a[(m, z)][0] for z in NOISES]
        ls = "--" if m == "expert" else "-"
        ax.plot(xs, mean, ls, color=COLOR[m], lw=2, marker="o", ms=5, label=LABEL[m])
        if a[(m, NOISES[0])][3] > 1:
            ax.fill_between(xs, [a[(m, z)][1] for z in NOISES], [a[(m, z)][2] for z in NOISES],
                            color=COLOR[m], alpha=0.12, lw=0)
    style(ax)
    ax.set_xticks(xs)
    ax.set_xlabel("측정 오차 σ [mm]")
    ax.set_ylabel("성공률 [%]")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rl_success_vs_noise.png"))


def fig_curve(curve, a):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150, sharey=True)
    for ax, key, z, title in ((axes[0], "success_0", 0.0, "측정 오차 없음"),
                              (axes[1], "success_5mm", 0.005, "측정 오차 σ 5 mm")):
        for m in ["il_ppo"]:
            g = defaultdict(list)
            for r in curve:
                if r["method"] == m:
                    g[r["episodes"]].append(r[key] * 100)
            xs = sorted(g)
            ax.plot(xs, [statistics.mean(g[x]) for x in xs], color=COLOR[m], lw=2, label=LABEL[m])
            ax.fill_between(xs, [min(g[x]) for x in xs], [max(g[x]) for x in xs], color=COLOR[m], alpha=0.12, lw=0)
        ax.axhline(a[("expert", z)][0], color=COLOR["expert"], ls="--", lw=1.2, label=LABEL["expert"])
        style(ax)
        ax.set_title(title, color=TEXT2, fontsize=10)
        ax.set_xlabel("PPO 학습 에피소드 수")
    axes[0].set_ylabel("성공률 [%] (시드 평균, 범위 = 최소~최대)")
    axes[1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "rl_curve.png"))


def main():
    setup_font()
    plt.rcParams.update({"axes.edgecolor": GRID})
    a = agg(load("rl_runs.csv"))
    fig_noise(a)
    fig_curve(load("rl_curve.csv"), a)
    print(table(a))
    # PPO 단독(무작위 초기화)은 메인 표 · 그래프에서 빼고 한 줄로만 (README 참고)
    if ("ppo", 0.0) in a:
        print("\nPPO 단독 (무작위 초기화, 같은 예산): " + " / ".join(f"σ {z * 1000:g} mm {a[('ppo', z)][0]:.0f}%"
                                                         for z in NOISES))


if __name__ == "__main__":
    main()
