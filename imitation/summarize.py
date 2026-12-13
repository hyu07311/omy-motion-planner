"""results/runs.csv → figures/*.png + RESULTS.md"""
import csv
import os
import statistics
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"bc": "#257de0", "dart": "#f47230", "dagger": "#00b894"}      # 범주 순서 고정 (팔레트 1 · 2 · 3번)
MARK = {"bc": "o", "dart": "s", "dagger": "^"}
LABEL = {"bc": "BC (행동 복제)", "dart": "DART (시연에 잡음)", "dagger": "DAgger (β 혼합)", "expert": "스크립트 전문가"}


def setup_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for n in ["Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"]:
        if n in names:
            plt.rcParams["font.family"] = n
            break
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                         "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})


def load():
    rows = list(csv.DictReader(open(os.path.join(HERE, "results", "runs.csv"))))
    for r in rows:
        r["n_eps"], r["seed"] = int(r["n_eps"]), int(r["seed"])
        r["noise"], r["success"] = float(r["noise"]), float(r["success"])
    return rows


def agg(rows, key):
    g = defaultdict(list)
    for r in rows:
        g[key(r)].append(r["success"])
    return {k: (statistics.mean(v), min(v), max(v), len(v)) for k, v in g.items()}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 105)
    ax.tick_params(length=0)


def fig_data(rows):
    a = agg([r for r in rows if r["method"] != "expert" and r["noise"] == 0], lambda r: (r["method"], r["n_eps"]))
    ns = sorted({k[1] for k in a})
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for m in COLOR:
        mean = [a[(m, n)][0] * 100 for n in ns]
        lo = [a[(m, n)][1] * 100 for n in ns]
        hi = [a[(m, n)][2] * 100 for n in ns]
        ax.fill_between(ns, lo, hi, color=COLOR[m], alpha=0.12, lw=0)
        ax.plot(ns, mean, color=COLOR[m], lw=2, marker=MARK[m], ms=7, mec="white", mew=1.5, label=LABEL[m])
    ex = [r["success"] for r in rows if r["method"] == "expert" and r["noise"] == 0]
    if ex:
        ax.axhline(ex[0] * 100, color=TEXT2, ls="--", lw=1)
        ax.text(ns[0], ex[0] * 100 - 1.5, f"전문가 {ex[0]:.0%}", color=TEXT2, fontsize=8, va="top")
    ax.set_xscale("log")
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("학습 에피소드 수 (= 전문가 라벨 수 / 260)")
    ax.set_ylabel("성공률 [%]")
    ax.set_title("데이터 양별 성공률 — 선 = 시드 5개 평균, 띠 = 최소~최대", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "success_vs_data.png"))
    plt.close(fig)


def fig_noise(rows):
    a = agg([r for r in rows if r["method"] == "expert" or r["n_eps"] == 50], lambda r: (r["method"], r["noise"]))
    zs = sorted({k[1] for k in a})
    x = [z * 1000 for z in zs]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(x, [a[("expert", z)][0] * 100 for z in zs], color=TEXT2, lw=1.5, ls="--", marker="D", ms=6,
            mec="white", label=LABEL["expert"])
    for m in COLOR:
        ax.plot(x, [a[(m, z)][0] * 100 for z in zs], color=COLOR[m], lw=2, marker=MARK[m], ms=7, mec="white",
                mew=1.5, label=LABEL[m])
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.set_xlabel("캔 · 받침대 위치 측정 오차 σ [mm] (에피소드마다 고정 편향)")
    ax.set_ylabel("성공률 [%]")
    ax.set_title("측정 오차별 성공률 — 학습 에피소드 50개, 깨끗한 측정으로 학습", loc="left", color=TEXT, fontsize=11)
    style(ax)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "success_vs_noise.png"))
    plt.close(fig)


def write_md(rows):
    a = agg([r for r in rows if r["method"] != "expert" and r["noise"] == 0], lambda r: (r["method"], r["n_eps"]))
    ns = sorted({k[1] for k in a})
    L = ["# 결과", "", "재현: `run_experiments.py` (약 15분, CPU 10코어) → `summarize.py`", "",
         "## 데이터 양별 성공률 (측정 오차 없음, 시드 5개 평균 [최소~최대], 평가 에피소드 100개)", "",
         "| 학습 에피소드 | " + " | ".join(LABEL[m] for m in COLOR) + " |", "|---" * (len(COLOR) + 1) + "|"]
    for n in ns:
        L.append(f"| {n} | " + " | ".join(
            f"{a[(m, n)][0]:.0%} [{a[(m, n)][1]:.0%}~{a[(m, n)][2]:.0%}]" for m in COLOR) + " |")
    ex = {r["noise"]: r["success"] for r in rows if r["method"] == "expert"}
    b = agg([r for r in rows if r["method"] != "expert" and r["n_eps"] == 50], lambda r: (r["method"], r["noise"]))
    zs = sorted(ex)
    L += ["", "![데이터 양별 성공률](figures/success_vs_data.png)", "",
          "## 측정 오차별 성공률 (학습 에피소드 50개, 전문가는 평가 500개)", "",
          "| σ [mm] | " + LABEL["expert"] + " | " + " | ".join(LABEL[m] for m in COLOR) + " |",
          "|---" * (len(COLOR) + 2) + "|"]
    for z in zs:
        L.append(f"| {z * 1000:g} | {ex[z]:.0%} | " + " | ".join(f"{b[(m, z)][0]:.0%}" for m in COLOR) + " |")
    L += ["", "![측정 오차별 성공률](figures/success_vs_noise.png)", ""]
    open(os.path.join(HERE, "RESULTS.md"), "w", encoding="utf8").write("\n".join(L))


def main():
    setup_font()
    os.makedirs(FIG, exist_ok=True)
    rows = load()
    fig_data(rows)
    fig_noise(rows)
    write_md(rows)
    print("→ RESULTS.md, figures/")


if __name__ == "__main__":
    main()
