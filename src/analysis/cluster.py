"""
cluster.py
비지도 학습: k-평균 군집화 (5주차 11·12쪽). 장 전 뉴스 심리가 비슷한 거래일끼리 묶는다.

  사용 변수 : 장 전 금융 감성, 장 전 긍정감정, 장 전 부정감정 (9시 전에 알 수 있는 값)
  목표변수  : 쓰지 않음 (비지도 학습). 순매수 여부는 묶은 뒤 군집별로 비교만 함
  표준화    : 세 변수의 크기가 달라(금융 감성 표준편차 0.20, 부정감정 0.04) 평균 0, 표준편차 1로 맞춘 뒤 묶음
              예측 모형이 아니라 탐색용이므로 전체 517행으로 맞춤
  군집 수 k : 2, 3, 4를 모두 실행
  실루엣 계수: k = 2 ~ 8 마다 계산해 비교 (군집 수를 고르는 참고값, 강의 자료 밖 방법)
              한 날이 자기 군집 안의 다른 날과는 가깝고 다른 군집과는 먼 정도. -1 ~ 1, 클수록 잘 나뉨
  군집 번호 : 군집 중심의 장 전 금융 감성이 낮은 순서로 1, 2, 3, ...

실행
  python src/analysis/cluster.py

결과 (results/cluster/)
  cluster_summary.csv : k·군집별 날 수, 세 변수 평균(원래 단위), 순매수일 수·비율
  cluster_days.csv    : 회사·날짜별 군집 번호 (k = 2, 3, 4)
  cluster_scatter.png : 장 전 금융 감성(가로) × 장 전 부정감정(세로), 색 = 군집, × = 군집 중심
  cluster_silhouette.csv / .png : k = 2 ~ 8 실루엣 계수
"""
import sys
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC, RES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

OUT = RES / "cluster"
OUT.mkdir(parents=True, exist_ok=True)
KS = [2, 3, 4]
KS_SIL = list(range(2, 9))   # 실루엣 계수를 비교할 k
SEED = 42
FEATURES = {"pre_fb_net": "장 전 금융 감성",
            "pre_kote_긍정감정": "장 전 긍정감정",
            "pre_kote_부정감정": "장 전 부정감정"}

# 한글 글꼴·색 (eda.py 와 같게)
_have = {f.name for f in fm.fontManager.ttflist}
for _f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
    if _f in _have:
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E1DA"
COLORS = ["#2A62C9", "#C45A1C", "#2E8B57", "#7B4FA0"]   # 군집 1, 2, 3, 4


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)


def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    df = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    cols = list(FEATURES)
    X = df[cols].values.astype(float)
    Z = StandardScaler().fit_transform(X)
    print(f"행 {len(df)} | 변수: {', '.join(FEATURES.values())} | k = {KS}")

    days = df[["trade_date", "company", "buy"]].copy()
    rows = []
    fig, axes = plt.subplots(1, len(KS), figsize=(4.2 * len(KS), 4.0), sharex=True, sharey=True)
    for ax, k in zip(np.atleast_1d(axes), KS):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        # 군집 번호: 중심의 장 전 금융 감성이 낮은 순서로 1..k
        order = np.argsort(km.cluster_centers_[:, 0])
        relabel = {old: new + 1 for new, old in enumerate(order)}
        lab = np.array([relabel[c] for c in km.labels_])
        days[f"군집_k{k}"] = lab
        for c in range(1, k + 1):
            m = lab == c
            rows.append({"k": k, "군집": c, "날 수": int(m.sum()),
                         **{f"평균 {FEATURES[v]}": df.loc[m, v].mean() for v in cols},
                         "순매수일 수": int(df.loc[m, "buy"].sum()), "순매수일 비율": df.loc[m, "buy"].mean()})
            ax.scatter(df.loc[m, "pre_fb_net"], df.loc[m, "pre_kote_부정감정"], s=12, alpha=.7,
                       color=COLORS[c - 1], edgecolor="white", linewidth=.4, label=f"군집 {c} ({m.sum()}일)", zorder=2)
            ax.scatter(df.loc[m, "pre_fb_net"].mean(), df.loc[m, "pre_kote_부정감정"].mean(), marker="X", s=90,
                       color=COLORS[c - 1], edgecolor=INK, linewidth=1, zorder=3)
        ax.set_title(f"k = {k}", loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("장 전 금융 감성", fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        style(ax)
    np.atleast_1d(axes)[0].set_ylabel("장 전 부정감정", fontsize=9, color=MUTED)
    fig.suptitle("k-평균 군집화: 장 전 뉴스 심리 (× = 군집 중심)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "cluster_scatter.png", dpi=200); plt.close(fig)

    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "cluster_summary.csv", index=False, encoding="utf-8-sig")
    days.drop(columns="buy").to_csv(OUT / "cluster_days.csv", index=False, encoding="utf-8-sig")
    print(summ.round(3).to_string(index=False))
    # 실루엣 계수 (k = 2 ~ 8, 같은 표준화 자료·같은 설정)
    sil = pd.DataFrame([{"k": k, "실루엣 계수": silhouette_score(Z, KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(Z))}
                        for k in KS_SIL])
    sil.to_csv(OUT / "cluster_silhouette.csv", index=False, encoding="utf-8-sig")
    best = int(sil.loc[sil["실루엣 계수"].idxmax(), "k"])
    print("\n=== 실루엣 계수 (클수록 군집이 잘 나뉨) ===")
    print(sil.round(3).to_string(index=False))
    print(f"  가장 큰 k = {best}")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(sil["k"], sil["실루엣 계수"], color=COLORS[0], marker="o", lw=2, zorder=3)
    ax.scatter([best], [sil["실루엣 계수"].max()], s=110, facecolor="none", edgecolor=COLORS[1], lw=2, zorder=4)
    for k, v in zip(sil["k"], sil["실루엣 계수"]):
        ax.text(k, v + 0.006, f"{v:.3f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(KS_SIL); ax.set_xlabel("군집 수 k", fontsize=9, color=MUTED); ax.set_ylabel("실루엣 계수", fontsize=9, color=MUTED)
    style(ax)
    fig.suptitle(f"k-평균 군집 수별 실루엣 계수 (주황 원 = 가장 큰 k = {best})", x=0.01, ha="left", fontsize=11.5, color=INK)
    fig.tight_layout(); fig.savefig(OUT / "cluster_silhouette.png", dpi=200); plt.close(fig)

    print(f"\n저장: {OUT / 'cluster_summary.csv'}, {OUT / 'cluster_days.csv'}, {OUT / 'cluster_scatter.png'}, "
          f"{OUT / 'cluster_silhouette.csv'}, {OUT / 'cluster_silhouette.png'}")


if __name__ == "__main__":
    main()
