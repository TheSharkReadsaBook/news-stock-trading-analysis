"""
eda.py
분석에 들어가는 데이터(panel.csv)의 탐색적 데이터 분석(EDA). 보고서·발표용 그래프와 기술통계 표를 만든다.

실행: python src/analysis/eda.py
결과: results/eda/ 폴더
  [표]
  0_quality.csv         데이터 품질: 컬럼별 결측 개수, 중복 행 점검 결과
  0_categorical.csv     범주형 변수 요약 (값별 개수·비율)
  0_numeric.csv         수치형 변수 요약 (개수, 평균, 표준편차, 최소, 사분위수, 최대, 왜도, 첨도)
  0_outliers.csv        이상값 점검 (IQR 1.5배 밖, |z| > 3 개수와 값 범위)
  [그림]
  0_hist.png            수치형 변수별 히스토그램
  0_box.png             수치형 변수별 상자그림 (이상값 확인)
  1_net_ratio.png       개인 순매수 비율 날짜별 추이 (회사별)
  2_buy_rate.png        개인이 산 날 비율: 회사별 · 요일별
  3_news_count.png      하루 기사 수 분포 (장 전 / 장중) + 기사 시각(시) 분포
  4_sentiment.png       장 전 뉴스 심리 날짜별 추이 (5거래일 이동평균)
  5_corr.png            변수 간 상관 히트맵 (+ corr.csv)
  6_buy_vs_sell.png     개인이 산 날 vs 판 날의 장 전 뉴스 심리 분포
"""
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

OUT = RES / "eda"
OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 한글 글꼴
_have = {f.name for f in fm.fontManager.ttflist}
for _f in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
    if _f in _have:
        plt.rcParams["font.family"] = _f
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, GRID = "#14213D", "#4A5568", "#E3E1DA"
BLUE, ORANGE = "#2A62C9", "#C45A1C"
COMP_COLOR = {"삼성전자": BLUE, "SK하이닉스": ORANGE}


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID); ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8, zorder=0); ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout(); fig.savefig(OUT / name, dpi=200); plt.close(fig)
    print(f"  저장: {OUT / name}")


# ---------------------------------------------------------------- 데이터
f = PROC / "panel.csv"
if not f.exists():
    _sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
df = pd.read_csv(f, parse_dates=["trade_date"]).sort_values(["company", "trade_date"])
asg = PROC / "news_assigned.csv"
asg = pd.read_csv(asg) if asg.exists() else None
if asg is not None and "used" in asg.columns:
    asg = asg[asg["used"] == 1]                    # 점수 계산에 실제로 쓴 기사만

print(f"panel.csv: {len(df)}행 (회사 {df['company'].nunique()}개 × 거래일 {df['trade_date'].nunique()}일), "
      f"{df['trade_date'].min():%Y-%m-%d} ~ {df['trade_date'].max():%Y-%m-%d}\n")

# ---------------------------------------------------------------- 변수 종류 나누기
# 0/1 로 된 변수 = 범주형 (값의 크기가 아니라 '해당하나/아니나'를 뜻함)
binary = [c for c in df.columns if c in ("buy", "buy_lag1", "pre_has_news", "intra_has_news", "is_hynix")
          or c.startswith("dow_")]
categorical = ["company"] + binary                           # 범주형: 회사 + 0/1 변수
numeric = [c for c in df.columns if c not in ("company", "trade_date") and c not in binary]
print(f"범주형 {len(categorical)}개: {categorical}")
print(f"수치형 {len(numeric)}개: {numeric}\n")

# ---------------------------------------------------------------- 0-1) 데이터 품질: 결측 · 중복
print("[0-1 데이터 품질]")
dup_key = int(df.duplicated(["company", "trade_date"]).sum())
dup_row = int(df.duplicated().sum())
miss = df.isna().sum()
print(f"  같은 회사·거래일이 두 번 이상 나온 행: {dup_key}개")
print(f"  모든 값이 똑같은 중복 행: {dup_row}개")
print(f"  결측값이 있는 컬럼: {', '.join(f'{c}({n})' for c, n in miss[miss > 0].items()) or '없음'}")
exp_days = df.groupby("company")["trade_date"].nunique()
print("  회사별 거래일 수: " + ", ".join(f"{c} {n}일" for c, n in exp_days.items()))
q = pd.DataFrame({"결측 개수": miss, "결측 비율(%)": (miss / len(df) * 100).round(2), "고유값 개수": df.nunique()})
q.loc["[중복] 같은 회사·거래일"] = [dup_key, None, None]
q.loc["[중복] 완전 중복 행"] = [dup_row, None, None]
q.to_csv(OUT / "0_quality.csv", encoding="utf-8-sig")
print(f"  저장: {OUT / '0_quality.csv'}\n")

# ---------------------------------------------------------------- 0-2) 범주형 변수 요약
print("[0-2 범주형 변수 요약]")
cat_rows = []
dd = df.copy()
dd["요일(trade_date에서)"] = dd["trade_date"].dt.dayofweek.map(dict(enumerate(["월", "화", "수", "목", "금"])))
for c in categorical + ["요일(trade_date에서)"]:
    col = dd[c].astype("Int64") if c != "company" and not c.startswith("요일") else dd[c]
    vc = col.value_counts(dropna=False).sort_index()
    print(f"  {c}: " + " | ".join(f"{k}: {v}개 ({v / len(dd):.1%})" for k, v in vc.items()))
    for k, v in vc.items():
        cat_rows.append({"변수": c, "값": k, "개수": int(v), "비율(%)": round(v / len(dd) * 100, 1)})
pd.DataFrame(cat_rows).to_csv(OUT / "0_categorical.csv", index=False, encoding="utf-8-sig")
print(f"  저장: {OUT / '0_categorical.csv'}\n")

# ---------------------------------------------------------------- 0-3) 수치형 변수 요약
print("[0-3 수치형 변수 요약]")
desc = df[numeric].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
desc.columns = ["개수", "평균", "표준편차", "최소", "Q1(25%)", "중앙값", "Q3(75%)", "최대"]
desc["왜도"] = df[numeric].skew()
desc["첨도"] = df[numeric].kurt()
desc.round(4).to_csv(OUT / "0_numeric.csv", encoding="utf-8-sig")
print(desc.round(3).to_string())
print("  * 왜도: 0이면 좌우 대칭, +면 오른쪽 꼬리(큰 값 쪽)가 김 / 첨도: 0보다 크면 극단값이 정규분포보다 많음")
print(f"  저장: {OUT / '0_numeric.csv'}\n")

# ---------------------------------------------------------------- 0-4) 이상값 점검
print("[0-4 이상값 점검]  IQR 기준: Q1 - 1.5×IQR 보다 작거나 Q3 + 1.5×IQR 보다 큰 값 / z 기준: |표준화 값| > 3")
out_rows = []
for c in numeric:
    v = df[c].dropna()
    q1, q3 = v.quantile(.25), v.quantile(.75); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m_iqr = (v < lo) | (v > hi)
    z = (v - v.mean()) / v.std() if v.std() > 0 else v * 0
    m_z = z.abs() > 3
    top = df.loc[m_z[m_z].index, ["company", "trade_date", c]].sort_values(c, key=abs, ascending=False).head(3)
    ex = "; ".join(f"{r.company} {r.trade_date:%Y-%m-%d} {getattr(r, c):.3f}" for r in top.itertuples()) if len(top) else ""
    out_rows.append({"변수": c, "정상 범위 하한(IQR)": round(lo, 4), "정상 범위 상한(IQR)": round(hi, 4),
                     "IQR 이상값 개수": int(m_iqr.sum()), "IQR 이상값 비율(%)": round(m_iqr.mean() * 100, 1),
                     "|z|>3 개수": int(m_z.sum()), "|z|>3 예시(최대 3개)": ex})
    print(f"  {c:<22} IQR 밖 {int(m_iqr.sum()):>3}개 ({m_iqr.mean():5.1%}) | |z|>3 {int(m_z.sum()):>3}개" + (f" | 예: {ex}" if ex else ""))
pd.DataFrame(out_rows).to_csv(OUT / "0_outliers.csv", index=False, encoding="utf-8-sig")
print("  * 기사 수·수익률처럼 원래 한쪽으로 치우친 변수는 IQR 이상값이 많이 잡힐 수 있음. 지우기 전에 실제 사건(급등락 등)인지 확인")
print("  * intra_ 변수는 장중 기사가 없는 날을 0으로 채워서 0이 많음 -> IQR 이상값이 많이 잡히는 것은 정상")
print(f"  저장: {OUT / '0_outliers.csv'}\n")

# ---------------------------------------------------------------- 0-5) 히스토그램 · 상자그림
ncol = 4
nrow = int(np.ceil(len(numeric) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.7 * nrow))
for ax, c in zip(axes.flat, numeric):
    v = df[c].dropna()
    ax.hist(v, bins=30, color=BLUE, alpha=0.85, zorder=3)
    ax.axvline(v.mean(), color=ORANGE, lw=1.2, label="평균")
    ax.axvline(v.median(), color=INK, lw=1.0, ls="--", label="중앙값")
    ax.set_title(c, loc="left", fontsize=9.5, color=INK); style(ax)
for ax in list(axes.flat)[len(numeric):]:
    ax.axis("off")
axes.flat[0].legend(frameon=False, fontsize=7.5)
fig.suptitle("수치형 변수 히스토그램 (주황 = 평균, 점선 = 중앙값)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "0_hist.png")

fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow))
for ax, c in zip(axes.flat, numeric):
    bp = ax.boxplot(df[c].dropna(), widths=0.5, patch_artist=True,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=ORANGE, markeredgecolor=ORANGE))
    bp["boxes"][0].set_facecolor("#AFC3EA"); bp["medians"][0].set_color(INK)
    ax.set_xticks([]); ax.set_title(c, loc="left", fontsize=9.5, color=INK); style(ax)
for ax in list(axes.flat)[len(numeric):]:
    ax.axis("off")
fig.suptitle("수치형 변수 상자그림 (주황 점 = IQR 기준 이상값)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "0_box.png")

# ---------------------------------------------------------------- 1) 개인 순매수 비율 추이
fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
for ax, (comp, g) in zip(axes, df.groupby("company")):
    colors = np.where(g["net_ratio"] > 0, BLUE, ORANGE)
    ax.bar(g["trade_date"], g["net_ratio"], color=colors, width=1.0, zorder=3)
    ax.plot(g["trade_date"], g["net_ratio"].rolling(20, min_periods=5).mean(), color=INK, lw=1.4, zorder=4, label="20거래일 이동평균")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_title(f"{comp}  (개인이 산 날 {g['buy'].mean():.1%})", loc="left", fontsize=10.5, color=INK)
    ax.set_ylabel("net_ratio", fontsize=9, color=MUTED); style(ax)
axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
fig.suptitle("개인 순매수 비율 추이 (파랑 = 순매수, 주황 = 순매도)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "1_net_ratio.png")

# ---------------------------------------------------------------- 2) 개인이 산 날 비율: 회사별 · 요일별
wd_name = ["월", "화", "수", "목", "금"]
df["요일"] = df["trade_date"].dt.dayofweek.map(dict(enumerate(wd_name)))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 2]})
r = df.groupby("company")["buy"].mean() * 100
b = axes[0].bar(r.index, r.values, color=[COMP_COLOR.get(c, BLUE) for c in r.index], width=0.55, zorder=3)
for bb, v in zip(b, r.values):
    axes[0].text(bb.get_x() + bb.get_width() / 2, v + 1, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
axes[0].set_title("회사별", loc="left", fontsize=10.5, color=INK)
w = df.groupby(["요일", "company"])["buy"].mean().unstack().reindex(wd_name) * 100
x = np.arange(len(w)); wid = 0.38
for i, comp in enumerate(w.columns):
    axes[1].bar(x + (i - 0.5) * wid, w[comp], wid, color=COMP_COLOR.get(comp, BLUE), label=comp, zorder=3)
axes[1].set_xticks(x); axes[1].set_xticklabels(w.index)
axes[1].set_title("요일별", loc="left", fontsize=10.5, color=INK)
axes[1].legend(frameon=False, fontsize=8.5)
for ax in axes:
    ax.axhline(df["buy"].mean() * 100, color=MUTED, lw=0.8, ls="--"); ax.set_ylim(0, 80)
    ax.set_ylabel("개인이 산 날 (%)", fontsize=9, color=MUTED); style(ax)
fig.suptitle(f"개인이 순매수한 날의 비율 (점선 = 전체 {df['buy'].mean():.1%})", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "2_buy_rate.png")

# ---------------------------------------------------------------- 3) 기사 수 분포 + 기사 시각
ncols = 3 if asg is not None else 2
fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 3.6))
for ax, (col, label) in zip(axes, [("pre_n_news", "장 전 기사 수"), ("intra_n_news", "장중 기사 수")]):
    top = int(np.ceil(df[col].quantile(0.95) / 5) * 5)          # 상위 5%는 마지막 칸에 모음
    ax.hist(df[col].clip(upper=top), bins=np.arange(0, top + 6, 5), color=BLUE if col.startswith("pre") else ORANGE,
            edgecolor="white", zorder=3)
    ax.set_title(f"{label} (하루, 중앙값 {df[col].median():.0f}건, 최대 {df[col].max():.0f}건)", loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel(f"기사 수 (BigQuery 목록 기준, {top}건 이상은 마지막 칸)", fontsize=9, color=MUTED)
    ax.set_ylabel("일수", fontsize=9, color=MUTED); style(ax)
if asg is not None:
    t = pd.to_datetime(asg["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Seoul")
    h = pd.DataFrame({"hour": t.dt.hour, "window": asg["window"]}).dropna()
    ax = axes[2]
    for win, color, lab in [("pre", BLUE, "장 전"), ("intra", ORANGE, "장중"), ("intra_report", "#9AA3B2", "장중 시황(제외)")]:
        c = h[h["window"] == win]["hour"].value_counts().reindex(range(24), fill_value=0)
        ax.bar(c.index, c.values, color=color, width=0.85, label=lab, zorder=3,
               bottom=None if win == "pre" else prev)
        prev = c if win == "pre" else prev + c
    ax.axvspan(9, 15.5, color="#F6E1D3", alpha=0.5, zorder=1)
    ax.set_title("기사 시각 분포 (한국 시간)", loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("시 (음영 = 장 운영 09:00~15:30)", fontsize=9, color=MUTED); ax.set_ylabel("기사 수", fontsize=9, color=MUTED)
    ax.set_xticks(range(0, 24, 3)); ax.legend(frameon=False, fontsize=8); style(ax)
save(fig, "3_news_count.png")

# ---------------------------------------------------------------- 4) 장 전 뉴스 심리 추이
sent = [c for c in ["pre_fb_net", "pre_kote_긍정감정", "pre_kote_부정감정"] if c in df.columns]
names = {"pre_fb_net": "금융 감성 (긍정 - 부정)", "pre_kote_긍정감정": "긍정감정 (기대·안심)", "pre_kote_부정감정": "부정감정 (불안·공포)"}
fig, axes = plt.subplots(len(sent), 1, figsize=(10, 2.3 * len(sent)), sharex=True)
axes = np.atleast_1d(axes)
for ax, c in zip(axes, sent):
    for comp, g in df.groupby("company"):
        ax.plot(g["trade_date"], g[c].rolling(5, min_periods=2).mean(), color=COMP_COLOR.get(comp, BLUE), lw=1.3, label=comp)
    ax.set_title(names.get(c, c), loc="left", fontsize=10.5, color=INK); style(ax)
axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
fig.suptitle("장 전 뉴스 심리 추이 (5거래일 이동평균)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "4_sentiment.png")

# ---------------------------------------------------------------- 5) 상관 히트맵
cols = [c for c in ["buy", "net_ratio", "buy_intensity", "pre_fb_net", "pre_kote_긍정감정", "pre_kote_부정감정", "pre_n_news",
                    "intra_fb_net", "intra_kote_긍정감정", "intra_kote_부정감정", "intra_n_news",
                    "buy_lag1", "net_ratio_lag1", "ret_lag1", "kospi_ret_lag1"] if c in df.columns and df[c].nunique() > 1]
cm = df[cols].corr()
fig, ax = plt.subplots(figsize=(9, 7.5))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8.5)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8.5)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = cm.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.6 else INK)
fig.colorbar(im, ax=ax, fraction=0.04)
ax.set_title("변수 간 상관계수 (빨강 = 같이 오름, 파랑 = 반대로 움직임)", loc="left", fontsize=11, color=INK)
save(fig, "5_corr.png")
cm.round(3).to_csv(OUT / "corr.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 6) 산 날 vs 판 날
fig, axes = plt.subplots(1, len(sent), figsize=(3.6 * len(sent), 3.8))
axes = np.atleast_1d(axes)
print("\n[개인이 산 날 vs 판 날: 장 전 뉴스 심리 평균]")
for ax, c in zip(axes, sent):
    data = [df.loc[df["buy"] == 0, c], df.loc[df["buy"] == 1, c]]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], [ORANGE, BLUE]):
        patch.set_facecolor(color); patch.set_alpha(0.55); patch.set_edgecolor(INK)
    for med in bp["medians"]:
        med.set_color(INK)
    m0, m1 = data[0].mean(), data[1].mean()
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"판 날\n평균 {m0:.3f}", f"산 날\n평균 {m1:.3f}"], fontsize=8.5)
    ax.set_title(names.get(c, c), loc="left", fontsize=10, color=INK); style(ax)
    print(f"  {names.get(c, c):<22} 판 날 {m0:.3f} | 산 날 {m1:.3f} | 차이 {m1 - m0:+.3f}")
fig.suptitle("개인이 판 날 vs 산 날의 장 전 뉴스 심리 (단순 비교, 통제변수 없음)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "6_buy_vs_sell.png")

print(f"\n완료: {OUT}")
