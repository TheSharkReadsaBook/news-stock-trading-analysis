"""
eda.py
분석에 들어가는 데이터(panel.csv)의 탐색적 데이터 분석(EDA). 보고서·발표용 그래프와 기술통계 표를 만든다.

실행: python src/analysis/eda.py
결과: results/eda/ 폴더
  [표]
  0_quality.csv         데이터 품질: 컬럼별 결측 개수, 중복 행 점검 결과
  0_categorical.csv     범주형 변수 요약 (값별 개수·비율)
  0_numeric.csv         수치형 변수 요약 (개수, 평균, 표준편차, 최소, 사분위수, 최대, 왜도, 첨도)
  0_outliers.csv        이상값 점검 (IQR 1.5배 밖 개수와 대표 사례)
  [그림]
  0_hist.png            수치형 변수별 히스토그램
  0_box.png             수치형 변수별 상자그림 (이상값 확인)
  1_net_ratio.png       순매수 비율 날짜별 추이 (회사별)
  2_buy_rate.png        순매수일 비율: 회사별 · 요일별
  3_news_count.png      기사 시각 분포 (장 전 / 장중, 시황 기사 포함)
  4_sentiment.png       장 전(왼쪽) · 장중(오른쪽) 뉴스 심리 날짜별 추이 (5거래일 이동평균)
  5_corr.png            변수 간 상관 히트맵 (+ corr.csv). 매매 / 장 전 뉴스 / 장중 뉴스 묶음 경계선
  6_buy_vs_sell.png     순매수일 vs 순매도일의 장 전 · 장중 뉴스 심리 분포
  7_outliers_direction.csv  감성 이상값 아래쪽·위쪽 개수와 정상 범위
  7_outliers_news.csv   이상값마다 그날 개인 매매와 그날 점수에 쓴 기사 제목·기사 점수
  7_outliers_buy.csv    변수·방향별 그날 개인 순매수일 비율
  8_news_per_day.csv   하루 기사 수 분포 (1건 / 2~4건 / 5~9건 / 10건인 날 수)

분석에 쓰는 변수: 순매수 여부(종속변수), 장 전 금융 감성·긍정감정·부정감정(독립변수).
참고용으로 함께 보는 변수: 순매수 비율·매수 비중, 장중 금융 감성·긍정감정·부정감정(모형에는 안 씀).
장중 값은 장중 기사가 있는 날만 씀 (panel.csv 에서 장중 기사가 없는 날은 0으로 채워져 있어 결측으로 바꿈).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import CRAWL, PROC, RES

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


# 보고서와 같은 한글 이름
LABEL = {"buy": "순매수 여부", "net_ratio": "순매수 비율", "buy_intensity": "매수 비중",
         "pre_fb_net": "장 전 금융 감성", "pre_kote_긍정감정": "장 전 긍정감정", "pre_kote_부정감정": "장 전 부정감정",
         "intra_fb_net": "장중 금융 감성", "intra_kote_긍정감정": "장중 긍정감정", "intra_kote_부정감정": "장중 부정감정",
         "company": "회사"}


def lab(c):
    return LABEL.get(c, c)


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
SENT = ["pre_fb_net", "pre_kote_긍정감정", "pre_kote_부정감정"]               # 독립변수
INTRA = [c for c in ["intra_fb_net", "intra_kote_긍정감정", "intra_kote_부정감정"] if c in df.columns]   # EDA 참고 (모형 미사용)
categorical = ["company", "buy"]                                             # 범주형
numeric = [c for c in ["net_ratio", "buy_intensity"] + SENT + INTRA if c in df.columns]   # 수치형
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
if INTRA and "intra_has_news" in df.columns:
    ih = df.groupby("company")["intra_has_news"].agg(["sum", "size"])
    print("  장중 기사가 있는 날: " + ", ".join(f"{c} {int(r['sum'])}일 / {int(r['size'])}일" for c, r in ih.iterrows())
          + f" (전체 {int(df['intra_has_news'].sum())}행)")
    df.loc[df["intra_has_news"] == 0, INTRA] = np.nan     # 장중 기사가 없는 날의 0은 '값 없음'으로
print(f"  저장: {OUT / '0_quality.csv'}\n")

# ---------------------------------------------------------------- 0-2) 범주형 변수 요약
print("[0-2 범주형 변수 요약]")
cat_rows = []
dd = df.copy()
dd["요일(trade_date에서)"] = dd["trade_date"].dt.dayofweek.map(dict(enumerate(["월", "화", "수", "목", "금"])))
for c in categorical + ["요일(trade_date에서)"]:
    name = lab(c) if not c.startswith("요일") else "요일"
    col = dd[c].astype("Int64") if c != "company" and not c.startswith("요일") else dd[c]
    vc = col.value_counts(dropna=False).sort_index()
    print(f"  {name}: " + " | ".join(f"{k}: {v}개 ({v / len(dd):.1%})" for k, v in vc.items()))
    for k, v in vc.items():
        cat_rows.append({"변수": name, "값": k, "개수": int(v), "비율(%)": round(v / len(dd) * 100, 1)})
pd.DataFrame(cat_rows).to_csv(OUT / "0_categorical.csv", index=False, encoding="utf-8-sig")
print(f"  저장: {OUT / '0_categorical.csv'}\n")

# ---------------------------------------------------------------- 0-3) 수치형 변수 요약
print("[0-3 수치형 변수 요약]")
desc = df[numeric].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]]
desc.columns = ["개수", "평균", "표준편차", "최소", "Q1(25%)", "중앙값", "Q3(75%)", "최대"]
desc["왜도"] = df[numeric].skew()
desc["첨도"] = df[numeric].kurt()
desc.index = [lab(c) for c in desc.index]
desc.round(4).to_csv(OUT / "0_numeric.csv", encoding="utf-8-sig")
print(desc.round(3).to_string())
print("  * 왜도: 0이면 좌우 대칭, +면 오른쪽 꼬리(큰 값 쪽)가 김 / 첨도: 0보다 크면 극단값이 정규분포보다 많음")
print(f"  저장: {OUT / '0_numeric.csv'}\n")

# ---------------------------------------------------------------- 0-4) 이상값 점검
print("[0-4 이상값 점검]  IQR 기준: Q1 - 1.5×IQR 보다 작거나 Q3 + 1.5×IQR 보다 큰 값")
out_rows = []
for c in numeric:
    v = df[c].dropna()
    q1, q3 = v.quantile(.25), v.quantile(.75); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    m_iqr = (v < lo) | (v > hi)
    med = v.median()                                                       # 대표 사례: 중앙값에서 가장 먼 이상값
    top = df.loc[m_iqr[m_iqr].index, ["company", "trade_date", c]]
    top = top.reindex((top[c] - med).abs().sort_values(ascending=False).index).head(3)
    ex = "; ".join(f"{r.company} {r.trade_date:%Y-%m-%d} {getattr(r, c):.3f}" for r in top.itertuples()) if len(top) else ""
    out_rows.append({"변수": lab(c), "정상 범위 하한(IQR)": round(lo, 4), "정상 범위 상한(IQR)": round(hi, 4),
                     "이상값 개수 (IQR 기준)": int(m_iqr.sum()), "이상값 비율(%)": round(m_iqr.mean() * 100, 1),
                     "대표 사례(최대 3개)": ex})
    print(f"  {lab(c):<10} 이상값 {int(m_iqr.sum()):>3}개 ({m_iqr.mean():5.1%})" + (f" | 예: {ex}" if ex else ""))
pd.DataFrame(out_rows).to_csv(OUT / "0_outliers.csv", index=False, encoding="utf-8-sig")
print("  * 지우기 전에 실제 사건(노사 협상 보도 등)인지 확인")
print(f"  저장: {OUT / '0_outliers.csv'}\n")

# ---------------------------------------------------------------- 0-5) 히스토그램 · 상자그림
ncol = 3
nrow = int(np.ceil(len(numeric) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.7 * nrow), squeeze=False)
for ax, c in zip(axes.flat, numeric):
    v = df[c].dropna()
    ax.hist(v, bins=30, color=BLUE, alpha=0.85, zorder=3)
    ax.axvline(v.mean(), color=ORANGE, lw=1.2, label="평균")
    ax.axvline(v.median(), color=INK, lw=1.0, ls="--", label="중앙값")
    ax.set_title(lab(c), loc="left", fontsize=9.5, color=INK); style(ax)
for ax in list(axes.flat)[len(numeric):]:
    ax.axis("off")
axes.flat[0].legend(frameon=False, fontsize=7.5)
fig.suptitle("수치형 변수 히스토그램 (주황 = 평균, 점선 = 중앙값)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "0_hist.png")

fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), squeeze=False)
for ax, c in zip(axes.flat, numeric):
    bp = ax.boxplot(df[c].dropna(), widths=0.5, patch_artist=True,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=ORANGE, markeredgecolor=ORANGE))
    bp["boxes"][0].set_facecolor("#AFC3EA"); bp["medians"][0].set_color(INK)
    ax.set_xticks([]); ax.set_title(lab(c), loc="left", fontsize=9.5, color=INK); style(ax)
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
    ax.set_title(f"{comp}  (순매수일 {g['buy'].mean():.1%})", loc="left", fontsize=10.5, color=INK)
    ax.set_ylabel("순매수 비율", fontsize=9, color=MUTED); style(ax)
axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
fig.suptitle("순매수 비율 추이 (파랑 = 순매수, 주황 = 순매도)", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "1_net_ratio.png")

# ---------------------------------------------------------------- 2) 순매수일 비율: 회사별 · 요일별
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
    ax.set_ylabel("순매수일 비율 (%)", fontsize=9, color=MUTED); style(ax)
fig.suptitle(f"순매수일 비율 (점선 = 전체 {df['buy'].mean():.1%})", x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "2_buy_rate.png")

# ---------------------------------------------------------------- 3) 기사 시각 분포
if asg is not None:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    t = pd.to_datetime(asg["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Seoul")
    h = pd.DataFrame({"hour": t.dt.hour, "window": asg["window"]}).dropna()
    prev = None
    for wins, color, wlab in [(["pre"], BLUE, "장 전"), (["intra"], ORANGE, "장중")]:
        c = h[h["window"].isin(wins)]["hour"].value_counts().reindex(range(24), fill_value=0)
        ax.bar(c.index, c.values, color=color, width=0.85, label=wlab, zorder=3, bottom=prev)
        prev = c if prev is None else prev + c
    ax.axvspan(9, 15.5, color="#F6E1D3", alpha=0.5, zorder=1)
    ax.set_title("기사 시각 분포 (한국 시간)", loc="left", fontsize=10.5, color=INK)
    ax.set_xlabel("시 (음영 = 장 운영 09:00~15:30)", fontsize=9, color=MUTED); ax.set_ylabel("기사 수", fontsize=9, color=MUTED)
    ax.set_xticks(range(0, 24, 3)); ax.legend(frameon=False, fontsize=8); style(ax)
    save(fig, "3_news_count.png")

# ---------------------------------------------------------------- 4) 장 전 뉴스 심리 추이
sent = [c for c in SENT if c in df.columns]
names = {c: lab(c) for c in sent + INTRA}
pairs = [(p, p.replace("pre_", "intra_")) for p in sent]
ncols = 2 if INTRA else 1
fig, axes = plt.subplots(len(sent), ncols, figsize=(7 * ncols, 2.3 * len(sent)), sharex=True, squeeze=False)
for r, (pc, ic) in enumerate(pairs):
    for k, c in enumerate([pc, ic][:ncols]):
        ax = axes[r, k]
        for comp, g in df.groupby("company"):
            ax.plot(g["trade_date"], g[c].rolling(5, min_periods=2).mean(), color=COMP_COLOR.get(comp, BLUE), lw=1.2, label=comp)
        ax.set_title(names.get(c, c), loc="left", fontsize=10.5, color=INK); style(ax)
    if ncols == 2:   # 같은 변수는 장 전·장중 세로축을 맞춤
        lo = min(axes[r, 0].get_ylim()[0], axes[r, 1].get_ylim()[0]); hi = max(axes[r, 0].get_ylim()[1], axes[r, 1].get_ylim()[1])
        axes[r, 0].set_ylim(lo, hi); axes[r, 1].set_ylim(lo, hi)
axes[0, 0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper right")
fig.suptitle("뉴스 심리 추이 (5거래일 이동평균)" + (" — 왼쪽 장 전, 오른쪽 장중(장중 기사가 있는 날만)" if ncols == 2 else ""),
             x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "4_sentiment.png")

# ---------------------------------------------------------------- 5) 상관 히트맵
groups = [("매매", ["buy", "net_ratio", "buy_intensity"]), ("장 전 뉴스", SENT), ("장중 뉴스", INTRA)]
cols, bounds = [], []
for _, g in groups:
    cols += [c for c in g if c in df.columns and df[c].nunique() > 1]
    bounds.append(len(cols))
cm = df[cols].corr()          # 장중 값은 장중 기사가 있는 날끼리만 계산됨 (결측 제외)
cm.index = cm.columns = [lab(c) for c in cols]
fig, ax = plt.subplots(figsize=(7 + 0.6 * len(INTRA), 6 + 0.5 * len(INTRA)))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cm.columns, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(len(cols))); ax.set_yticklabels(cm.index, fontsize=9)
for i in range(len(cols)):
    for j in range(len(cols)):
        v = cm.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9, color="white" if abs(v) > 0.6 else INK)
for b in bounds[:-1]:                     # 묶음 경계선: 매매 | 장 전 뉴스 | 장중 뉴스
    ax.axhline(b - 0.5, color=INK, lw=2.2); ax.axvline(b - 0.5, color=INK, lw=2.2)
fig.colorbar(im, ax=ax, fraction=0.04)
ax.set_title("변수 간 상관계수 (빨강 = 같이 오름, 파랑 = 반대로 움직임, 굵은 선 = 매매 | 장 전 뉴스 | 장중 뉴스)",
             loc="left", fontsize=10, color=INK)
save(fig, "5_corr.png")
cm.round(3).to_csv(OUT / "corr.csv", encoding="utf-8-sig")

# ---------------------------------------------------------------- 6) 순매수일 vs 순매도일
rows6 = [sent] + ([INTRA] if INTRA else [])
fig, axes = plt.subplots(len(rows6), len(sent), figsize=(3.6 * len(sent), 3.8 * len(rows6)), squeeze=False)
print("\n[순매수일 vs 순매도일: 뉴스 심리 평균 (장중은 장중 기사가 있는 날만)]")
for ax, c in zip(axes.flat, [c for r in rows6 for c in r]):
    data = [df.loc[df["buy"] == 0, c].dropna(), df.loc[df["buy"] == 1, c].dropna()]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], [ORANGE, BLUE]):
        patch.set_facecolor(color); patch.set_alpha(0.55); patch.set_edgecolor(INK)
    for med in bp["medians"]:
        med.set_color(INK)
    m0, m1 = data[0].mean(), data[1].mean()
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"순매도일\n평균 {m0:.3f}", f"순매수일\n평균 {m1:.3f}"], fontsize=8.5)
    ax.set_title(names.get(c, c), loc="left", fontsize=10, color=INK); style(ax)
    print(f"  {names.get(c, c):<10} 순매도일 {m0:.3f} | 순매수일 {m1:.3f} | 차이 {m1 - m0:+.3f}")
fig.suptitle("순매도일 vs 순매수일의 뉴스 심리" + (" (위 장 전, 아래 장중)" if INTRA else ""), x=0.01, ha="left", fontsize=12, color=INK)
save(fig, "6_buy_vs_sell.png")

# ---------------------------------------------------------------- 7) 감성 이상값: 아래쪽 / 위쪽 + 그날 뉴스 + 그날 개인 매매
# 기준은 0-4 와 같은 IQR. 장 전 변수 = 그날 장 전 기사, 장중 변수 = 그날 장중 기사 (점수에 실제로 쓴 기사 used=1)
# 뜻: 금융 감성 아래쪽 = 유난히 나쁜 보도, 위쪽 = 유난히 좋은 보도 / 긍정·부정감정 아래쪽 = 그 감정 표현이 거의 없는 날, 위쪽 = 몰린 날
VARS9 = {"pre_fb_net": ("pre", "art_fb", "나쁜", "좋은"), "pre_kote_긍정감정": ("pre", "art_pos", "나쁜", "좋은"),
         "pre_kote_부정감정": ("pre", "art_neg", "좋은", "나쁜"), "intra_fb_net": ("intra", "art_fb", "나쁜", "좋은"),
         "intra_kote_긍정감정": ("intra", "art_pos", "나쁜", "좋은"), "intra_kote_부정감정": ("intra", "art_neg", "좋은", "나쁜")}
SHOW = 3                                              # 콘솔에 방향별로 보여 줄 날 수 (csv 에는 전부)
scf = CRAWL / "news_scores.csv"
if asg is not None and scf.exists():
    sc = pd.read_csv(scf, on_bad_lines="skip").drop_duplicates("url")
    sc["art_fb"] = sc["fb_body_positive"] - sc["fb_body_negative"]                       # 기사 금융 감성
    sc["art_pos"] = sc[["kote_기대감", "kote_안심/신뢰"]].mean(axis=1)                    # 기사 긍정감정
    sc["art_neg"] = sc[["kote_불안/걱정", "kote_공포/무서움"]].mean(axis=1)                # 기사 부정감정
    art = asg.assign(trade_date=pd.to_datetime(asg["trade_date"])).merge(
        sc[["url", "art_fb", "art_pos", "art_neg"]], on="url", how="left")
    base = df["buy"].mean()
    rows9, news9, buy9 = [], [], []
    print("\n[감성 이상값: 아래쪽 / 위쪽 + 그날 뉴스 + 그날 개인]  아래쪽 = Q1 - 1.5×IQR 미만, 위쪽 = Q3 + 1.5×IQR 초과")
    for c, (win, acol, _, _) in VARS9.items():
        if c not in df.columns:
            continue
        name = lab(c)
        v = df[c].dropna()
        q1, q3 = v.quantile(.25), v.quantile(.75); iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        sides = {"아래쪽": df.loc[v.index[v < lo]].sort_values(c), "위쪽": df.loc[v.index[v > hi]].sort_values(c, ascending=False)}
        rows9.append({"변수": name, "정상 범위 하한": round(lo, 4), "정상 범위 상한": round(hi, 4), "전체 행": len(v),
                      "아래쪽 개수": len(sides["아래쪽"]), "위쪽 개수": len(sides["위쪽"]),
                      "이상값 비율(%)": round((len(sides["아래쪽"]) + len(sides["위쪽"])) / len(v) * 100, 1)})
        print(f"\n■ {name}: 아래쪽 {len(sides['아래쪽'])}개 / 위쪽 {len(sides['위쪽'])}개  (정상 범위 {lo:.3f} ~ {hi:.3f})")
        for side, t in sides.items():
            if not len(t):
                continue
            buy9.append({"변수": name, "방향": side, "날 수": len(t), "순매수일": int(t["buy"].sum()),
                         "순매수일 비율(%)": round(t["buy"].mean() * 100, 1), "전체 순매수일 비율(%)": round(base * 100, 1),
                         "평균 순매수 비율": round(t["net_ratio"].mean(), 3)})
            print(f"  {side} 이상값 날 개인 순매수일 {int(t['buy'].sum())}/{len(t)}일 ({t['buy'].mean():.0%}, 전체 {base:.0%})")
        for side, t in sides.items():
            for k, r in enumerate(t.itertuples()):
                day = r.trade_date
                a = art[(art["company"] == r.company) & (art["trade_date"] == day) & (art["window"] == win)]
                a = a.sort_values(acol, ascending=(side == "아래쪽"))          # 그날 값을 가장 끈 기사부터
                val, nr = df.loc[r.Index, c], df.loc[r.Index, "net_ratio"]
                act = "순매수" if df.loc[r.Index, "buy"] == 1 else "순매도"
                if k < SHOW:
                    print(f"  [{side}] {r.company} {day:%Y-%m-%d}  하루 값 {val:.3f} | 그날 개인 {act} (순매수 비율 {nr:+.3f}) (기사 {len(a)}건)")
                    for x in a.head(5).itertuples():
                        print(f"      {getattr(x, acol):+.3f}  {x.title}")
                base_row = {"변수": name, "방향": side, "회사": r.company, "날짜": f"{day:%Y-%m-%d}",
                            "하루 값": round(val, 4), "그날 개인": act, "순매수 비율": round(nr, 4)}
                if len(a) == 0:
                    news9.append({**base_row, "기사 점수": None, "기사 제목": "(기사 없음)", "url": ""})
                for x in a.itertuples():
                    news9.append({**base_row, "기사 점수": round(getattr(x, acol), 4), "기사 제목": "(제목 없음)" if pd.isna(x.title) or str(x.title).strip() in ("", "nan", "None") else x.title, "url": x.url})
    pd.DataFrame(rows9).to_csv(OUT / "7_outliers_direction.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(news9).to_csv(OUT / "7_outliers_news.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(buy9).to_csv(OUT / "7_outliers_buy.csv", index=False, encoding="utf-8-sig")
    print(f"  * 기사 점수 = 그 기사의 같은 감성 점수, 하루 값 = 그날 기사 점수들의 평균")
    for nm in ["7_outliers_direction.csv", "7_outliers_news.csv", "7_outliers_buy.csv"]:
        print(f"  저장: {OUT / nm}")
else:
    print("\n[7) 감성 이상값 + 뉴스] news_assigned.csv 또는 news_scores.csv 가 없어 건너뜀")

# ---------------------------------------------------------------- 8) 하루 기사 수 분포 (점수에 쓴 기사, 하루 최대 10건)
# 기사가 1건뿐인 날은 그 기사 하나가 그날 점수 전체가 되므로 값이 극단으로 튀기 쉬움
rows10 = []
if asg is not None:
    keys = df[["company", "trade_date"]].assign(trade_date=lambda d: d["trade_date"].dt.strftime("%Y-%m-%d"))
    a10 = asg.assign(trade_date=pd.to_datetime(asg["trade_date"]).dt.strftime("%Y-%m-%d")).merge(keys, on=["company", "trade_date"])
    for win, wname in [("pre", "장 전"), ("intra", "장중")]:
        n = a10[a10["window"] == win].groupby(["company", "trade_date"]).size()
        for comp, g in [("전체", n)] + [(cp, n.xs(cp, level="company")) for cp in sorted(n.index.get_level_values(0).unique())]:
            cut = pd.cut(g, [0, 1, 4, 9, 10], labels=["1건", "2~4건", "5~9건", "10건"])
            cnt = cut.value_counts().reindex(["1건", "2~4건", "5~9건", "10건"], fill_value=0)
            rows10.append({"시간대": wname, "회사": comp, "기사 있는 날": len(g), **{k: int(v) for k, v in cnt.items()},
                           "하루 평균 기사 수": round(g.mean(), 2)})
if rows10:
    t10 = pd.DataFrame(rows10)
    t10.to_csv(OUT / "8_news_per_day.csv", index=False, encoding="utf-8-sig")
    print("\n[하루 기사 수 분포 (점수에 쓴 기사, 최대 10건)]")
    print(t10.to_string(index=False))
    print(f"  저장: {OUT / '8_news_per_day.csv'}")

print(f"\n완료: {OUT}")
