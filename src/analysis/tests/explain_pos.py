"""
explain_pos.py
'긍정감정 1표준편차 ↑ → 개인 순매수 확률 +9.6%p' 를 실제 숫자로 풀어 보는 코드.

실행: python src/analysis/explain_pos.py
"""
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC

col = "pre_kote_긍정감정"
df = pd.read_csv(PROC / "panel.csv")
df = df[df["pre_has_news"] == 1] if "pre_has_news" in df.columns else df

print(f"분석 행: {len(df)}  (장 전 기사가 있는 회사 x 거래일)")
print(f"\n[1] 긍정감정 점수 분포 (0~1, 기대감·안심/신뢰 평균)")
print(f"  평균 {df[col].mean():.4f} | 표준편차(1SD) {df[col].std():.4f} | 최소 {df[col].min():.4f} | 최대 {df[col].max():.4f}")

print(f"\n[2] 긍정감정 수준별로 나눠 본 '개인이 산 날' 비율 (통제변수 없이 단순 비교)")
df["구간"] = pd.qcut(df[col], 3, labels=["낮음(하위 1/3)", "중간", "높음(상위 1/3)"])
t = df.groupby("구간", observed=True).agg(날수=("buy", "size"), 개인이_산_날=("buy", "mean"),
                                          긍정감정_평균=(col, "mean"))
t["개인이_산_날"] = (t["개인이_산_날"] * 100).round(1).astype(str) + "%"
t["긍정감정_평균"] = t["긍정감정_평균"].round(4)
print(t.to_string())

print(f"\n[3] 회사별")
for comp, g in df.groupby("company"):
    g = g.copy()
    g["구간"] = pd.qcut(g[col], 3, labels=["낮음", "중간", "높음"])
    r = g.groupby("구간", observed=True)["buy"].mean().mul(100).round(1)
    print(f"  {comp}: " + " | ".join(f"{k} {v}%" for k, v in r.items()))

print("\n[4] 긍정감정 점수가 가장 높았던 날 / 낮았던 날 5개씩")
cols = ["company", "trade_date", col, "pre_fb_net", "buy", "net_ratio"]
print("  높은 날:\n" + df.nlargest(5, col)[cols].round(4).to_string(index=False))
print("  낮은 날:\n" + df.nsmallest(5, col)[cols].round(4).to_string(index=False))

print("\n[5] 금융 감성(fb_net)이 비슷한 날끼리 나눠 본 비교 (2 x 2)")
print("    fb_net 중앙값 기준으로 '금융 긍정 높음/낮음', 긍정감정 중앙값 기준으로 '감정 높음/낮음'")
df["금융감성"] = (df["pre_fb_net"] > df["pre_fb_net"].median()).map({True: "금융 긍정 높음", False: "금융 긍정 낮음"})
df["긍정감정"] = (df[col] > df[col].median()).map({True: "감정 높음", False: "감정 낮음"})
rate = df.pivot_table(index="금융감성", columns="긍정감정", values="buy", aggfunc="mean").mul(100).round(1)
cnt = df.pivot_table(index="금융감성", columns="긍정감정", values="buy", aggfunc="size")
print("  개인이 산 날 비율(%):")
print(rate[["감정 낮음", "감정 높음"]].to_string())
print("  날수:")
print(cnt[["감정 낮음", "감정 높음"]].to_string())
