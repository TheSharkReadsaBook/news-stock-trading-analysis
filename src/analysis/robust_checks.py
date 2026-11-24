"""
robust_checks.py
model_ab.py 의 주 분석(모델 A) 결과가 분석 조건을 바꿔도 유지되는지 확인하는 강건성 분석.

  1) 장 전 뉴스 변수끼리 상관 · VIF : 변수끼리 너무 겹쳐서 부호가 뒤집힌 건 아닌지
  2) 하나씩 넣기                    : 뉴스 변수를 하나씩만 넣어도 같은 방향·크기인지
  3) FinBert만 / KOTE만             : 어느 쪽 변수 묶음이 설명력을 내는지 (우도비 검정)
  4) 보조 y: net_ratio, buy_intensity : 방향(0/1)이 아니라 강도로 봐도 같은지 (OLS)
  5) 회사별                          : 삼성전자, SK하이닉스 각각에서도 나오는지
  6) 기사가 충분한 날만              : 기사 수 하위 25% / 하위 50% 날을 빼도 같은지
  7) 조건 바꾸기 (모델 A 다시 추정)
       기사 수 원값(log 안 함) | 수익률 상하위 1% 윈저화 | 2026년 7월(급등락) 제외 | 월 더미 추가 | 날짜 군집 표준오차

준비: data/processed/panel.csv (build_panel.py 결과)
실행: python src/analysis/robust_checks.py
결과: results/robust_checks.csv (모든 계수), 화면에 요약
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC, RES
from analysis.model_ab import CONT_CONTROLS, CONTROLS, dk_meat, logit_fit, news_cols, prepare, standardize, stars

KOTE_PREFIX = "pre_kote_"


# ---------------------------------------------------------------- OLS (Driscoll-Kraay 표준오차)
def ols_fit(X, y, groups, names):
    X = np.column_stack([np.ones(len(X)), X])
    names = ["상수"] + names
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat, G = dk_meat(X * e[:, None], groups)
    n, k = len(y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({"변수": names, "계수": b, "표준오차": se,
                         "p값": 2 * stats.norm.sf(np.abs(b / se))}), r2


def drop_const(df, cols):
    return [c for c in cols if c in df.columns and df[c].nunique(dropna=False) > 1]


def vif(df, cols):
    out = {}
    X = df[cols].values.astype(float)
    for i, c in enumerate(cols):
        others = np.delete(X, i, axis=1)
        A = np.column_stack([np.ones(len(X)), others])
        coef, *_ = np.linalg.lstsq(A, X[:, i], rcond=None)
        resid = X[:, i] - A @ coef
        r2 = 1 - resid.var() / X[:, i].var() if X[:, i].var() > 0 else 0
        out[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


def fmt(r, unit="%p"):
    v = r["확률변화(%p)"] if unit == "%p" else r["계수"]
    return f"{v:+.{1 if unit == '%p' else 3}f}{unit if unit == '%p' else ''}{stars(r['p값'])} (p={r['p값']:.3f})"


def fit_A(d, pre, controls, extra=(), lags=None):
    """모델 A(통제 + 장 전 뉴스)를 표본 d 로 다시 추정. extra = 추가 통제(더미 등)"""
    p_cols = drop_const(d, pre)
    cols = drop_const(d, controls) + p_cols + [c for c in extra if d[c].nunique() > 1]
    Zd = standardize(d, [c for c in p_cols + CONT_CONTROLS if c in cols])
    t, _ = logit_fit(Zd[cols].values.astype(float), Zd["buy"].values.astype(float), Zd["trade_date"], cols, lags)
    return t


def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    raw = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    df = prepare(raw)                                              # 주 분석과 같은 전처리

    pre = drop_const(df, [c for c in news_cols(df, "pre") if not c.endswith("has_news")])
    controls = drop_const(df, CONTROLS)
    sent = [c for c in pre if not c.endswith("n_news")]           # 심리 변수만 (기사 수 제외)
    kote = [c for c in sent if c.startswith(KOTE_PREFIX)]
    fb = [c for c in sent if c.endswith("fb_net")]
    Z = standardize(df, pre + CONT_CONTROLS)
    yb = Z["buy"].values.astype(float)
    rows = []

    # 1) 상관 · VIF
    print("=== 1) 장 전 뉴스 변수끼리 상관 ===")
    print(df[pre].corr().round(2).to_string())
    v = vif(Z, controls + pre)
    print("\n  VIF (5 넘으면 겹침 주의, 10 넘으면 심각):")
    print("  " + ", ".join(f"{c}={v[c]:.1f}" for c in controls + pre))
    for c in controls + pre:
        rows.append({"분석": "1) VIF", "변수": c, "계수": v[c]})

    # 2) 하나씩 넣기
    print("\n=== 2) 뉴스 변수를 하나씩만 넣었을 때 (통제변수 포함, 개인이 살 확률 변화) ===")
    for c in pre:
        cols = controls + [c]
        t, _ = logit_fit(Z[cols].values.astype(float), yb, Z["trade_date"], cols)
        r = t[t["변수"] == c].iloc[0]
        rows.append({"분석": "2) 하나씩", "y": "buy", **r.to_dict()})
        print(f"  {c:<22} {fmt(r)}")

    # 3) 묶음별 우도비 검정
    print("\n=== 3) 변수 묶음별 우도비 검정 (통제변수만 있는 모델 대비) ===")
    _, ll0 = logit_fit(Z[controls].values.astype(float), yb, Z["trade_date"], controls)
    for label, grp in [("FinBert만 (fb_net)", fb), ("KOTE 감정만", kote), ("심리 전부", sent), ("전부 (모델 A)", pre)]:
        if not grp:
            continue
        cols = controls + grp
        _, ll = logit_fit(Z[cols].values.astype(float), yb, Z["trade_date"], cols)
        stat = 2 * (ll - ll0)
        p = stats.chi2.sf(stat, len(grp))
        rows.append({"분석": "3) 우도비", "y": "buy", "변수": label, "계수": stat, "p값": p})
        print(f"  {label:<18} LR={stat:6.2f}, 자유도 {len(grp)}, p={p:.4f} {stars(p)}")

    # 4) 보조 y
    for yname in ["net_ratio", "buy_intensity"]:
        if yname not in Z.columns:
            continue
        print(f"\n=== 4) 보조 y = {yname} (OLS, 1표준편차당 {yname} 변화) ===")
        cols = controls + pre
        t, r2 = ols_fit(Z[cols].values.astype(float), Z[yname].values.astype(float), Z["trade_date"], cols)
        print(f"  R² = {r2:.3f}   ({yname} 평균 {Z[yname].mean():+.3f}, 표준편차 {Z[yname].std():.3f})")
        for c in pre:
            r = t[t["변수"] == c].iloc[0]
            rows.append({"분석": "4) 보조 y", "y": yname, **r.to_dict()})
            print(f"  {c:<22} {fmt(r, unit='')}")

    # 5) 회사별
    print("\n=== 5) 회사별 모델 A (개인이 살 확률 변화) ===")
    res = {}
    for comp, g in df.groupby("company"):
        t = fit_A(g, pre, [c for c in controls if c != "is_hynix"])
        res[comp] = {}
        for c in pre:
            if c in t["변수"].values:
                r = t[t["변수"] == c].iloc[0]
                res[comp][c] = fmt(r)
                rows.append({"분석": "5) 회사별", "y": "buy", **r.to_dict(), "변수": f"{comp}: {c}"})
        print(f"  {comp}: {len(g)}행, 개인이 산 날 {g['buy'].mean():.1%}")
    print(pd.DataFrame(res).fillna("").to_string())

    # 6) 기사가 충분한 날만 (기사 수는 원값 기준)
    print("\n=== 6) 기사가 충분한 날만 본 모델 A ===")
    n_raw = raw["pre_n_news"]
    print(f"  장 전 기사 수: 중앙값 {n_raw.median():.0f}건, 하위 25% {n_raw.quantile(.25):.0f}건 이하")
    for q, label in [(.25, "하위 25% 제외"), (.5, "하위 50% 제외")]:
        k = n_raw.quantile(q)
        g = df[n_raw.values > k]
        t = fit_A(g, pre, controls)
        out = []
        for c in sent:
            r = t[t["변수"] == c].iloc[0]
            out.append(f"{c.replace('pre_', '')} {fmt(r)}")
            rows.append({"분석": f"6) 기사 {label}", "y": "buy", **r.to_dict()})
        print(f"  {label} (기사 {k:.0f}건 초과, {len(g)}행): " + " | ".join(out))

    # 7) 조건 바꾸기
    print("\n=== 7) 조건을 바꿔 모델 A 다시 추정 (개인이 살 확률 변화, 1표준편차당) ===")
    checks = {"주 분석": (df, (), None)}
    checks["기사 수 원값"] = (prepare(raw, log_news=False), (), None)
    w = df.copy()
    for c in ["exret_lag1", "kospi_ret_lag1"]:
        lo, hi = w[c].quantile([.01, .99])
        w[c] = w[c].clip(lo, hi)
    checks["수익률 윈저화"] = (w, (), None)
    checks["7월 제외"] = (df[~df["trade_date"].astype(str).str.startswith("2026-07")], (), None)
    m = df.copy()
    month = pd.to_datetime(m["trade_date"]).dt.to_period("M").astype(str)
    md = pd.get_dummies(month, prefix="m", drop_first=True).astype(int)
    m = pd.concat([m, md], axis=1)
    checks["월 더미"] = (m, tuple(md.columns), None)
    checks["날짜 군집 SE"] = (df, (), 0)
    table = {}
    for label, (d, extra, lags) in checks.items():
        t = fit_A(d, pre, controls, extra, lags)
        table[label] = {}
        for c in pre:
            r = t[t["변수"] == c].iloc[0]
            table[label][c] = fmt(r)
            rows.append({"분석": f"7) {label}", "y": "buy", **r.to_dict()})
    print(pd.DataFrame(table).to_string())

    print("\n  * p<.05  ** p<.01  *** p<.001 | 표준오차: Driscoll-Kraay (날짜 군집 SE 열만 예외)")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robust_checks.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {RES / 'robust_checks.csv'}")


if __name__ == "__main__":
    main()
