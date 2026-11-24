"""
robust_checks.py
model_ab.py 결과(장 전 '기대감' 유의, 긍정−부정은 음(−) 경향)가 튼튼한지 확인하는 추가 분석.

  1) 감정 변수끼리 상관 · VIF      : 변수끼리 너무 겹쳐서 부호가 뒤집힌 건 아닌지
  2) 하나씩 넣기                   : 뉴스 변수를 하나씩만 넣어도 같은 방향·크기인지
  3) FinBert만 / KOTE만            : 어느 쪽 변수 묶음이 설명력을 내는지 (우도비 검정)
  4) 보조 y: net_ratio, buy_intensity 회귀 : 방향(0/1)이 아니라 강도로 봐도 같은지
  5) 회사별                         : 삼성전자, SK하이닉스 각각에서도 나오는지
  6) 기사 수                        : 하루 기사 수 분포, 기사가 3건·5건 이상인 날만 봐도 같은지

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
from model_ab import CONTROLS, logit_fit, news_cols, stars

KOTE_PREFIX = "pre_kote_"


# ---------------------------------------------------------------- OLS (날짜 군집 표준오차)
def ols_fit(X, y, groups, names):
    X = np.column_stack([np.ones(len(X)), X])
    names = ["상수"] + names
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    score = X * e[:, None]
    meat = sum(np.outer(s, s) for s in pd.DataFrame(score).groupby(groups.values).sum().values)
    G, n, k = len(np.unique(groups)), len(y), X.shape[1]
    V = XtX_inv @ meat @ XtX_inv * (G / (G - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.diag(V))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return pd.DataFrame({"변수": names, "계수": b, "표준오차": se,
                         "p값": 2 * stats.norm.sf(np.abs(b / se))}), r2


def standardize(df, cols):
    Z = df.copy()
    for c in cols:
        s = Z[c].std()
        Z[c] = (Z[c] - Z[c].mean()) / s if s > 0 else 0.0
    return Z


def drop_const(df, cols):
    return [c for c in cols if df[c].nunique(dropna=False) > 1]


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


def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    df = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)

    pre = [c for c in news_cols(df, "pre") if not c.endswith("has_news")]
    pre = drop_const(df, pre)
    controls = drop_const(df, CONTROLS)
    has = [c for c in ["pre_has_news"] if c in df.columns and df[c].nunique() > 1]
    sent = [c for c in pre if not c.endswith("n_news")]          # 심리 변수만 (기사 수 제외)
    kote = [c for c in sent if c.startswith(KOTE_PREFIX)]
    fb = [c for c in sent if c.endswith("fb_net")]
    Z = standardize(df, pre + ["ret_lag1", "kospi_ret_lag1", "net_ratio_lag1"])
    yb = Z["buy"].values.astype(float)
    rows = []

    # 1) 상관 · VIF
    print("=== 1) 장 전 뉴스 변수끼리 상관 ===")
    print(df[sent].corr().round(2).to_string())
    v = vif(Z, controls + pre + has)
    print("\n  VIF (5 넘으면 겹침 주의, 10 넘으면 심각):")
    print("  " + ", ".join(f"{c}={v[c]:.1f}" for c in pre))

    # 2) 하나씩 넣기
    print("\n=== 2) 뉴스 변수를 하나씩만 넣었을 때 (통제변수 포함, 개인이 살 확률 변화) ===")
    for c in sent:
        cols = controls + [c] + has
        t, _ = logit_fit(Z[cols].values.astype(float), yb, Z["trade_date"], cols)
        r = t[t["변수"] == c].iloc[0]
        rows.append({"분석": "2) 하나씩", "y": "buy", "변수": c, **r.to_dict()})
        print(f"  {c:<22} {fmt(r)}")

    # 3) 묶음별 우도비 검정
    print("\n=== 3) 변수 묶음별 우도비 검정 (통제변수만 있는 모델 대비) ===")
    base = controls + has
    _, ll0 = logit_fit(Z[base].values.astype(float), yb, Z["trade_date"], base)
    for label, grp in [("FinBert만 (fb_net)", fb), ("KOTE 감정만", kote), ("전부 (모델 A)", pre)]:
        if not grp:
            continue
        cols = base + grp
        _, ll = logit_fit(Z[cols].values.astype(float), yb, Z["trade_date"], cols)
        stat = 2 * (ll - ll0)
        p = stats.chi2.sf(stat, len(grp))
        rows.append({"분석": "3) 우도비", "y": "buy", "변수": label, "계수": stat, "p값": p})
        print(f"  {label:<18} LR={stat:6.2f}, 자유도 {len(grp)}, p={p:.4f} {stars(p)}")

    # 4) 보조 y
    for yname in ["net_ratio", "buy_intensity"]:
        if yname not in Z.columns:
            continue
        print(f"\n=== 4) 보조 y = {yname} (OLS, 뉴스 1표준편차당 {yname} 변화) ===")
        cols = controls + pre + has
        t, r2 = ols_fit(Z[cols].values.astype(float), Z[yname].values.astype(float), Z["trade_date"], cols)
        print(f"  R² = {r2:.3f}   ({yname} 평균 {Z[yname].mean():+.3f}, 표준편차 {Z[yname].std():.3f})")
        for c in sent:
            r = t[t["변수"] == c].iloc[0]
            rows.append({"분석": "4) 보조 y", "y": yname, "변수": c, **r.to_dict()})
            print(f"  {c:<22} {fmt(r, unit='')}")

    # 5) 회사별
    print("\n=== 5) 회사별 모델 A (개인이 살 확률 변화) ===")
    res = {}
    for comp, g in df.groupby("company"):
        gc = [c for c in controls if c != "is_hynix"]
        p_cols = drop_const(g, pre)
        h = [c for c in has if g[c].nunique() > 1]
        Zg = standardize(g, p_cols + ["ret_lag1", "kospi_ret_lag1", "net_ratio_lag1"])
        cols = gc + p_cols + h
        t, _ = logit_fit(Zg[cols].values.astype(float), Zg["buy"].values.astype(float), Zg["trade_date"], cols)
        res[comp] = {}
        for c in sent:
            if c in p_cols:
                r = t[t["변수"] == c].iloc[0]
                res[comp][c] = fmt(r)
                rows.append({"분석": "5) 회사별", "y": "buy", "변수": f"{comp}: {c}", **r.to_dict()})
        print(f"  {comp}: {len(g)}행, 개인이 산 날 {g['buy'].mean():.1%}")
    print(pd.DataFrame(res).fillna("").to_string())

    # 6) 기사 수가 충분한 날만
    print("\n=== 6) 장 전 기사 수 분포와, 기사가 충분한 날만 본 모델 A ===")
    if "pre_n_news" in df.columns:
        n = df["pre_n_news"]
        dist = n.clip(upper=10).value_counts().sort_index()
        print("  하루 장 전 기사 수(10 이상은 10으로): " + ", ".join(f"{int(k)}건 {v}일" for k, v in dist.items()))
        print(f"  평균 {n.mean():.1f}건, 중앙값 {n.median():.0f}건, 1건 이하인 날 {(n <= 1).mean():.1%}")
        if "intra_n_news" in df.columns:
            print(f"  장중 기사가 1건 이상인 날: {(df['intra_n_news'] > 0).mean():.1%}")
        for k in [3, 5]:
            g = df[df["pre_n_news"] >= k]
            if len(g) < 100:
                print(f"  기사 {k}건 이상인 날: {len(g)}행 -> 너무 적어 생략")
                continue
            p_cols = drop_const(g, pre)
            Zg = standardize(g, p_cols + ["ret_lag1", "kospi_ret_lag1", "net_ratio_lag1"])
            cols = drop_const(g, controls) + p_cols
            t, _ = logit_fit(Zg[cols].values.astype(float), Zg["buy"].values.astype(float), Zg["trade_date"], cols)
            res_k = []
            for c in sent:
                if c in p_cols:
                    r = t[t["변수"] == c].iloc[0]
                    res_k.append(f"{c.replace('pre_', '')} {fmt(r)}")
                    rows.append({"분석": f"6) 기사 {k}건 이상", "y": "buy", "변수": c, **r.to_dict()})
            print(f"  기사 {k}건 이상인 날만 ({len(g)}행): " + " | ".join(res_k))

    print("\n  * p<.05  ** p<.01  *** p<.001 | 표준오차는 같은 날짜끼리 묶은 군집 표준오차")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "robust_checks.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {RES / 'robust_checks.csv'}")


if __name__ == "__main__":
    main()
