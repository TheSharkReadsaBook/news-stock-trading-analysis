"""
model_ab.py
"오늘 개인이 샀나(1) / 팔았나(0)" 분류. 모델 A와 B를 똑같은 데이터로 돌려 비교한다.

  모델 A (예측): 통제변수 + 장 전 뉴스 심리                    -> 아침 9시 전에 예측 가능
  모델 B (설명): 통제변수 + 장 전 뉴스 심리 + 장중 사건뉴스 심리  -> 장이 끝나야 계산 가능
  (기준) M0   : 통제변수만,  어제 따라하기,  다수 클래스

결과로 보는 것
  1) 해석: 로지스틱 회귀 계수 -> "뉴스 심리 1표준편차 변할 때 개인이 살 확률 몇 %p 변하나"
           A의 장 전 계수 = 전체 효과,  B의 장 전 계수 = 장중 뉴스를 통제한 직접 효과
           B의 장중 계수 = 장 전 뉴스를 통제한 장중 뉴스 효과
  2) 비교: 우도비 검정 (B가 A보다 데이터를 유의하게 더 잘 설명하나)
  3) 맞히기: 앞 75% 기간으로 학습, 뒤 25% 기간으로 테스트한 AUC·정확도
             B − A 의 AUC 차이와 부트스트랩 95% 신뢰구간 = 장중 뉴스가 더해준 몫

준비
  pip install pandas numpy scipy scikit-learn
  data/processed/panel.csv  (build_panel.py 결과)

실행
  python src/analysis/model_ab.py

결과
  results/model_coef.csv     : 모델별 계수, 표준오차, p값, 확률 변화(%p)
  results/model_compare.csv  : 모델별 테스트 AUC·정확도·Brier, 우도비 검정
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC, RES
OUT = RES
TRAIN_SHARE = 0.75
N_BOOT = 1000
SEED = 42

CONTROLS = ["ret_lag1", "kospi_ret_lag1", "buy_lag1", "net_ratio_lag1", "is_hynix",
            "dow_mon", "dow_tue", "dow_wed", "dow_thu"]


def news_cols(df, tag):
    """그 시간대 뉴스 변수 전부 (뉴스 심리 + 기사 수 + 뉴스 있음 표시)"""
    return [c for c in df.columns if c.startswith(f"{tag}_")]


# ---------------------------------------------------------------- 로지스틱 (해석용, 직접 구현: 날짜별 군집 표준오차)
def logit_fit(X, y, groups, names):
    X = np.column_stack([np.ones(len(X)), X])
    names = ["상수"] + names
    b = np.zeros(X.shape[1])
    for _ in range(100):                                   # 뉴턴-랩슨
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(len(b))
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-8:
            break
    p = 1 / (1 + np.exp(-X @ b))
    Hinv = np.linalg.pinv(X.T @ (X * (p * (1 - p))[:, None]))   # 변수끼리 완전히 겹쳐도 멈추지 않게
    score = X * (y - p)[:, None]                           # 같은 날짜(두 회사)의 오차가 엮인 것을 반영
    meat = sum(np.outer(s, s) for s in pd.DataFrame(score).groupby(groups.values).sum().values)
    G = len(np.unique(groups))
    V = Hinv @ meat @ Hinv * G / (G - 1)
    se = np.sqrt(np.diag(V))
    z = b / se
    llf = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    ame = np.mean(p * (1 - p)) * b * 100                   # 평균 한계효과(%p), 표준화된 변수는 1표준편차당
    return pd.DataFrame({"변수": names, "계수": b, "표준오차": se, "p값": 2 * stats.norm.sf(np.abs(z)),
                         "확률변화(%p)": ame}), llf


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


# ---------------------------------------------------------------- 실행
def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    df = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    pre, intra = news_cols(df, "pre"), news_cols(df, "intra")
    # 값이 하나뿐인 변수(예: 매일 기사가 있어 has_news 가 전부 1)는 상수항과 겹쳐 계산이 안 되므로 뺀다
    const = [c for c in CONTROLS + pre + intra if c in df.columns and df[c].nunique(dropna=False) <= 1]
    if const:
        print(f"[알림] 값이 하나뿐이라 뺀 변수: {const}")
    pre = [c for c in pre if c not in const]
    intra = [c for c in intra if c not in const]
    controls = [c for c in CONTROLS if c not in const]
    feats = {"M0 통제만": controls,
             "A 장전뉴스": controls + pre,
             "B 장전+장중": controls + pre + intra}
    print(f"행 {len(df)} | 개인이 산 날 {df['buy'].mean():.1%} | 장 전 뉴스 변수 {pre} | 장중 뉴스 변수 {intra}")
    n_vars = len(feats["B 장전+장중"])
    if len(df) < max(60, 3 * n_vars) or df["trade_date"].nunique() < 30:
        sys.exit(f"\n[멈춤] 분석할 행이 {len(df)}개(거래일 {df['trade_date'].nunique()}일)뿐입니다. 변수 {n_vars}개짜리 모델을 돌리기에 너무 적습니다.\n"
                 f"  최소 거래일 30일 이상, 행 {max(60, 3 * n_vars)}개 이상이 필요합니다. 기사를 더 긴 기간 수집한 뒤 다시 실행하세요.\n"
                 "  (대시보드는 모델 없이도 만들 수 있습니다: python src/dashboard/make_dashboard.py)")

    # 뉴스 변수는 표준화 -> 계수가 '1표준편차당'
    std_cols = [c for c in pre + intra if not c.endswith("has_news")]
    Z = df.copy()
    for c in std_cols + ["ret_lag1", "kospi_ret_lag1", "net_ratio_lag1"]:
        s = Z[c].std()
        Z[c] = (Z[c] - Z[c].mean()) / s if s > 0 else 0.0
    yv = Z["buy"].values.astype(float)

    # 1) 해석: 전체 기간 로지스틱
    coefs, llf = [], {}
    for name, cols in feats.items():
        t, llf[name] = logit_fit(Z[cols].values.astype(float), yv, Z["trade_date"], cols)
        t.insert(0, "모델", name)
        coefs.append(t)
    coef = pd.concat(coefs, ignore_index=True)
    coef.to_csv(OUT / "model_coef.csv", index=False, encoding="utf-8-sig")

    print("\n=== 1) 뉴스 심리 1표준편차 변화 -> 개인이 살 확률 변화(%p) ===")
    show = coef[coef["변수"].str.startswith(("pre_", "intra_")) & ~coef["변수"].str.endswith("n_news")].copy()
    show["결과"] = show.apply(lambda r: f"{r['확률변화(%p)']:+.1f}%p{stars(r['p값'])} (p={r['p값']:.3f})", axis=1)
    print(show.pivot(index="변수", columns="모델", values="결과").fillna("").to_string())
    print("  * p<.05  ** p<.01  *** p<.001 | 표준오차는 같은 날짜끼리 묶은 군집 표준오차")

    # 2) 우도비 검정
    lr_rows = []
    for a, b in [("M0 통제만", "A 장전뉴스"), ("A 장전뉴스", "B 장전+장중")]:
        stat = 2 * (llf[b] - llf[a])
        dfree = len(feats[b]) - len(feats[a])
        lr_rows.append({"비교": f"{b} vs {a}", "LR 통계량": stat, "자유도": dfree, "p값": stats.chi2.sf(stat, dfree)})
    lr = pd.DataFrame(lr_rows)
    print("\n=== 2) 우도비 검정 (변수를 더한 것이 의미 있나) ===")
    print(lr.round(4).to_string(index=False))

    # 3) 맞히기: 시간 분할
    dates = sorted(df["trade_date"].unique())
    cut = dates[int(len(dates) * TRAIN_SHARE)]
    tr, te = df["trade_date"] < cut, df["trade_date"] >= cut
    print(f"\n=== 3) 테스트 성능 (학습 ~{cut} 이전 {tr.sum()}행 / 테스트 {cut}~ {te.sum()}행) ===")
    ytr, yte = df.loc[tr, "buy"].values, df.loc[te, "buy"].values
    preds = {}
    maj = float(ytr.mean() >= 0.5)
    preds["기준: 다수 클래스"] = np.full(te.sum(), ytr.mean())
    preds["기준: 어제 따라하기"] = df.loc[te, "buy_lag1"].values.astype(float)
    for name, cols in feats.items():
        Xtr, Xte = df.loc[tr, cols].values.astype(float), df.loc[te, cols].values.astype(float)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1
        lr_m = LogisticRegression(max_iter=2000, C=1.0).fit((Xtr - mu) / sd, ytr)
        preds[f"{name} (로지스틱)"] = lr_m.predict_proba((Xte - mu) / sd)[:, 1]
        gb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED).fit(Xtr, ytr)
        preds[f"{name} (부스팅)"] = gb.predict_proba(Xte)[:, 1]
    rows = []
    for name, p in preds.items():
        auc = roc_auc_score(yte, p) if len(np.unique(yte)) > 1 and len(np.unique(p)) > 1 else 0.5
        rows.append({"모델": name, "AUC": auc, "정확도": accuracy_score(yte, (p >= 0.5).astype(int)),
                     "Brier": brier_score_loss(yte, np.clip(p, 0, 1))})
    perf = pd.DataFrame(rows)
    print(perf.round(3).to_string(index=False))

    # B − A AUC 차이: 테스트 날짜를 다시 뽑아 1,000번 반복
    rng = np.random.default_rng(SEED)
    te_dates = np.array(sorted(df.loc[te, "trade_date"].unique()))
    te_df = df.loc[te, ["trade_date"]].reset_index(drop=True)
    pa, pb = preds["A 장전뉴스 (로지스틱)"], preds["B 장전+장중 (로지스틱)"]
    p0 = preds["M0 통제만 (로지스틱)"]
    idx_by_date = te_df.groupby("trade_date").indices
    diffs_ba, diffs_a0 = [], []
    for _ in range(N_BOOT):
        pick = rng.choice(te_dates, size=len(te_dates), replace=True)
        idx = np.concatenate([idx_by_date[d] for d in pick])
        yy = yte[idx]
        if len(np.unique(yy)) < 2:
            continue
        diffs_ba.append(roc_auc_score(yy, pb[idx]) - roc_auc_score(yy, pa[idx]))
        diffs_a0.append(roc_auc_score(yy, pa[idx]) - roc_auc_score(yy, p0[idx]))
    ci = lambda d: (np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5))
    for label, d in [("A − M0 (장 전 뉴스가 더한 예측력)", diffs_a0), ("B − A (장중 뉴스가 더한 설명력)", diffs_ba)]:
        m, lo, hi = ci(d)
        verdict = "유의 (구간에 0 없음)" if lo > 0 or hi < 0 else "유의하지 않음 (구간에 0 포함)"
        print(f"  {label}: AUC {m:+.3f}  [95% CI {lo:+.3f} ~ {hi:+.3f}]  -> {verdict}")
        perf.loc[len(perf)] = {"모델": label, "AUC": m, "정확도": lo, "Brier": hi}

    out = pd.concat([perf.assign(구분="테스트 성능 (AUC차이 행은 정확도=CI하한, Brier=CI상한)"),
                     lr.rename(columns={"비교": "모델"}).assign(구분="우도비 검정")], ignore_index=True)
    out.to_csv(OUT / "model_compare.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'model_coef.csv'}, {OUT / 'model_compare.csv'}")
    if len(te_dates) < 40:
        print(f"[주의] 테스트 거래일이 {len(te_dates)}일뿐이라 AUC가 많이 흔들릴 수 있습니다.")


if __name__ == "__main__":
    main()
