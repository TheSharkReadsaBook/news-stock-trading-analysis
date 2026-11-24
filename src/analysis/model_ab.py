"""
model_ab.py
"오늘 개인이 샀나(1) / 팔았나(0)" 분류. 모델 A와 B를 똑같은 데이터로 돌려 비교한다.

  모델 A (예측): 통제변수 + 장 전 뉴스 심리                    -> 아침 9시 전에 예측 가능
  모델 B (설명): 통제변수 + 장 전 뉴스 심리 + 장중 사건뉴스 심리  -> 장이 끝나야 계산 가능
  (기준) M0   : 통제변수만,  어제 따라하기,  다수 클래스

EDA 결과를 반영한 전처리 (prepare)
  - 기사 수(n_news)는 log(1+x)            : 왜도 3.6, 노사 협상 시기 같은 며칠이 계수를 좌우하지 않게
  - 종목 수익률 -> 초과수익률(종목 - 시장) : 종목·시장 수익률 상관 0.93
  - buy_lag1 은 통제에서 뺌                : net_ratio_lag1 과 상관 0.82 (같은 정보). '어제 따라하기' 기준에는 사용
  - 연속형 변수는 표준화                   : 계수 = 1표준편차당 효과

결과로 보는 것
  1) 해석: 로지스틱 회귀 계수 -> "뉴스 심리 1표준편차 변할 때 개인이 살 확률 몇 %p 변하나"
           표준오차는 Driscoll-Kraay: 같은 날 두 회사가 엮인 것 + 며칠 이어지는 자기상관을 함께 보정
  2) 비교: 우도비 검정 (변수를 더한 모델이 데이터를 유의하게 더 잘 설명하나)
  3) 맞히기 (시간 순서를 지킨 평가만 사용, 섞지 않음)
     3-1) 시간 순서 5분할(TimeSeriesSplit): 앞 기간으로 학습 -> 바로 뒤 기간 테스트를 5번, 평균 AUC
     3-2) 앞 75% 학습 / 뒤 25% 테스트 + 부트스트랩 95% 신뢰구간 (A-M0, B-A 차이)
     모델: 로지스틱, 부스팅, 랜덤포레스트, KNN, SVM (하이퍼파라미터는 고정값, 표본이 작아 튜닝하지 않음)

실행
  python src/analysis/model_ab.py

결과
  results/model_coef.csv     : 모델별 계수, 표준오차, p값, 확률 변화(%p)
  results/model_compare.csv  : 우도비 검정, 5분할 평균 AUC, 테스트 성능, AUC 차이 신뢰구간
"""

import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC, RES
OUT = RES
TRAIN_SHARE = 0.75
N_SPLITS = 5
N_BOOT = 1000
SEED = 42

CONT_CONTROLS = ["exret_lag1", "kospi_ret_lag1", "net_ratio_lag1"]          # 표준화하는 연속형 통제변수
CONTROLS = CONT_CONTROLS + ["is_hynix", "dow_mon", "dow_tue", "dow_wed", "dow_thu"]
LOG_VARS = ["pre_n_news", "intra_n_news"]


def prepare(df, log_news=True):
    """EDA 결과를 반영한 모델용 변수 (panel.csv 원본은 그대로 두고 여기서만 바꿈)"""
    df = df.copy()
    df["exret_lag1"] = df["ret_lag1"] - df["kospi_ret_lag1"]          # 전일 초과수익률(%p)
    if log_news:
        for c in LOG_VARS:
            if c in df.columns:
                df[c] = np.log1p(df[c])
    return df


def news_cols(df, tag):
    """그 시간대 뉴스 변수 전부 (뉴스 심리 + 기사 수 + 뉴스 있음 표시)"""
    return [c for c in df.columns if c.startswith(f"{tag}_")]


def standardize(df, cols):
    Z = df.copy()
    for c in cols:
        s = Z[c].std()
        Z[c] = (Z[c] - Z[c].mean()) / s if s > 0 else 0.0
    return Z


# ---------------------------------------------------------------- 표준오차: Driscoll-Kraay
def dk_meat(score, groups, lags=None):
    """날짜별로 점수를 합친 뒤(같은 날 두 회사가 엮인 것) 며칠 간의 자기상관까지 Newey-West 가중치로 더한다.
    lags=0 이면 날짜 군집 표준오차와 같다."""
    S = pd.DataFrame(score).groupby(np.asarray(groups)).sum().sort_index().values
    T = len(S)
    if lags is None:
        lags = int(np.floor(4 * (T / 100) ** (2 / 9)))                 # 거래일 259일 -> 4일
    meat = S.T @ S
    for l in range(1, lags + 1):
        g = S[l:].T @ S[:-l]
        meat += (1 - l / (lags + 1)) * (g + g.T)
    return meat, T


# ---------------------------------------------------------------- 로지스틱 (해석용, 직접 구현)
def logit_fit(X, y, groups, names, lags=None):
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
    meat, G = dk_meat(X * (y - p)[:, None], groups, lags)
    V = Hinv @ meat @ Hinv * G / (G - 1)
    se = np.sqrt(np.diag(V))
    z = b / se
    llf = np.sum(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
    ame = np.mean(p * (1 - p)) * b * 100                   # 평균 한계효과(%p), 표준화된 변수는 1표준편차당
    return pd.DataFrame({"변수": names, "계수": b, "표준오차": se, "p값": 2 * stats.norm.sf(np.abs(z)),
                         "확률변화(%p)": ame}), llf


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


# ---------------------------------------------------------------- 예측 모델
def classifiers():
    return {
        "로지스틱": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "부스팅": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED),
        "랜덤포레스트": lambda: RandomForestClassifier(n_estimators=500, min_samples_leaf=10, random_state=SEED, n_jobs=-1),
        "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=25)),
        "SVM": lambda: make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(kernel="rbf", C=1.0), ensemble=False)),  # 확률 출력용 보정
    }


def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) > 1 and len(np.unique(p)) > 1 else 0.5


# ---------------------------------------------------------------- 실행
def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    raw = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    df = prepare(raw)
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
    print(f"행 {len(df)} | 개인이 산 날 {df['buy'].mean():.1%} | 기사 수는 log(1+x), 수익률은 초과수익률 사용")
    print(f"  장 전 뉴스 변수 {pre}\n  장중 뉴스 변수 {intra}\n  통제변수 {controls}")
    n_vars = len(feats["B 장전+장중"])
    if len(df) < max(60, 3 * n_vars) or df["trade_date"].nunique() < 30:
        sys.exit(f"\n[멈춤] 분석할 행이 {len(df)}개(거래일 {df['trade_date'].nunique()}일)뿐입니다. "
                 f"최소 거래일 30일 이상, 행 {max(60, 3 * n_vars)}개 이상이 필요합니다.")

    # 연속형 변수 표준화 -> 계수가 '1표준편차당'
    std_cols = [c for c in pre + intra if not c.endswith("has_news")] + CONT_CONTROLS
    Z = standardize(df, std_cols)
    yv = Z["buy"].values.astype(float)

    # 1) 해석: 전체 기간 로지스틱
    coefs, llf = [], {}
    for name, cols in feats.items():
        t, llf[name] = logit_fit(Z[cols].values.astype(float), yv, Z["trade_date"], cols)
        t.insert(0, "모델", name)
        coefs.append(t)
    coef = pd.concat(coefs, ignore_index=True)
    coef.to_csv(OUT / "model_coef.csv", index=False, encoding="utf-8-sig")

    print("\n=== 1) 1표준편차 변화 -> 개인이 살 확률 변화(%p) ===")
    show = coef[coef["변수"] != "상수"].copy()
    show["결과"] = show.apply(lambda r: f"{r['확률변화(%p)']:+.1f}%p{stars(r['p값'])} (p={r['p값']:.3f})", axis=1)
    order = [c for c in feats["B 장전+장중"]]
    print(show.pivot(index="변수", columns="모델", values="결과").reindex(order).fillna("").to_string())
    print("  * p<.05  ** p<.01  *** p<.001 | 표준오차: Driscoll-Kraay (같은 날 + 4거래일 자기상관 보정)")

    # 2) 우도비 검정
    lr_rows = []
    for a, b in [("M0 통제만", "A 장전뉴스"), ("A 장전뉴스", "B 장전+장중")]:
        stat = 2 * (llf[b] - llf[a])
        dfree = len(feats[b]) - len(feats[a])
        lr_rows.append({"모델": f"{b} vs {a}", "LR 통계량": stat, "자유도": dfree, "p값": stats.chi2.sf(stat, dfree)})
    lr = pd.DataFrame(lr_rows)
    print("\n=== 2) 우도비 검정 (변수를 더한 것이 의미 있나) ===")
    print(lr.round(4).to_string(index=False))

    dates = np.array(sorted(df["trade_date"].unique()))
    clfs = classifiers()
    warnings.filterwarnings("ignore", category=UserWarning)

    # 3-1) 시간 순서 5분할
    print(f"\n=== 3-1) 시간 순서 {N_SPLITS}분할 평균 AUC (앞 기간 학습 -> 바로 뒤 기간 테스트, 0.5 = 찍기) ===")
    cv_rows = []
    for k, (tri, tei) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(dates), 1):
        tr, te = df["trade_date"].isin(dates[tri]), df["trade_date"].isin(dates[tei])
        ytr, yte = df.loc[tr, "buy"].values, df.loc[te, "buy"].values
        cv_rows.append({"fold": k, "모델": "기준: 어제 따라하기", "AUC": auc(yte, df.loc[te, "buy_lag1"].values)})
        for fname, cols in feats.items():
            for cname, make in clfs.items():
                m = make().fit(df.loc[tr, cols].values.astype(float), ytr)
                p = m.predict_proba(df.loc[te, cols].values.astype(float))[:, 1]
                cv_rows.append({"fold": k, "모델": f"{fname} ({cname})", "AUC": auc(yte, p)})
    cv = pd.DataFrame(cv_rows)
    cv_sum = cv.groupby("모델", sort=False)["AUC"].agg(["mean", "std"]).rename(columns={"mean": "평균 AUC", "std": "표준편차"})
    wide = cv_sum["평균 AUC"].copy()
    tbl = pd.DataFrame({c: [wide.get(f"{f} ({c})", np.nan) for f in feats] for c in clfs}, index=list(feats))
    print(tbl.round(3).to_string())
    print(f"  기준(어제 따라하기): {wide.get('기준: 어제 따라하기', np.nan):.3f}")

    # 3-2) 75/25 테스트 + 부트스트랩
    cut = dates[int(len(dates) * TRAIN_SHARE)]
    tr, te = df["trade_date"] < cut, df["trade_date"] >= cut
    ytr, yte = df.loc[tr, "buy"].values, df.loc[te, "buy"].values
    print(f"\n=== 3-2) 테스트 성능 (학습 {cut} 이전 {tr.sum()}행 / 테스트 {cut}~ {te.sum()}행, "
          f"테스트 기간 개인이 산 날 {yte.mean():.1%}) ===")
    preds = {"기준: 다수 클래스": np.full(te.sum(), ytr.mean()),
             "기준: 어제 따라하기": df.loc[te, "buy_lag1"].values.astype(float)}
    for fname, cols in feats.items():
        for cname, make in clfs.items():
            m = make().fit(df.loc[tr, cols].values.astype(float), ytr)
            preds[f"{fname} ({cname})"] = m.predict_proba(df.loc[te, cols].values.astype(float))[:, 1]
    perf = pd.DataFrame([{"모델": n, "AUC": auc(yte, p), "정확도": accuracy_score(yte, (p >= 0.5).astype(int)),
                          "Brier": brier_score_loss(yte, np.clip(p, 0, 1))} for n, p in preds.items()])
    print(perf.round(3).to_string(index=False))

    # 뉴스를 더한 효과: 테스트 날짜를 다시 뽑아 1,000번 반복 (로지스틱 기준)
    rng = np.random.default_rng(SEED)
    te_dates = np.array(sorted(df.loc[te, "trade_date"].unique()))
    idx_by_date = df.loc[te, ["trade_date"]].reset_index(drop=True).groupby("trade_date").indices
    p0, pa, pb = (preds[f"{n} (로지스틱)"] for n in feats)
    d_a0, d_ba = [], []
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_by_date[d] for d in rng.choice(te_dates, size=len(te_dates), replace=True)])
        yy = yte[idx]
        if len(np.unique(yy)) < 2:
            continue
        d_a0.append(auc(yy, pa[idx]) - auc(yy, p0[idx]))
        d_ba.append(auc(yy, pb[idx]) - auc(yy, pa[idx]))
    ci_rows = []
    for label, d in [("A - M0 (장 전 뉴스가 더한 예측력)", d_a0), ("B - A (장중 뉴스가 더한 설명력)", d_ba)]:
        m, lo, hi = np.mean(d), np.percentile(d, 2.5), np.percentile(d, 97.5)
        verdict = "유의 (구간에 0 없음)" if lo > 0 or hi < 0 else "유의하지 않음 (구간에 0 포함)"
        print(f"  {label}: AUC {m:+.3f}  [95% CI {lo:+.3f} ~ {hi:+.3f}]  -> {verdict}")
        ci_rows.append({"모델": label, "AUC 차이": m, "CI 하한": lo, "CI 상한": hi})

    out = pd.concat([lr.assign(구분="2) 우도비 검정"),
                     cv_sum.reset_index().assign(구분=f"3-1) 시간 순서 {N_SPLITS}분할 평균 AUC"),
                     perf.assign(구분="3-2) 75/25 테스트 성능"),
                     pd.DataFrame(ci_rows).assign(구분="3-2) AUC 차이 (로지스틱, 부트스트랩)")], ignore_index=True)
    out = out[["구분"] + [c for c in out.columns if c != "구분"]]
    out.to_csv(OUT / "model_compare.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'model_coef.csv'}, {OUT / 'model_compare.csv'}")


if __name__ == "__main__":
    main()
