"""
model_ab.py
장 전 뉴스 심리로 당일 개인 투자자의 순매수 여부(순매수일 1 / 순매도일 0)를 예측하는 머신러닝 분류.

  입력(독립변수) : 장 전 금융 감성, 장 전 긍정감정, 장 전 부정감정  (아침 9시 전에 계산 가능한 값만)
  출력(종속변수) : 순매수 여부
  분류 모델      : 로지스틱, 부스팅, 랜덤포레스트, KNN, SVM (하이퍼파라미터는 고정값, 표본이 작아 튜닝하지 않음)

평가
  1) 시간 순서 5분할(TimeSeriesSplit): 앞 기간 학습 -> 바로 뒤 기간 평가를 5번, 평균 ROC-AUC·F1
  2) 앞 75% 학습 / 뒤 25% 평가: 정확도, 정밀도, 재현율, F1, ROC-AUC, 혼동행렬 (예측 확률 0.5 이상이면 순매수일)
     + 로지스틱의 ROC-AUC 부트스트랩 95% 신뢰구간 (0.5를 포함하면 우연 수준과 구분되지 않음)
  자료는 날짜 순서를 지켜 나누므로, 평가 기간의 정보가 학습에 섞이지 않는다.

실행
  python src/analysis/model_ab.py

결과
  results/model_compare.csv : 5분할 평균, 테스트 성능(혼동행렬 TN·FP·FN·TP 포함), ROC-AUC 신뢰구간
"""

import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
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

# 독립변수: 코드 이름 -> 보고서 한글 이름
FEATURES = {"pre_fb_net": "장 전 금융 감성",
            "pre_kote_긍정감정": "장 전 긍정감정",
            "pre_kote_부정감정": "장 전 부정감정"}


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


def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    df = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    miss = [c for c in FEATURES if c not in df.columns]
    if miss:
        sys.exit(f"panel.csv 에 없는 변수: {miss}. build_panel.py 를 다시 실행하세요.")
    cols = list(FEATURES)
    X, y = df[cols].values.astype(float), df["buy"].values
    print(f"행 {len(df)} | 순매수일 {y.mean():.1%} | 입력: {', '.join(FEATURES.values())}")

    dates = np.array(sorted(df["trade_date"].unique()))
    clfs = classifiers()
    warnings.filterwarnings("ignore", category=UserWarning)

    # 1) 시간 순서 5분할
    print(f"\n=== 1) 시간 순서 {N_SPLITS}분할 평균 (앞 기간 학습 -> 바로 뒤 기간 평가) | ROC-AUC 0.5 = 무작위 ===")
    cv_rows = []
    for k, (tri, tei) in enumerate(TimeSeriesSplit(n_splits=N_SPLITS).split(dates), 1):
        tr, te = df["trade_date"].isin(dates[tri]).values, df["trade_date"].isin(dates[tei]).values
        for cname, make in clfs.items():
            m = make().fit(X[tr], y[tr])
            p = m.predict_proba(X[te])[:, 1]
            cv_rows.append({"fold": k, "모델": cname, "ROC-AUC": auc(y[te], p),
                            "F1": f1_score(y[te], (p >= 0.5).astype(int), zero_division=0)})
    cv = pd.DataFrame(cv_rows)
    cv_sum = cv.groupby("모델", sort=False)[["ROC-AUC", "F1"]].mean().add_prefix("평균 ")
    print(cv_sum.round(3).to_string())

    # 2) 75/25 테스트
    cut = dates[int(len(dates) * TRAIN_SHARE)]
    tr, te = (df["trade_date"] < cut).values, (df["trade_date"] >= cut).values
    ytr, yte = y[tr], y[te]
    print(f"\n=== 2) 테스트 성능 (학습 {cut} 이전 {tr.sum()}행 / 테스트 {cut}~ {te.sum()}행, "
          f"테스트 기간 순매수일 {yte.mean():.1%}) | 예측 확률 0.5 이상이면 순매수일 ===")
    preds = {}
    for cname, make in clfs.items():
        preds[cname] = make().fit(X[tr], ytr).predict_proba(X[te])[:, 1]
    rows = []
    for n, p in preds.items():
        yhat = (p >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, yhat, labels=[0, 1]).ravel()
        rows.append({"모델": n, "정확도": accuracy_score(yte, yhat), "정밀도": precision_score(yte, yhat, zero_division=0),
                     "재현율": recall_score(yte, yhat, zero_division=0), "F1": f1_score(yte, yhat, zero_division=0),
                     "ROC-AUC": auc(yte, p), "TN": tn, "FP": fp, "FN": fn, "TP": tp})
    perf = pd.DataFrame(rows)
    print(perf[["모델", "정확도", "정밀도", "재현율", "F1", "ROC-AUC"]].round(3).to_string(index=False))
    print("\n  혼동행렬                     예측 순매도일  예측 순매수일")
    for n in ["로지스틱"]:
        r = perf[perf["모델"] == n].iloc[0]
        print(f"  {n:<16} 실제 순매도일 {r['TN']:>10} {r['FP']:>13}")
        print(f"  {'':<16} 실제 순매수일 {r['FN']:>10} {r['TP']:>13}")

    # 로지스틱 ROC-AUC 신뢰구간: 테스트 날짜를 다시 뽑아 1,000번 반복 (같은 날 두 회사는 함께 뽑음)
    rng = np.random.default_rng(SEED)
    te_dates = np.array(sorted(df.loc[te, "trade_date"].unique()))
    idx_by_date = df.loc[te, ["trade_date"]].reset_index(drop=True).groupby("trade_date").indices
    pl = preds["로지스틱"]
    boot = []
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_by_date[d] for d in rng.choice(te_dates, size=len(te_dates), replace=True)])
        if len(np.unique(yte[idx])) < 2:
            continue
        boot.append(auc(yte[idx], pl[idx]))
    m, lo, hi = auc(yte, pl), np.percentile(boot, 2.5), np.percentile(boot, 97.5)
    verdict = "0.5보다 높음" if lo > 0.5 else "0.5보다 낮음" if hi < 0.5 else "0.5 포함 (우연 수준과 구분되지 않음)"
    print(f"\n  로지스틱 ROC-AUC {m:.3f}  [95% 신뢰구간 {lo:.3f} ~ {hi:.3f}]  -> {verdict}")

    out = pd.concat([cv_sum.reset_index().assign(구분=f"1) 시간 순서 {N_SPLITS}분할 평균"),
                     perf.assign(구분="2) 75/25 테스트 성능"),
                     pd.DataFrame([{"모델": "로지스틱", "ROC-AUC": m, "CI 하한": lo, "CI 상한": hi}]).assign(
                         구분="2) ROC-AUC 신뢰구간 (부트스트랩)")],
                    ignore_index=True)
    out = out[["구분"] + [c for c in out.columns if c != "구분"]]
    out.to_csv(OUT / "model_compare.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'model_compare.csv'}")


if __name__ == "__main__":
    main()
