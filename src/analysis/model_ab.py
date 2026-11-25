"""
model_ab.py
장 전 뉴스 심리로 당일 개인 투자자의 순매수 여부(순매수일 1 / 순매도일 0)를 예측하는 분류 모형.
강의 자료(5주차 머신러닝의 기본 개념, 7주차 로지스틱 회귀분석과 의사결정나무)의 방법만 씀.

  독립변수 : 장 전 금융 감성, 장 전 긍정감정, 장 전 부정감정  (아침 9시 전에 알 수 있는 값만)
  종속변수 : 순매수 여부 (양성 = 순매수일)
  모형     : 로지스틱 회귀, 부스팅, 랜덤포레스트, k-NN, SVM (5주차 12쪽)

절차 (5주차 26쪽)
  1) 자료 분할   : 학습 자료 70% / 평가 자료 30% (5주차 16쪽 7:3).
                   시간 순서가 있는 자료라 무작위로 섞지 않고 과거로 학습, 이후로 평가 (5주차 27쪽)
  2) 교차검증    : 학습 자료만 5개 조각으로 나눠 교차검증 (cv=5, 7주차 43쪽).
                   검증 조각이 학습 조각보다 항상 뒤에 오게 나눔 (5주차 27쪽)
  3) 초매개변수  : 후보 조합마다 교차검증 정확도를 구해 가장 좋은 조합을 고름 (GridSearchCV, scoring='accuracy')
                   로지스틱 회귀는 초매개변수 없이 최대가능도로 적합 (7주차 11쪽)
  4) 재학습      : 고른 조합으로 학습 자료 전체에 다시 적합 (best_estimator_)
  5) 최종 평가   : 평가 자료로 1회. 혼동행렬, 정확도, 정밀도, 재현율, F1, AUC (7주차 25·26·45쪽)
                   + 학습 정확도와 평가 정확도를 함께 보고 과적합·과소적합 판단 (5주차 21·22쪽)
  표준화는 거리·경계를 쓰는 k-NN, SVM만, 분할한 뒤 학습 자료의 평균·표준편차로 (5주차 27쪽)

실행
  python src/analysis/model_ab.py

결과
  results/model_compare.csv : 평가 자료 성능(혼동행렬 TN·FP·FN·TP 포함), 학습 정확도
  results/model_tuning.csv  : 모형별 고른 초매개변수, 교차검증 정확도
"""

import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import PROC, RES
OUT = RES
TRAIN_SHARE = 0.7      # 학습 자료 70% / 평가 자료 30%
CV = 5                 # 5-겹 교차검증
SEED = 42

# 독립변수: 코드 이름 -> 보고서 한글 이름
FEATURES = {"pre_fb_net": "장 전 금융 감성",
            "pre_kote_긍정감정": "장 전 긍정감정",
            "pre_kote_부정감정": "장 전 부정감정"}

# 로지스틱 회귀: 벌점 없는 최대가능도 적합 (sklearn 1.8부터 C=np.inf, 그 전은 penalty=None)
_SK18 = tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)
_LOGIT = dict(C=np.inf) if _SK18 else dict(penalty=None)


def models():
    """모형 이름 -> (모형, 초매개변수 후보). 후보가 없으면 교차검증 없이 학습 자료 전체에 적합."""
    return {
        "로지스틱 회귀": (LogisticRegression(max_iter=2000, **_LOGIT), None),
        "부스팅": (HistGradientBoostingClassifier(max_iter=100, random_state=SEED),
                 {"max_depth": [1, 2, 3], "min_samples_leaf": [20, 30, 50], "learning_rate": [0.03, 0.1]}),
        "랜덤포레스트": (RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
                   {"max_depth": [2, 3, 4, 6], "min_samples_leaf": [20, 30, 50]}),
        "k-NN": (make_pipeline(StandardScaler(), KNeighborsClassifier()),
                 {"kneighborsclassifier__n_neighbors": [15, 25, 45, 75]}),
        "SVM": (make_pipeline(StandardScaler(), SVC(kernel="rbf")),
                {"svc__C": [0.1, 0.3, 1, 3], "svc__gamma": ["scale", 0.1]}),
    }


def date_folds(df_dates, k):
    """학습 자료를 날짜 순서로 k개 조각으로 나눔. 검증 조각은 항상 학습 조각 뒤 (같은 날 두 회사는 같은 조각)"""
    dates = np.array(sorted(np.unique(df_dates)))
    return [(np.where(np.isin(df_dates, dates[a]))[0], np.where(np.isin(df_dates, dates[b]))[0])
            for a, b in TimeSeriesSplit(n_splits=k).split(dates)]


def score(m, X):
    """AUC 계산용 점수: 확률을 주는 모형은 순매수일 확률, SVM은 결정경계로부터의 거리"""
    return m.predict_proba(X)[:, 1] if hasattr(m, "predict_proba") else m.decision_function(X)


def main():
    f = PROC / "panel.csv"
    if not f.exists():
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    df = pd.read_csv(f).sort_values(["trade_date", "company"]).reset_index(drop=True)
    miss = [c for c in FEATURES if c not in df.columns]
    if miss:
        sys.exit(f"panel.csv 에 없는 변수: {miss}. build_panel.py 를 다시 실행하세요.")
    X, y = df[list(FEATURES)].values.astype(float), df["buy"].values
    print(f"행 {len(df)} | 순매수일 {y.mean():.1%} | 독립변수: {', '.join(FEATURES.values())}")
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    # 1) 자료 분할: 앞 70% 학습 자료 / 뒤 30% 평가 자료
    dates = np.array(sorted(df["trade_date"].unique()))
    cut = dates[int(len(dates) * TRAIN_SHARE)]
    tr, te = (df["trade_date"] < cut).values, (df["trade_date"] >= cut).values
    ytr, yte = y[tr], y[te]
    print(f"학습 자료 {cut} 이전 {tr.sum()}행 (순매수일 {ytr.mean():.1%}) / "
          f"평가 자료 {cut}~ {te.sum()}행 (순매수일 {yte.mean():.1%})")

    # 2)~4) 학습 자료 안에서 5-겹 교차검증으로 초매개변수 선택 -> 학습 자료 전체에 재학습
    print(f"\n=== 초매개변수 선택 (학습 자료 안 {CV}-겹 교차검증, 교차검증 정확도 기준) ===")
    folds = date_folds(df.loc[tr, "trade_date"].values, CV)
    fitted, tune_rows = {}, []
    for name, (mdl, grid) in models().items():
        if grid is None:
            fitted[name] = clone(mdl).fit(X[tr], ytr)
            print(f"  {name:<8} 초매개변수 없음 (최대가능도로 적합)")
            continue
        gs = GridSearchCV(mdl, grid, cv=folds, scoring="accuracy", n_jobs=-1).fit(X[tr], ytr)
        fitted[name] = gs.best_estimator_
        best = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in gs.best_params_.items())
        tune_rows.append({"모형": name, "고른 초매개변수": best, "교차검증 정확도": gs.best_score_})
        print(f"  {name:<8} {best:<45} 교차검증 정확도 {gs.best_score_:.3f}")
    pd.DataFrame(tune_rows).to_csv(OUT / "model_tuning.csv", index=False, encoding="utf-8-sig")

    # 5) 최종 평가: 평가 자료로 1회 (임계값 0.5)
    rows = []
    for name, m in fitted.items():
        pred, pred_tr = m.predict(X[te]), m.predict(X[tr])
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        rows.append({"모형": name, "정확도": accuracy_score(yte, pred), "정밀도": precision_score(yte, pred, zero_division=0),
                     "재현율": recall_score(yte, pred, zero_division=0), "F1": f1_score(yte, pred, zero_division=0),
                     "AUC": roc_auc_score(yte, score(m, X[te])), "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                     "학습 정확도": accuracy_score(ytr, pred_tr)})
    perf = pd.DataFrame(rows)
    print("\n=== 평가 자료 성능 ===")
    print(perf[["모형", "정확도", "정밀도", "재현율", "F1", "AUC"]].round(3).to_string(index=False))
    print("\n  과적합 판단: 학습 정확도 vs 평가 정확도")
    t = perf[["모형", "학습 정확도", "정확도"]].rename(columns={"정확도": "평가 정확도"})
    t["차이"] = t["학습 정확도"] - t["평가 정확도"]
    print(t.round(3).to_string(index=False))
    print("\n  혼동행렬                     예측 순매도일  예측 순매수일")
    for r in perf.itertuples():
        print(f"  {r.모형:<14} 실제 순매도일 {r.TN:>10} {r.FP:>13}")
        print(f"  {'':<14} 실제 순매수일 {r.FN:>10} {r.TP:>13}")

    perf.to_csv(OUT / "model_compare.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'model_compare.csv'}, {OUT / 'model_tuning.csv'}")


if __name__ == "__main__":
    main()
