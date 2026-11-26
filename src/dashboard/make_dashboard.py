"""
make_dashboard.py
data/processed, results 폴더의 분석 결과로 웹 대시보드(HTML 파일 1개)를 만든다. 인터넷 없이 브라우저로 열린다.

  화면
    1) 요약 숫자: 기간, 거래일, 순매수일 비율, 장 전 뉴스 예측력(AUC)
    2) 날짜별: 장 전 금융 감성  /  순매수 비율   (같은 날짜 축, 그래프 2개)
    3) 감성 이상값과 그날 이슈 (이상값 점 마우스 = 그날 기사, 클릭 = 기사 목록)
    4) 분류 모형 예측 성능 (평가 자료 AUC, 평가 자료 성능·혼동행렬, 고른 초매개변수)
    5) 뉴스 심리 추이 (장 전 / 장중 × 금융 감성·긍정감정·부정감정, 5거래일 이동평균): 마우스 = 그날 기사, 클릭 = 기사 목록
    6) 순매수일 비율 (회사별 · 요일별): 마우스 = 날 수, 클릭 = 그 요일 날짜 목록 (날짜를 누르면 그날 장 전 기사)
    7) 기사 시각 분포 (장 전 / 장중): 마우스 = 건수, 클릭 = 그 시간대 기사 목록
    8) 기사 목록 창: 그래프에서 누른 날짜·막대·점의 기사를 오른쪽 옆 창으로 보여 줌 (제목·점수만, 본문 없음, ✕·Esc로 닫기)

준비 (있는 것만 씀. panel.csv 는 꼭 필요)
  data/processed/panel.csv          <- build_panel.py
  data/processed/news_assigned.csv  <- build_panel.py
  data/crawl/news_scores.csv        <- embed_news.py
  results/model_compare.csv  <- model_ab.py
  results/model_tuning.csv   <- model_ab.py (고른 초매개변수)
  results/cluster/cluster_days.csv, cluster_summary.csv <- cluster.py (k-평균 군집, 실루엣 계수가 가장 큰 k = 2를 그림)

실행
  python src/dashboard/make_dashboard.py            -> results/dashboard.html  (더블클릭으로 열기)
  python src/dashboard/make_dashboard.py --watch    -> 5분마다 다시 만듦 (수집 중에 켜두기). 브라우저도 5분마다 새로고침
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import CRAWL, PROC, RES
HTML = RES / "dashboard.html"
WATCH_SEC = 300


def read(name, **kw):
    p = next((d / name for d in (PROC, CRAWL, RES) if (d / name).exists()), RES / name)   # 분석표 / 크롤링 결과 / 모델 결과
    return pd.read_csv(p, **kw) if p.exists() else None


def build():
    panel = read("panel.csv")
    if panel is None:
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    panel = panel.sort_values(["company", "trade_date"])
    kote_cols = [c for c in panel.columns if c.startswith("pre_kote_")]

    SV = [c for c in ["pre_fb_net", "pre_kote_긍정감정", "pre_kote_부정감정",
                      "intra_fb_net", "intra_kote_긍정감정", "intra_kote_부정감정"] if c in panel.columns]
    if "intra_has_news" in panel.columns:                  # 장중 기사가 없는 날의 0은 '값 없음'
        icol = [c for c in SV if c.startswith("intra_")]
        panel.loc[panel["intra_has_news"] == 0, icol] = float("nan")
    for c in SV:                                           # 5거래일 이동평균 (eda.py 4_sentiment 와 같음)
        panel["ma_" + c] = panel.groupby("company")[c].transform(lambda x: x.rolling(5, min_periods=2).mean())
    panel["ma20_net_ratio"] = panel.groupby("company")["net_ratio"].transform(lambda x: x.rolling(20, min_periods=5).mean())
    iqr = {}                                               # 이상값 기준 (eda.py 와 같은 IQR 1.5배, 두 회사 전체)
    for c in SV:
        v = panel[c].dropna(); q1, q3 = v.quantile(.25), v.quantile(.75)
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        iqr[c] = {"lo": round(float(lo), 4), "hi": round(float(hi), 4), "q1": round(float(q1), 4), "q3": round(float(q3), 4),
                  "med": round(float(v.median()), 4), "wlo": round(float(v[v >= lo].min()), 4), "whi": round(float(v[v <= hi].max()), 4),
                  "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
    daily = panel[["company", "trade_date", "buy", "net_ratio", "ma20_net_ratio"] + SV + ["ma_" + c for c in SV]].copy()
    daily = daily.rename(columns={"trade_date": "date"})

    # k-평균 군집 (cluster.py 결과, 실루엣 계수가 가장 큰 k = 2)
    K = 2
    cluster = {"k": K, "summary": []}
    cd, cs = read("cluster/cluster_days.csv"), read("cluster/cluster_summary.csv")
    if cd is not None and f"군집_k{K}" in cd.columns:
        cd = cd.rename(columns={"trade_date": "date", f"군집_k{K}": "cl"})[["date", "company", "cl"]]
        cd["date"] = cd["date"].astype(str).str[:10]
        daily = daily.merge(cd, on=["date", "company"], how="left")
    if cs is not None:
        cluster["summary"] = [{"cl": int(r["군집"]), "n": int(r["날 수"]), "fb": float(r["평균 장 전 금융 감성"]),
                               "pos": float(r["평균 장 전 긍정감정"]), "neg": float(r["평균 장 전 부정감정"]),
                               "nbuy": int(r["순매수일 수"]), "rate": float(r["순매수일 비율"])}
                              for r in cs[cs["k"] == K].to_dict("records")]

    # 순매수일 vs 순매도일 감정 평균 (뉴스 있는 날만)
    emo = []
    has = panel[panel["pre_has_news"] == 1] if "pre_has_news" in panel else panel
    for comp, g in list(has.groupby("company")) + [("전체", has)]:
        for c in kote_cols:
            emo.append({"company": comp, "var": "장 전 " + c.replace("pre_kote_", ""),
                        "buy": g.loc[g["buy"] == 1, c].mean(), "sell": g.loc[g["buy"] == 0, c].mean(),
                        "n_buy": int((g["buy"] == 1).sum()), "n_sell": int((g["buy"] == 0).sum())})

    # 기사 목록
    articles = []
    asg, sc = read("news_assigned.csv"), read("news_scores.csv")
    if asg is not None:
        a = asg.copy()
        if sc is not None:
            keep = [c for c in ["url", "fb_body_positive", "fb_body_negative", "kote_top3", "kote_기대감", "kote_안심/신뢰",
                                "kote_불안/걱정", "kote_공포/무서움"] if c in sc.columns]
            a = a.merge(sc[keep].drop_duplicates("url"), on="url", how="left")
        a["fb_net"] = a.get("fb_body_positive", 0) - a.get("fb_body_negative", 0)
        pos = [c for c in ["kote_기대감", "kote_안심/신뢰"] if c in a.columns]
        neg = [c for c in ["kote_불안/걱정", "kote_공포/무서움"] if c in a.columns]
        a["pos"] = a[pos].mean(axis=1) if pos else float("nan")        # 기사 긍정감정 (두 감정 평균)
        a["neg"] = a[neg].mean(axis=1) if neg else float("nan")        # 기사 부정감정
        a = a[a["window"].isin(["pre", "intra"])]
        if "used" in a.columns:
            a = a[a["used"] == 1]                                   # 심리 점수 계산에 쓴 기사만 (하루 최대 10건)
        kst = pd.to_datetime(a["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Seoul")
        a = a.assign(kst=kst.dt.strftime("%Y-%m-%d %H:%M"), hour=kst.dt.hour)
        rnd = lambda v: None if pd.isna(v) else round(float(v), 3)
        for r in a.itertuples():
            articles.append({"company": r.company, "date": str(r.trade_date)[:10], "w": r.window,
                             "ts": "" if pd.isna(r.hour) else r.kst, "hour": None if pd.isna(r.hour) else int(r.hour),
                             "title": str(r.title), "url": str(r.url),
                             "fb": rnd(r.fb_net), "pos": rnd(r.pos), "neg": rnd(r.neg),
                             "top": str(getattr(r, "kote_top3", "") or "").replace("nan", "")})

    # 모델 결과
    model = {"perf": [], "test": [], "tune": []}
    cmp_ = read("model_compare.csv")
    if cmp_ is not None:
        for r in cmp_.to_dict("records"):                                     # 평가 자료 성능 (모형마다 한 줄)
            model["test"].append({k: (str(r[k]) if k == "모형" else float(r[k]) if pd.notna(r.get(k)) else None)
                                  for k in ["모형", "정확도", "정밀도", "재현율", "F1", "AUC", "TN", "FP", "FN", "TP", "학습 정확도"]})
            model["perf"].append({"model": str(r["모형"]), "auc": float(r["AUC"])})

    tun = read("model_tuning.csv")                                          # 학습 자료 안 교차검증으로 고른 초매개변수
    if tun is not None:
        model["tune"] = [{"모형": str(r["모형"]), "값": str(r["고른 초매개변수"]), "cv": float(r["교차검증 정확도"])}
                         for r in tun.to_dict("records")]

    meta = {
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "start": str(daily["date"].min()), "end": str(daily["date"].max()),
        "n_days": int(daily["date"].nunique()), "n_articles": len({x["url"] for x in articles}),
        "watch": "--watch" in sys.argv,
    }
    data = {"meta": meta, "daily": daily.round(4).astype(object).where(daily.notna(), None).to_dict("records"),
            "emo": [{k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in e.items()} for e in emo],
            "articles": articles, "model": model, "iqr": iqr, "cluster": cluster}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    if meta["watch"]:
        html = html.replace("<!--REFRESH-->", f'<meta http-equiv="refresh" content="{WATCH_SEC}">')
    HTML.write_text(html, encoding="utf-8")
    print(f"{meta['built']} 저장: {HTML}  (거래일 {meta['n_days']}, 기사 {meta['n_articles']})")


TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<!--REFRESH-->
<title>뉴스 심리와 개인 매매</title>
<style>
:root{color-scheme:light;--bg:#f6f5f2;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e4e2dc;--axis:#c3c2b7;
 --s1:#2a78d6;--s2:#eb6834;--buy:#2a78d6;--sell:#e34948;--mid:#f0efec;--focus:#2a78d6;--k1:#7b4fa0;--k2:#898781;--k3:#2e8b57}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#111110;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2b2b29;--axis:#383835;
 --s1:#3987e5;--s2:#d95926;--buy:#3987e5;--sell:#e66767;--mid:#383835;--k1:#a77fd0;--k2:#a3a29b;--k3:#4fb07c}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#111110;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2b2b29;--axis:#383835;
 --s1:#3987e5;--s2:#d95926;--buy:#3987e5;--sell:#e66767;--mid:#383835;--k1:#a77fd0;--k2:#a3a29b;--k3:#4fb07c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0}h2{font-size:15px;margin:0 0 2px}.sub{color:var(--ink2);margin:2px 0 0}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 16px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--surface)}
.seg button{border:0;background:none;color:var(--ink2);padding:7px 12px;font:inherit;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--surface)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.tile .k{color:var(--ink2);font-size:12px}.tile .v{font-size:22px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}.tile .n{color:var(--muted);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:820px){.grid2{grid-template-columns:1fr}}
.card{margin-bottom:12px}.note{color:var(--muted);font-size:12px;margin:4px 0 0}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--muted);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--ink2);font-size:12px;margin:6px 0 2px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
#tip{position:fixed;pointer-events:none;z-index:30 !important;background:var(--surface);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;z-index:9;min-width:150px}
#tip b{font-size:14px;font-variant-numeric:tabular-nums}#tip .r{display:flex;align-items:center;gap:6px;margin-top:2px}#tip .r s{display:inline-block;width:12px;height:2px;text-decoration:none}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--ink2);font-weight:600;font-size:12px}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}a{color:var(--s1)}
.pill{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;border:1px solid var(--line);color:var(--ink2);white-space:nowrap}
.empty{color:var(--muted);padding:12px 0}.hit{cursor:pointer}
.cmgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:14px;margin-top:8px}
.cm h3{font-size:13px;margin:0 0 6px}.cm table{font-size:12px}.cm th,.cm td{padding:6px 6px;text-align:center;border:1px solid var(--line)}
.cm td.c{font-weight:650;font-variant-numeric:tabular-nums;font-size:14px}.cm .acc{color:var(--muted);font-size:11.5px;margin-top:4px}
.mini{display:grid;grid-template-columns:1fr 1fr;gap:4px 18px}@media(max-width:820px){.mini{grid-template-columns:1fr}}
.mini h3{font-size:12.5px;margin:8px 0 0;color:var(--ink2);font-weight:600}
#tip .t{color:var(--ink2);max-width:340px;white-space:normal;margin-top:3px;line-height:1.35}#tip .t em{font-style:normal;color:var(--ink);font-variant-numeric:tabular-nums;margin-right:6px}
.selbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:6px 0 8px}.selbar .seg button{padding:5px 10px}
button.ghost{border:1px solid var(--line);background:var(--surface);color:var(--ink2);border-radius:8px;padding:5px 10px;cursor:pointer;font:inherit}
tr.click{cursor:pointer}tr.click:hover td{background:var(--mid)}tr.sub td{background:var(--bg);font-size:12.5px}
#artCard{position:fixed;top:0;right:0;bottom:0;width:min(600px,100vw);margin:0;border-radius:12px 0 0 12px;overflow-y:auto;z-index:20;
 box-shadow:-8px 0 24px rgba(0,0,0,.16);transform:translateX(105%);visibility:hidden;transition:transform .2s ease,visibility .2s}
#artCard.open{transform:none;visibility:visible}
.dhead{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;position:sticky;top:-14px;background:var(--surface);padding:4px 0 6px;z-index:1}
button.x{border:1px solid var(--line);background:var(--surface);color:var(--ink2);border-radius:8px;width:32px;height:32px;cursor:pointer;font:inherit;flex:none}
@media(min-width:1500px){body.dopen .wrap{margin-right:600px;margin-left:max(16px,calc((100vw - 600px - 1180px)/2))}}
button.theme{border:1px solid var(--line);background:var(--surface);color:var(--ink2);border-radius:8px;padding:6px 10px;cursor:pointer;font:inherit}
</style></head><body><div class="wrap">
<div class="top"><div><h1>뉴스 심리와 개인 투자자 매매 방향</h1><p class="sub">장 시작 전 뉴스 심리가 그날 개인 투자자의 '사자 / 팔자'를 움직이는가 · 삼성전자 · SK하이닉스</p></div>
<div><span class="note" id="built"></span> <button class="theme" id="theme" type="button">화면 밝기</button></div></div>

<div class="filters"><div class="seg" id="fComp"></div><div class="seg" id="fRange"></div></div>
<div class="tiles" id="tiles"></div>

<div class="card"><h2>장 전 금융 감성</h2><p class="note">전날 15:30 ~ 당일 09:00 기사들의 KR-FinBert-SC 긍정 확률 − 부정 확률 평균. 위쪽일수록 낙관적인 뉴스. 날짜를 누르면 오른쪽에 그날 기사가 나옵니다.</p><div id="cSent"></div></div>
<div class="card"><h2>순매수 비율</h2><p class="note">(개인 매수 금액 − 개인 매도 금액) ÷ (개인 매수 금액 + 개인 매도 금액). 위로 = 순매수일, 아래로 = 순매도일.</p>
<div class="legend"><span><i style="background:var(--buy)"></i>순매수</span><span><i style="background:var(--sell)"></i>순매도</span><span><i style="background:var(--ink);height:2px"></i>20거래일 이동평균</span></div><div id="cNet"></div></div>

<div class="grid2">
<div class="card"><h2>혼동행렬 (평가 자료)</h2><p class="note">앞 70% 학습 자료 / 뒤 30% 평가 자료. 양성 = 순매수일. 칸 숫자 = 날 수. 파란 칸(왼쪽 위·오른쪽 아래) = 맞힌 날, 진할수록 많음.</p><div class="cmgrid" id="cCM"></div></div>
<div class="card"><h2>예측 성능 (평가 자료 AUC)</h2><p class="note">장 전 금융 감성·긍정감정·부정감정으로 앞 70% 학습 자료를 학습해 뒤 30% 평가 자료를 맞힌 결과. AUC 0.5 = 무작위 추측, 1 = 완벽한 분류. 초매개변수는 학습 자료 안에서만 5-겹 교차검증 정확도로 고름(평가 자료는 쓰지 않음).</p><div id="cAuc"></div><div id="cDiff"></div><div id="tTest"></div></div>
</div>
<div class="card"><h2>감성 이상값과 그날 이슈</h2><p class="note">상자 = 가운데 50%(Q1~Q3), 상자 안 선 = 중앙값, 수염 = 정상 범위(IQR 1.5배) 안의 최솟값~최댓값, 수염 밖 큰 점 = 이상값(색 = 회사). 이상값 점에 마우스를 올리면 그날 값·개인 매매·기사, 누르면 오른쪽 기사 목록에 그날 기사 전체가 나옵니다.</p>
<div class="legend" id="lgComp3"></div><div id="cEmo"></div></div>
<div class="card"><h2 id="clTitle">k-평균 군집화 (장 전 뉴스 심리)</h2><p class="note">장 전 금융 감성·긍정감정·부정감정이 비슷한 날끼리 묶은 결과(두 회사 전체, 순매수 여부·날짜는 묶을 때 쓰지 않음). 군집 수는 k = 2~8 중 실루엣 계수가 가장 큰 k = 2. 점 하나 = 회사·하루, 색 = 군집, × = 군집 중심. 점에 마우스를 올리면 그날 값·개인 매매·기사, 누르면 오른쪽 기사 목록에 그날 장 전 기사 전체가 나옵니다.</p>
<div class="legend" id="lgCl"></div><div id="cCl"></div><div id="tCl"></div></div>
<div class="card"><h2>뉴스 심리 추이 (5거래일 이동평균)</h2><p class="note">왼쪽 장 전(전날 15:30 ~ 당일 09:00, 모형 입력), 오른쪽 장중(09:00 ~ 15:30, 장중 기사가 있는 날만, EDA 참고). 선 위에 마우스를 올리면 그날 기사, 누르면 오른쪽 기사 목록에 그날 기사 전체가 나옵니다.</p>
<div class="legend" id="lgComp"></div><div class="mini" id="cTrend"></div></div>
<div class="grid2">
<div class="card"><h2>순매수일 비율</h2><p class="note">점선 = 전체 순매수일 비율. 막대를 누르면 오른쪽에 그 회사·요일의 날짜 목록이 나오고, 날짜를 누르면 그날 장 전 기사가 펼쳐집니다.</p>
<div class="legend" id="lgComp2"></div><div id="cRate"></div></div>
<div class="card"><h2>기사 시각 분포 (한국 시간)</h2><p class="note">점수에 쓴 기사(하루 최대 10건) 기준. 음영 = 장 운영 09:00~15:30. 막대(색 조각)를 누르면 그 시간대 기사 목록이 나옵니다. 장 운영 시간의 '장 전' 기사는 주말·휴일 기사가 다음 거래일 장 전으로 배정된 것입니다.</p>
<div class="legend"><span><i style="background:var(--s1)"></i>장 전</span><span><i style="background:var(--s2)"></i>장중</span></div><div id="cHour"></div></div>
</div>
<div class="card" id="artCard" role="dialog" aria-label="기사 목록"><div class="dhead"><h2 id="artTitle">기사 목록</h2><button class="x" id="artClose" type="button" aria-label="닫기">✕</button></div><p class="note">그래프에서 날짜·막대·점을 누르면 이 창에 나옵니다(✕ 또는 Esc로 닫기). 본문은 저장하지 않았고 제목·점수만 보여줍니다.</p><div class="selbar" id="selBar"></div><div id="tArt"></div></div>
<p class="note">데이터: 한국거래소 투자자별 거래실적(pykrx) · GDELT GKG 기사 목록 · KR-FinBert-SC, KOTE 점수. 기사 본문은 저장하지 않음.</p>
</div><div id="tip" role="tooltip"></div>
<script>
const D=/*DATA*/null;
const $=s=>document.querySelector(s), tip=$('#tip');
const S={comp:'삼성전자',range:'all',day:null,sel:null,f:'all',fc:'all',fw:'all',page:1,open:{}};
const COMPS=[...new Set(D.daily.map(d=>d.company))].sort((a,b)=>a==='삼성전자'?-1:b==='삼성전자'?1:0);
const CC=c=>css(c==='삼성전자'?'--s1':'--s2');
const WD=['월','화','수','목','금'];
const wday=d=>(new Date(d+'T00:00:00').getDay()+6)%7;
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS='http://www.w3.org/2000/svg';
function el(t,a={},p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function txt(p,x,y,s,a={}){const t=el('text',Object.assign({x,y},a),p);t.textContent=s;return t}
function fmt(v,d=2){return v==null||isNaN(v)?'–':(+v).toFixed(d)}
function showTip(ev,rows,head){tip.replaceChildren();const h=document.createElement('div');h.style.color='var(--ink2)';h.textContent=head;tip.appendChild(h);
 for(const [col,val,lab] of rows){const r=document.createElement('div');r.className='r';const s=document.createElement('s');s.style.background=col;const b=document.createElement('b');b.textContent=val;const l=document.createElement('span');l.style.color='var(--ink2)';l.textContent=lab;r.append(s,b,l);tip.appendChild(r)}
 tip.style.display='block';const w=tip.offsetWidth,h2=tip.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h2>innerHeight-8)y=ev.clientY-h2-14;tip.style.left=x+'px';tip.style.top=y+'px'}
function hideTip(){tip.style.display='none'}

function rows(){let r=D.daily.filter(d=>d.company===S.comp);if(S.range!=='all'){const last=r.length?r[r.length-1].date:null;const n={'3m':63,'6m':126}[S.range];r=r.slice(-n)}return r}

function filters(){const comps=[...new Set(D.daily.map(d=>d.company))].sort((a,b)=>a==='삼성전자'?-1:b==='삼성전자'?1:0);
 const mk=(box,items,key)=>{box.replaceChildren();for(const [v,l] of items){const b=document.createElement('button');b.type='button';b.textContent=l;b.setAttribute('aria-pressed',S[key]===v);b.onclick=()=>{S[key]=v;S.day=null;if(key==='comp')S.sel=null;render()};box.appendChild(b)}};
 mk($('#fComp'),comps.map(c=>[c,c]),'comp');mk($('#fRange'),[['all','전체 기간'],['6m','최근 6개월'],['3m','최근 3개월']],'range')}

function tiles(){const r=rows();const buy=r.filter(d=>d.buy===1).length;
 const a=D.model.perf.find(p=>p.model==='로지스틱 회귀');
 const T=[['거래일',`${r.length}일`,`${r.length?r[0].date:'–'} ~ ${r.length?r[r.length-1].date:'–'}`],
 ['순매수일',r.length?(100*buy/r.length).toFixed(0)+'%':'–',`${buy}일 / ${r.length}일`],
 ['장 전 뉴스 예측력 (AUC, 로지스틱 회귀)',a?fmt(a.auc,3):'–',a?'뒤 30% 평가 자료':'model_ab.py 실행 후 표시']];
 const box=$('#tiles');box.replaceChildren();for(const [k,v,n] of T){const d=document.createElement('div');d.className='tile';const a1=document.createElement('div');a1.className='k';a1.textContent=k;const a2=document.createElement('div');a2.className='v';a2.textContent=v;const a3=document.createElement('div');a3.className='n';a3.textContent=n;d.append(a1,a2,a3);box.appendChild(d)}}

function timeChart(box,r,key,kind){box.replaceChildren();const W=1100,H=230,L=44,R=12,T=10,B=26;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},box);
 if(!r.length){txt(svg,L,40,'데이터 없음');return}
 const vals=r.map(d=>d[key]).filter(v=>v!=null);let lo=Math.min(0,...vals),hi=Math.max(0,...vals);if(lo===hi){lo-=1;hi+=1}const pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const n=r.length,bw=(W-L-R)/n,x=i=>L+bw*(i+.5),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
 for(const t of [lo+pad,(lo+hi)/2,hi-pad]){el('line',{x1:L,x2:W-R,y1:y(t),y2:y(t),stroke:css('--line')},svg);txt(svg,L-6,y(t)+4,fmt(t,2),{'text-anchor':'end'})}
 el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:css('--axis'),'stroke-width':1},svg);
 const step=Math.max(1,Math.ceil(n/8));r.forEach((d,i)=>{if(i%step===0)txt(svg,x(i),H-8,d.date.slice(2),{'text-anchor':'middle'})});
 if(kind==='bar'){r.forEach((d,i)=>{if(d[key]==null)return;const v=d[key],y0=y(0),y1=y(v);const w=Math.max(1,bw-2);
   el('rect',{x:x(i)-w/2,y:Math.min(y0,y1),width:w,height:Math.max(1,Math.abs(y1-y0)),rx:Math.min(2,w/2),fill:v>0?css('--buy'):css('--sell'),opacity:1},svg)});
   const mk='ma20_'+key;let p='',on=false;r.forEach((d,i)=>{const v=d[mk];if(v==null){on=false;return}p+=(on?'L':'M')+x(i)+' '+y(v);on=true});
   if(p)el('path',{d:p,fill:'none',stroke:css('--ink'),'stroke-width':2,'stroke-linejoin':'round'},svg)}
 else{let p='',on=false;r.forEach((d,i)=>{const v=d[key];if(v==null){on=false;return}p+=(on?'L':'M')+x(i)+' '+y(v);on=true});
   el('path',{d:p,fill:'none',stroke:css('--s1'),'stroke-width':2,'stroke-linejoin':'round'},svg);
   r.forEach((d,i)=>{if(d[key]!=null&&n<=130)el('circle',{cx:x(i),cy:y(d[key]),r:S.day===d.date?5:2.5,fill:css('--s1'),stroke:css('--surface'),'stroke-width':1.5},svg)})}
 if(S.day){const i=r.findIndex(d=>d.date===S.day);if(i>=0)el('line',{x1:x(i),x2:x(i),y1:T,y2:H-B,stroke:css('--ink2'),'stroke-dasharray':'3 3'},svg)}
 const hair=el('line',{x1:0,x2:0,y1:T,y2:H-B,stroke:css('--muted'),visibility:'hidden'},svg);
 const hit=el('rect',{x:L,y:T,width:W-L-R,height:H-T-B,fill:'transparent',class:'hit'},svg);
 const idx=ev=>{const b=svg.getBoundingClientRect();const px=(ev.clientX-b.left)/b.width*W;return Math.max(0,Math.min(n-1,Math.floor((px-L)/bw)))};
 hit.addEventListener('pointermove',ev=>{const i=idx(ev),d=r[i];hair.setAttribute('x1',x(i));hair.setAttribute('x2',x(i));hair.setAttribute('visibility','visible');
  showTip(ev,[[css('--s1'),fmt(d.pre_fb_net,3),'장 전 금융 감성'],[d.buy?css('--buy'):css('--sell'),fmt(d.net_ratio,3),d.buy?'순매수 비율 (순매수일)':'순매수 비율 (순매도일)']],`${d.company} · ${d.date}`)});
 hit.addEventListener('pointerleave',()=>{hair.setAttribute('visibility','hidden');hideTip()});
 hit.addEventListener('click',ev=>{const d=r[idx(ev)];S.day=d.date;select({kind:'day',comp:d.company,date:d.date,w:null})})}

function hbars(box,items,series,opt={}){box.replaceChildren();if(!items.length){const p=document.createElement('p');p.className='empty';p.textContent=opt.empty||'데이터 없음';box.appendChild(p);return}
 const rowH=series.length*14+16,W=540,L=opt.L||150,R=50,H=items.length*rowH+24;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`},box);
 const all=items.flatMap(it=>series.map(s=>it[s.key])).filter(v=>v!=null);let lo=opt.lo??Math.min(0,...all),hi=opt.hi??Math.max(0,...all);if(lo===hi)hi=lo+1;
 const x=v=>L+(W-L-R)*(v-lo)/(hi-lo);el('line',{x1:x(Math.max(lo,0)),x2:x(Math.max(lo,0)),y1:4,y2:H-20,stroke:css('--axis')},svg);
 if(opt.ref!=null){el('line',{x1:x(opt.ref),x2:x(opt.ref),y1:4,y2:H-20,stroke:css('--muted'),'stroke-dasharray':'3 3'},svg);txt(svg,x(opt.ref),H-6,opt.refLabel||'',{'text-anchor':'middle'})}
 items.forEach((it,k)=>{const y0=8+k*rowH;txt(svg,L-8,y0+rowH/2,it.label,{'text-anchor':'end',fill:css('--ink2')});
  series.forEach((s,j)=>{const v=it[s.key];if(v==null)return;const a=x(Math.max(lo,Math.min(0,v))),b=x(v);const yy=y0+j*14;
   const r=el('rect',{x:Math.min(a,b),y:yy,width:Math.max(1,Math.abs(b-a)),height:12,rx:2,fill:s.color(it)},svg);
   txt(svg,Math.max(a,b)+4,yy+10,s.fmt(v),{fill:css('--ink2')});
   const h=el('rect',{x:L,y:yy-1,width:W-L-R,height:14,fill:'transparent'},svg);h.addEventListener('pointermove',ev=>showTip(ev,[[s.color(it),s.fmt(v),s.name]],it.label));h.addEventListener('pointerleave',hideTip)})});}

function emo(){const box=$('#cEmo');box.replaceChildren();legendComps($('#lgComp3'));
 const VARS=[['pre_fb_net','장 전 금융 감성','pre','fb','나쁜 보도','좋은 보도'],['pre_kote_긍정감정','장 전 긍정감정','pre','pos','기대 표현 거의 없음','기대 표현 많음'],
  ['pre_kote_부정감정','장 전 부정감정','pre','neg','불안 표현 거의 없음','불안 표현 많음'],['intra_fb_net','장중 금융 감성','intra','fb','나쁜 보도','좋은 보도'],
  ['intra_kote_긍정감정','장중 긍정감정','intra','pos','기대 표현 거의 없음','기대 표현 많음'],['intra_kote_부정감정','장중 부정감정','intra','neg','불안 표현 거의 없음','불안 표현 많음']].filter(v=>D.iqr&&D.iqr[v[0]]);
 if(!VARS.length){emptyP(box,'데이터 없음');return}
 const W=1100,L=130,R=30,rowH=62,H=VARS.length*rowH+8;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},box);
 VARS.forEach(([key,name,w,met,lowT,highT],k)=>{const q=D.iqr[key];const pts=D.daily.filter(d=>d[key]!=null);
  let mn=q.min,mx=q.max;const pad=(mx-mn)*.05;mn-=pad;mx+=pad;const x=v=>L+(W-L-R)*(v-mn)/(mx-mn);
  const y0=4+k*rowH,cy=y0+rowH/2-6,bh=22;
  if(k>0)el('line',{x1:0,x2:W,y1:y0,y2:y0,stroke:css('--line')},svg);
  txt(svg,L-14,cy+4,name,{'text-anchor':'end',fill:css('--ink'),'font-size':13,'font-weight':600});
  el('line',{x1:x(q.wlo),x2:x(q.whi),y1:cy,y2:cy,stroke:css('--ink2'),'stroke-width':1.4},svg);
  for(const v of [q.wlo,q.whi])el('line',{x1:x(v),x2:x(v),y1:cy-7,y2:cy+7,stroke:css('--ink2'),'stroke-width':1.4},svg);
  el('rect',{x:x(q.q1),y:cy-bh/2,width:Math.max(1,x(q.q3)-x(q.q1)),height:bh,rx:4,fill:'color-mix(in srgb, var(--s1) 18%, var(--surface))',stroke:css('--s1'),'stroke-width':1.2},svg);
  el('line',{x1:x(q.med),x2:x(q.med),y1:cy-bh/2,y2:cy+bh/2,stroke:css('--ink'),'stroke-width':2},svg);
  for(const [v,lab] of [[q.wlo,fmt(q.wlo,2)],[q.med,'중앙 '+fmt(q.med,2)],[q.whi,fmt(q.whi,2)]])txt(svg,x(v),cy+bh/2+14,lab,{'text-anchor':'middle'});
  const out=pts.filter(d=>d[key]<q.lo||d[key]>q.hi).sort((a,b)=>Math.abs(b[key]-q.med)-Math.abs(a[key]-q.med));
  const used=[];for(const d of out){const v=d[key];let yy=cy;const cx=x(v);let tries=0;
   while(used.some(([ux,uy])=>Math.abs(ux-cx)<9&&Math.abs(uy-yy)<9)&&tries<6){tries++;yy=cy+(tries%2?-1:1)*Math.ceil(tries/2)*9}used.push([cx,yy]);
   const side=v<q.lo?'낮음 ('+lowT+')':'높음 ('+highT+')';
   const c=el('circle',{cx,cy:yy,r:5.5,fill:CC(d.company),stroke:css('--surface'),'stroke-width':1.5,class:'hit'},svg);
   const A=D.articles.filter(a=>a.company===d.company&&a.date===d.date&&a.w===w).sort((a1,a2)=>v<q.lo?(a1[met]??9)-(a2[met]??9):(a2[met]??-9)-(a1[met]??-9));
   c.addEventListener('pointermove',ev=>articleTip(ev,`${d.company} · ${d.date} · ${name}`,[[CC(d.company),fmt(v,3),side],
     [d.buy?css('--buy'):css('--sell'),fmt(d.net_ratio,3),d.buy?'그날 개인 순매수 (순매수 비율)':'그날 개인 순매도 (순매수 비율)']],A,met));
   c.addEventListener('pointerleave',hideTip);
   c.addEventListener('click',()=>{hideTip();S.day=d.date;select({kind:'day',comp:d.company,date:d.date,w,met})})}
  txt(svg,W-R+4,cy+4,`${out.length}개`,{'text-anchor':'start'})})}

function clusterChart(){const box=$('#cCl'),tb=$('#tCl'),lg=$('#lgCl');box.replaceChildren();tb.replaceChildren();lg.replaceChildren();
 const P=D.daily.filter(d=>d.cl!=null&&d.pre_fb_net!=null&&d['pre_kote_부정감정']!=null);
 if(!P.length){emptyP(box,'python src/analysis/cluster.py 를 실행하면 표시됩니다.');return}
 const K=D.cluster.k;$('#clTitle').textContent=`k-평균 군집화 (k = ${K}, 장 전 뉴스 심리)`;
 const KC=c=>css(K===2?(c===1?'--k1':'--k3'):'--k'+c);
 const NAME=K===2?{1:'덜 좋은 보도·불안 표현이 많은 날',2:'좋은 보도·기대 표현이 많은 날'}:K===3?{1:'나쁜 보도·불안 표현이 많은 날',2:'평균에 가까운 날',3:'좋은 보도·기대 표현이 많은 날'}:{};
 const SM=D.cluster.summary;
 for(let c=1;c<=K;c++){const m=SM.find(x=>x.cl===c);const sp=document.createElement('span'),i=document.createElement('i');i.style.background=KC(c);i.style.borderRadius='99px';sp.append(i,`군집 ${c}${NAME[c]?' · '+NAME[c]:''}${m?` (${m.n}일)`:''}`);lg.appendChild(sp)}
 const W=1100,H=420,L=58,R=20,T=12,B=40;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img','aria-label':'k-평균 군집 산점도'},box);
 const xs=P.map(d=>d.pre_fb_net),ys=P.map(d=>d['pre_kote_부정감정']);
 const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys),px=(x1-x0)*.04,py=(y1-y0)*.05;
 const X=v=>L+(W-L-R)*(v-(x0-px))/((x1+px)-(x0-px)),Y=v=>H-B-(H-T-B)*(v-(y0-py))/((y1+py)-(y0-py));
 for(let i=0;i<=5;i++){const v=y0-py+((y1+py)-(y0-py))*i/5;el('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:css('--line')},svg);txt(svg,L-8,Y(v)+4,fmt(v,2),{'text-anchor':'end'})}
 for(let i=0;i<=6;i++){const v=x0-px+((x1+px)-(x0-px))*i/6;txt(svg,X(v),H-B+16,fmt(v,2),{'text-anchor':'middle'})}
 txt(svg,(L+W-R)/2,H-6,'장 전 금융 감성 (오른쪽일수록 좋은 보도)',{'text-anchor':'middle',fill:css('--ink2')});
 txt(svg,14,(T+H-B)/2,'장 전 부정감정 (위쪽일수록 불안 표현 많음)',{'text-anchor':'middle',fill:css('--ink2'),transform:`rotate(-90 14 ${(T+H-B)/2})`});
 for(const d of P){const c=el('circle',{cx:X(d.pre_fb_net),cy:Y(d['pre_kote_부정감정']),r:4.5,fill:KC(d.cl),'fill-opacity':.8,stroke:css('--surface'),'stroke-width':1,class:'hit'},svg);
  const A=D.articles.filter(a=>a.company===d.company&&a.date===d.date&&a.w==='pre').sort((a1,a2)=>(a1.fb??9)-(a2.fb??9));
  c.addEventListener('pointermove',ev=>articleTip(ev,`${d.company} · ${d.date} · 군집 ${d.cl}`,[[KC(d.cl),fmt(d.pre_fb_net,3),'장 전 금융 감성'],
    [KC(d.cl),fmt(d['pre_kote_긍정감정'],3),'장 전 긍정감정'],[KC(d.cl),fmt(d['pre_kote_부정감정'],3),'장 전 부정감정'],
    [d.buy?css('--buy'):css('--sell'),fmt(d.net_ratio,3),d.buy?'그날 개인 순매수 (순매수 비율)':'그날 개인 순매도 (순매수 비율)']],A,'fb'));
  c.addEventListener('pointerleave',hideTip);
  c.addEventListener('click',()=>{hideTip();S.day=d.date;select({kind:'day',comp:d.company,date:d.date,w:'pre',met:'fb'})})}
 for(const m of SM){const cx=X(m.fb),cy=Y(m.neg),g=el('g',{},svg);
  el('path',{d:`M${cx-7},${cy-7}L${cx+7},${cy+7}M${cx+7},${cy-7}L${cx-7},${cy+7}`,stroke:css('--surface'),'stroke-width':6,'stroke-linecap':'round'},g);
  el('path',{d:`M${cx-7},${cy-7}L${cx+7},${cy+7}M${cx+7},${cy-7}L${cx-7},${cy+7}`,stroke:KC(m.cl),'stroke-width':3,'stroke-linecap':'round'},g)}
 if(!SM.length)return;
 const t=document.createElement('table'),h=t.createTHead().insertRow();
 for(const s of ['군집','날 수','평균 장 전 금융 감성','평균 장 전 긍정감정','평균 장 전 부정감정','순매수일 비율']){const th=document.createElement('th');th.textContent=s;h.appendChild(th)}
 const b=t.createTBody();for(const m of SM){const r=b.insertRow();const c0=r.insertCell();const i=document.createElement('i');i.style.cssText=`display:inline-block;width:9px;height:9px;border-radius:99px;margin-right:6px;background:${KC(m.cl)}`;c0.append(i,`군집 ${m.cl}`);
  for(const [v,dg] of [[m.n,0],[m.fb,3],[m.pos,3],[m.neg,3]]){const td=r.insertCell();td.className='num';td.textContent=dg?fmt(v,dg):String(v)}
  const td=r.insertCell();td.className='num';td.textContent=`${(100*m.rate).toFixed(1)}% (${m.nbuy}/${m.n})`}
 t.style.marginTop='10px';tb.appendChild(t)}

function auc(){const P=D.model.perf.map(p=>({label:p.model,auc:p.auc}));
 hbars($('#cAuc'),P,[{key:'auc',name:'AUC',color:()=>css('--s1'),fmt:v=>fmt(v,3)}],{lo:0.3,hi:Math.max(0.8,...P.map(p=>p.auc)),ref:0.5,refLabel:'0.5 무작위',L:120,empty:'model_ab.py 를 실행하면 표시됩니다.'});
 $('#cDiff').replaceChildren();}

function select(sel){S.sel=sel;S.f='all';S.fc='all';S.fw='all';S.page=1;S.open={};render();$('#artCard').scrollTop=0}
const WN={pre:'장 전',intra:'장중'};
const MET={fb:'금융 감성',pos:'긍정감정',neg:'부정감정'};
function cell(r,v,cls){const td=r.insertCell();if(cls)td.className=cls;td.textContent=v;return td}
function link(td,a){const ln=document.createElement('a');ln.href=a.url;ln.target='_blank';ln.rel='noopener';ln.textContent=a.title;td.appendChild(ln)}
function segBtns(box,items,key){const g=document.createElement('div');g.className='seg';for(const [v,l] of items){const b=document.createElement('button');b.type='button';b.textContent=l;b.setAttribute('aria-pressed',S[key]===v);b.onclick=()=>{S[key]=v;S.page=1;render()};g.appendChild(b)}box.appendChild(g)}
function emptyP(box,t){const p=document.createElement('p');p.className='empty';p.textContent=t;box.appendChild(p)}
function artTable(box,A,met){const t=document.createElement('table'),h=t.createTHead().insertRow();
 for(const x of ['시각','시간대','제목',met?MET[met]:'금융 감성','대표 감정']){const th=document.createElement('th');th.textContent=x;h.appendChild(th)}
 const b=t.createTBody();for(const a of A){const r=b.insertRow();cell(r,a.ts.slice(5));const w=r.insertCell(),pl=document.createElement('span');pl.className='pill';pl.textContent=WN[a.w]||a.w;w.appendChild(pl);
  link(r.insertCell(),a);cell(r,fmt(a[met||'fb'],2),'num');cell(r,a.top)}box.appendChild(t)}

function arts(){const box=$('#tArt'),bar=$('#selBar');box.replaceChildren();bar.replaceChildren();const sel=S.sel;
 $('#artCard').classList.toggle('open',!!sel);document.body.classList.toggle('dopen',!!sel);
 if(!sel){$('#artTitle').textContent='기사 목록';emptyP(box,'그래프에서 날짜·막대·점을 누르면 여기에 나옵니다.');return}
 const clr=document.createElement('button');clr.type='button';clr.className='ghost';clr.textContent='지우기';clr.onclick=()=>{S.sel=null;S.day=null;render()};
 if(sel.kind==='day'){const d=D.daily.find(x=>x.company===sel.comp&&x.date===sel.date);
  $('#artTitle').textContent=`${sel.comp} · ${sel.date}${sel.w?' · '+WN[sel.w]+' 기사':''} · ${d?(d.buy?'순매수일':'순매도일')+' (순매수 비율 '+fmt(d.net_ratio,3)+')':''}`;bar.appendChild(clr);
  let A=D.articles.filter(a=>a.company===sel.comp&&a.date===sel.date&&(!sel.w||a.w===sel.w));
  if(sel.met)A.sort((x,y)=>(y[sel.met]??-9)-(x[sel.met]??-9));else A.sort((x,y)=>x.ts<y.ts?-1:1);
  if(!A.length){emptyP(box,'이 날짜에 배정된 기사가 없습니다.');return}artTable(box,A,sel.met);return}
 if(sel.kind==='dates'){let R=D.daily.filter(d=>(!sel.comp||d.company===sel.comp)&&(sel.wd==null||wday(d.date)===sel.wd));
  const nb=R.filter(d=>d.buy===1).length;
  $('#artTitle').textContent=`${sel.comp||'두 회사'}${sel.wd!=null?' · '+WD[sel.wd]+'요일':' · 전체 날짜'} · 순매수 ${nb}일 / 전체 ${R.length}일 (${R.length?(100*nb/R.length).toFixed(1):'–'}%)`;
  segBtns(bar,[['all','전체'],['buy','순매수일만'],['sell','순매도일만']],'f');bar.appendChild(clr);
  if(S.f!=='all')R=R.filter(d=>d.buy===(S.f==='buy'?1:0));R=[...R].sort((x,y)=>x.date<y.date?1:-1);
  if(!R.length){emptyP(box,'해당 날짜가 없습니다.');return}
  const t=document.createElement('table'),h=t.createTHead().insertRow();for(const x of ['날짜','회사','개인','순매수 비율','장 전 금융 감성','장 전 기사 수']){const th=document.createElement('th');th.textContent=x;h.appendChild(th)}
  const b=t.createTBody();const shown=R.slice(0,S.page*50);
  for(const d of shown){const key=d.company+d.date,A=D.articles.filter(a=>a.company===d.company&&a.date===d.date&&a.w==='pre').sort((x,y)=>x.ts<y.ts?-1:1);
   const r=b.insertRow();r.className='click';r.title='누르면 그날 장 전 기사';cell(r,(S.open[key]?'▾ ':'▸ ')+d.date);cell(r,d.company);
   const pc=r.insertCell(),pl=document.createElement('span');pl.className='pill';pl.textContent=d.buy?'순매수':'순매도';pl.style.color=d.buy?css('--buy'):css('--sell');pc.appendChild(pl);
   cell(r,fmt(d.net_ratio,3),'num');cell(r,fmt(d.pre_fb_net,3),'num');cell(r,String(A.length),'num');
   r.onclick=()=>{S.open[key]=!S.open[key];render()};
   if(S.open[key]){if(!A.length){const sr=b.insertRow();sr.className='sub';const td=sr.insertCell();td.colSpan=6;td.textContent='장 전 기사 없음'}
    for(const a of A){const sr=b.insertRow();sr.className='sub';cell(sr,'  '+a.ts.slice(5));const td=sr.insertCell();td.colSpan=3;link(td,a);cell(sr,fmt(a.fb,2),'num');cell(sr,a.top)}}}
  box.appendChild(t);more(box,R.length);return}
 if(sel.kind==='hour'){let A=D.articles.filter(a=>a.hour===sel.hour);
  if(sel.w&&S.fw==='all'&&!sel.applied){S.fw=sel.w;sel.applied=true}
  segBtns(bar,[['all','두 회사'],...COMPS.map(c=>[c,c])],'fc');segBtns(bar,[['all','장 전 + 장중'],['pre','장 전'],['intra','장중']],'fw');bar.appendChild(clr);
  if(S.fc!=='all')A=A.filter(a=>a.company===S.fc);if(S.fw!=='all')A=A.filter(a=>a.w===S.fw);
  A=[...A].sort((x,y)=>x.ts<y.ts?1:-1);$('#artTitle').textContent=`${sel.hour}시대 기사 (한국 시간, 최신순) · ${A.length}건`;
  if(!A.length){emptyP(box,'해당 기사가 없습니다.');return}
  const t=document.createElement('table'),h=t.createTHead().insertRow();for(const x of ['발행 시각','회사','배정된 거래일','시간대','제목','금융 감성']){const th=document.createElement('th');th.textContent=x;h.appendChild(th)}
  const b=t.createTBody();for(const a of A.slice(0,S.page*50)){const r=b.insertRow();cell(r,a.ts);cell(r,a.company);cell(r,a.date);
   const w=r.insertCell(),pl=document.createElement('span');pl.className='pill';pl.textContent=WN[a.w];w.appendChild(pl);link(r.insertCell(),a);cell(r,fmt(a.fb,2),'num')}
  box.appendChild(t);more(box,A.length)}}
function more(box,n){if(n<=S.page*50)return;const b=document.createElement('button');b.type='button';b.className='ghost';b.style.marginTop='8px';
 b.textContent=`더 보기 (${S.page*50} / ${n})`;b.onclick=()=>{S.page++;render()};box.appendChild(b)}

function legendComps(box){box.replaceChildren();for(const c of COMPS){const sp=document.createElement('span'),i=document.createElement('i');i.style.background=CC(c);sp.append(i,c);box.appendChild(sp)}}
function rangeDates(){const all=[...new Set(D.daily.map(d=>d.date))].sort();if(S.range==='all')return all;return all.slice(-{'3m':63,'6m':126}[S.range])}

function trend(){const box=$('#cTrend');box.replaceChildren();legendComps($('#lgComp'));
 const dates=rangeDates(),first=dates[0];const VARS=[['fb_net','금융 감성','fb'],['kote_긍정감정','긍정감정','pos'],['kote_부정감정','부정감정','neg']];
 for(const [v,vn,met] of VARS)for(const w of ['pre','intra']){const key=w+'_'+v;if(!(('ma_'+key) in (D.daily[0]||{})))continue;
  const wrap=document.createElement('div'),h=document.createElement('h3');h.textContent=`${WN[w]} ${vn}`;wrap.appendChild(h);box.appendChild(wrap);
  miniLine(wrap,key,w,met,dates,first)}}
function miniLine(box,key,w,met,dates,first){const W=540,H=150,L=40,R=8,T=8,B=20;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},box);
 const di=new Map(dates.map((d,i)=>[d,i])),n=dates.length;const ser={};
 for(const c of COMPS)ser[c]=D.daily.filter(d=>d.company===c&&d.date>=first);
 const vals=Object.values(ser).flat().map(d=>d['ma_'+key]).filter(v=>v!=null);if(!vals.length){txt(svg,L,40,'데이터 없음');return}
 let lo=Math.min(...vals),hi=Math.max(...vals);if(lo===hi){lo-=.1;hi+=.1}const pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const x=i=>L+(W-L-R)*(n<=1?.5:i/(n-1)),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
 for(const t of [lo+pad,(lo+hi)/2,hi-pad]){el('line',{x1:L,x2:W-R,y1:y(t),y2:y(t),stroke:css('--line')},svg);txt(svg,L-5,y(t)+4,fmt(t,2),{'text-anchor':'end'})}
 const step=Math.max(1,Math.ceil(n/5));dates.forEach((d,i)=>{if(i%step===0)txt(svg,x(i),H-5,d.slice(2,7),{'text-anchor':'middle'})});
 for(const c of COMPS){let p='',on=false;for(const d of ser[c]){const v=d['ma_'+key],i=di.get(d.date);if(v==null||i==null){on=false;continue}p+=(on?'L':'M')+x(i).toFixed(1)+' '+y(v).toFixed(1);on=true}
  el('path',{d:p,fill:'none',stroke:CC(c),'stroke-width':1.6,'stroke-linejoin':'round'},svg)}
 const hair=el('line',{x1:0,x2:0,y1:T,y2:H-B,stroke:css('--muted'),visibility:'hidden'},svg);
 const dot=el('circle',{r:4,fill:'none','stroke-width':2,visibility:'hidden'},svg);
 const hit=el('rect',{x:L,y:T,width:W-L-R,height:H-T-B,fill:'transparent',class:'hit'},svg);
 const pick=ev=>{const b=svg.getBoundingClientRect();const px=(ev.clientX-b.left)/b.width*W,py=(ev.clientY-b.top)/b.height*H;
  const i=Math.max(0,Math.min(n-1,Math.round((px-L)/(W-L-R)*(n-1))));const date=dates[i];let best=null;
  for(const c of COMPS){const d=ser[c].find(z=>z.date===date);if(!d||d['ma_'+key]==null)continue;const dist=Math.abs(y(d['ma_'+key])-py);if(!best||dist<best.dist)best={c,d,dist}}
  return best?{i,date,...best}:null};
 hit.addEventListener('pointermove',ev=>{const p=pick(ev);if(!p){hideTip();return}hair.setAttribute('x1',x(p.i));hair.setAttribute('x2',x(p.i));hair.setAttribute('visibility','visible');
  dot.setAttribute('cx',x(p.i));dot.setAttribute('cy',y(p.d['ma_'+key]));dot.setAttribute('stroke',CC(p.c));dot.setAttribute('visibility','visible');
  const A=D.articles.filter(a=>a.company===p.c&&a.date===p.date&&a.w===w);const day=p.d[key];const lowSide=day!=null&&day<p.d['ma_'+key];
  A.sort((a1,a2)=>lowSide?(a1[met]??9)-(a2[met]??9):(a2[met]??-9)-(a1[met]??-9));
  articleTip(ev,`${p.c} · ${p.date} · ${WN[w]}`,[[CC(p.c),fmt(p.d['ma_'+key],3),'5일 평균'],[CC(p.c),day==null?'–':fmt(day,3),'그날 값']],A,met)});
 hit.addEventListener('pointerleave',()=>{hair.setAttribute('visibility','hidden');dot.setAttribute('visibility','hidden');hideTip()});
 hit.addEventListener('click',ev=>{const p=pick(ev);if(p){hideTip();S.day=p.date;select({kind:'day',comp:p.c,date:p.date,w,met})}})}
function articleTip(ev,head,rows,A,met){showTip(ev,rows,head);const k=5;
 if(!A.length){const t=document.createElement('div');t.className='t';t.textContent='이 시간대 기사 없음';tip.appendChild(t)}
 for(const a of A.slice(0,k)){const t=document.createElement('div');t.className='t';const e=document.createElement('em');e.textContent=fmt(a[met],2);t.append(e,a.title);tip.appendChild(t)}
 if(A.length>k){const t=document.createElement('div');t.className='t';t.textContent=`외 ${A.length-k}건 · 누르면 전체`;tip.appendChild(t)}
 const w=tip.offsetWidth,h2=tip.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h2>innerHeight-8)y=Math.max(8,ev.clientY-h2-14);tip.style.left=x+'px';tip.style.top=y+'px'}

function rate(){const box=$('#cRate');box.replaceChildren();legendComps($('#lgComp2'));const dates=new Set(rangeDates());const R=D.daily.filter(d=>dates.has(d.date));
 if(!R.length){emptyP(box,'데이터 없음');return}const all=R.filter(d=>d.buy===1).length/R.length;
 const groups=[{label:'회사별',wd:null},...WD.map((w,i)=>({label:w,wd:i}))];
 const W=540,H=230,L=34,Rm=6,T=10,B=28,gw=(W-L-Rm)/groups.length,bw=Math.min(22,gw/2-4);const svg=el('svg',{viewBox:`0 0 ${W} ${H}`},box);
 const y=v=>T+(H-T-B)*(1-v/100);for(const t of [0,25,50,75,100]){el('line',{x1:L,x2:W-Rm,y1:y(t),y2:y(t),stroke:css('--line')},svg);txt(svg,L-5,y(t)+4,t+'%',{'text-anchor':'end'})}
 groups.forEach((g,k)=>{const cx=L+gw*(k+.5);txt(svg,cx,H-9,g.label,{'text-anchor':'middle',fill:css('--ink2')});if(k===0)el('line',{x1:L+gw,x2:L+gw,y1:T,y2:H-B,stroke:css('--axis'),'stroke-dasharray':'2 3'},svg);
  COMPS.forEach((c,j)=>{const S2=R.filter(d=>d.company===c&&(g.wd==null||wday(d.date)===g.wd));if(!S2.length)return;const nb=S2.filter(d=>d.buy===1).length,v=100*nb/S2.length;
   const xx=cx+(j-COMPS.length/2)*(bw+3)+1.5;const rc=el('rect',{x:xx,y:y(v),width:bw,height:Math.max(1,y(0)-y(v)),rx:3,fill:CC(c),class:'hit'},svg);
   const hb=el('rect',{x:xx-2,y:T,width:bw+4,height:H-T-B,fill:'transparent',class:'hit'},svg);
   const lab=`${c} ${g.wd==null?'전체':WD[g.wd]+'요일'}: 순매수 ${nb}일 / 전체 ${S2.length}일`;
   for(const e of [rc,hb]){e.addEventListener('pointermove',ev=>showTip(ev,[[CC(c),v.toFixed(1)+'%',lab]],'누르면 날짜 목록'));e.addEventListener('pointerleave',hideTip);
    e.addEventListener('click',()=>{hideTip();select({kind:'dates',comp:c,wd:g.wd})})}})});
 el('line',{x1:L,x2:W-Rm,y1:y(100*all),y2:y(100*all),stroke:css('--muted'),'stroke-dasharray':'4 3'},svg);
 const lg=$('#lgComp2'),sp=document.createElement('span');sp.textContent=`┄ 전체 ${(100*all).toFixed(1)}%`;lg.appendChild(sp)}

function hours(){const box=$('#cHour');box.replaceChildren();const A=D.articles.filter(a=>a.hour!=null);if(!A.length){emptyP(box,'기사 자료 없음');return}
 const cnt={pre:Array(24).fill(0),intra:Array(24).fill(0)};for(const a of A)if(cnt[a.w])cnt[a.w][a.hour]++;
 const tot=cnt.pre.map((v,i)=>v+cnt.intra[i]),mx=Math.max(...tot,1);
 const W=540,H=230,L=40,R=6,T=10,B=24,bw=(W-L-R)/24,y=v=>T+(H-T-B)*(1-v/mx);const svg=el('svg',{viewBox:`0 0 ${W} ${H}`},box);
 el('rect',{x:L+bw*9,y:T,width:bw*6.5,height:H-T-B,fill:css('--mid')},svg);
 for(const t of [0,mx/2,mx]){el('line',{x1:L,x2:W-R,y1:y(t),y2:y(t),stroke:css('--line')},svg);txt(svg,L-5,y(t)+4,Math.round(t),{'text-anchor':'end'})}
 for(let h=0;h<24;h++){if(h%3===0)txt(svg,L+bw*(h+.5),H-7,h,{'text-anchor':'middle'});let base=0;
  for(const [w,col] of [['pre','--s1'],['intra','--s2']]){const v=cnt[w][h];if(!v)continue;const r=el('rect',{x:L+bw*h+1,y:y(base+v),width:bw-2,height:Math.max(1,y(base)-y(base+v)),fill:css(col),class:'hit'},svg);base+=v;
   r.addEventListener('pointermove',ev=>showTip(ev,[[css('--s1'),String(cnt.pre[h]),'장 전'],[css('--s2'),String(cnt.intra[h]),'장중']],`${h}시대 · ${WN[w]} 조각을 누르면 목록`));
   r.addEventListener('pointerleave',hideTip);r.addEventListener('click',()=>{hideTip();select({kind:'hour',hour:h,w})})}}
 txt(svg,W-R,H-7,'시',{'text-anchor':'end'})}

function test(){const box=$('#tTest');box.replaceChildren();const R=D.model.test;if(!R.length)return;
 const t=document.createElement('table'),h=t.createTHead().insertRow();const K=['정확도','정밀도','재현율','F1','AUC','학습 정확도'];
 for(const s of ['모형 (평가 자료)',...K.map(k=>k==='정확도'?'평가 정확도':k)]){const th=document.createElement('th');th.textContent=s;h.appendChild(th)}
 const b=t.createTBody();for(const x of R){const r=b.insertRow();r.insertCell().textContent=x['모형'];for(const k of K){const td=r.insertCell();td.className='num';td.textContent=x[k]==null?'–':fmt(x[k],3)}}
 box.appendChild(t);
 const U=D.model.tune;if(!U.length)return;
 const t2=document.createElement('table'),h2=t2.createTHead().insertRow();
 for(const s of ['모형','고른 초매개변수','교차검증 정확도']){const th=document.createElement('th');th.textContent=s;h2.appendChild(th)}
 const b2=t2.createTBody();for(const x of U){const r=b2.insertRow();r.insertCell().textContent=x['모형'];r.insertCell().textContent=x['값'];const td=r.insertCell();td.className='num';td.textContent=fmt(x.cv,3)}
 t2.style.marginTop='12px';box.appendChild(t2);
}

function cm(){const box=$('#cCM');box.replaceChildren();const R=D.model.test;if(!R.length){emptyP(box,'model_ab.py 를 실행하면 표시됩니다.');return}
 const mx=Math.max(...R.flatMap(x=>[x.TN,x.TP]).filter(v=>v!=null),1);
 for(const x of R){const w=document.createElement('div');w.className='cm';const h=document.createElement('h3');h.textContent=x['모형'];w.appendChild(h);
  const t=document.createElement('table'),hr=t.createTHead().insertRow();for(const s2 of ['','예측 순매도','예측 순매수']){const th=document.createElement('th');th.textContent=s2;hr.appendChild(th)}
  const b=t.createTBody();
  for(const [lab,a,bv,good] of [['실제 순매도',x.TN,x.FP,0],['실제 순매수',x.FN,x.TP,1]]){const r=b.insertRow();const th=document.createElement('th');th.textContent=lab;r.appendChild(th);
   [a,bv].forEach((v,k)=>{const td=r.insertCell();td.className='c';td.textContent=v==null?'–':String(Math.round(v));
    const right=(k===good);const al=v==null?0:Math.min(1,v/mx);
    td.style.background=right?`color-mix(in srgb, var(--s1) ${Math.round(15+al*55)}%, transparent)`:`color-mix(in srgb, var(--sell) ${Math.round(6+al*25)}%, transparent)`})}
  w.appendChild(t);const n=(x.TN??0)+(x.FP??0)+(x.FN??0)+(x.TP??0);const acc=document.createElement('div');acc.className='acc';
  acc.textContent=`맞힌 날 ${(x.TN??0)+(x.TP??0)} / ${n}일 · 순매수로 예측 ${(x.FP??0)+(x.TP??0)}일`;w.appendChild(acc);box.appendChild(w)}}

function render(){filters();tiles();const r=rows();timeChart($('#cSent'),r,'pre_fb_net','line');timeChart($('#cNet'),r,'net_ratio','bar');emo();clusterChart();auc();test();cm();trend();rate();hours();arts()}
const closeArt=()=>{S.sel=null;S.day=null;render()};$('#artClose').onclick=closeArt;
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&S.sel)closeArt()});
$('#built').textContent=`업데이트 ${D.meta.built}${D.meta.watch?' · 5분마다 자동 새로고침':''}`;
$('#theme').onclick=()=>{const r=document.documentElement,cur=r.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');r.dataset.theme=cur==='dark'?'light':'dark';render()};
render();
</script></body></html>"""


if __name__ == "__main__":
    if "--watch" in sys.argv:
        print(f"{WATCH_SEC // 60}분마다 대시보드를 다시 만듭니다. 끄려면 Ctrl+C")
        while True:
            try:
                build()
            except SystemExit as e:
                print(e)
            time.sleep(WATCH_SEC)
    else:
        build()
