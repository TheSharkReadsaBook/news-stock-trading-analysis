"""
paths.py
프로젝트 폴더 위치를 한곳에서 정한다. 다른 코드는 여기 이름만 가져다 쓴다.

capstone/
├─ src/              코드 (이 파일이 있는 곳)
│   ├─ collect/      ① 수집: embed_news, news_body_stats, fetch_krx, count_plan
│   ├─ features/     ② 분석표 만들기: build_panel
│   ├─ analysis/     ③ 분석: model_ab, robust_checks, explain_pos
│   └─ dashboard/    ④ 대시보드: make_dashboard
├─ data/raw/         받은 그대로 (bq-results-*.json, krx_investor_trading.csv, krx_prices.csv)
├─ data/crawl/       기사 크롤링 결과 (news_scores.csv, news_kfdeberta.csv, news_log.csv, terms_decisions.csv)
├─ data/processed/   분석용으로 만든 표 (panel.csv, panel_columns.csv, news_assigned.csv)
└─ results/          모델 결과, dashboard.html

코드를 어느 폴더에서 실행하든 같은 위치를 쓴다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CRAWL = ROOT / "data" / "crawl"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

for _d in (RAW, CRAWL, PROC, RES):
    _d.mkdir(parents=True, exist_ok=True)

# 예전에 data/processed 에 저장된 크롤링 파일은 data/crawl 로 자동으로 옮긴다 (이어하기가 끊기지 않게)
for _name in ("news_scores.csv", "news_kfdeberta.csv", "news_log.csv", "terms_decisions.csv", "news_stats.csv",
              "news_scores.csv.bak", "news_kfdeberta.csv.bak", "news_log.csv.bak"):
    _old, _new = PROC / _name, CRAWL / _name
    if _old.exists() and not _new.exists():
        _old.replace(_new)
        print(f"[알림] {_name} 를 data/processed -> data/crawl 로 옮겼습니다.")
