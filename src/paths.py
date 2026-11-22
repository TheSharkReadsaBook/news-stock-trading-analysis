"""
paths.py
프로젝트 폴더 위치를 한곳에서 정한다. 다른 코드는 여기 이름만 가져다 쓴다.

capstone/
├─ src/              코드 (이 파일이 있는 곳)
├─ data/raw/         받은 그대로 (bq-results-*.json, investor_raw.csv)
├─ data/processed/   가공본 (news_scores.csv, y_individual.csv, prices.csv, panel.csv, 로그)
└─ results/          모델 결과, dashboard.html

코드를 어느 폴더에서 실행하든 같은 위치를 쓴다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

for _d in (RAW, PROC, RES):
    _d.mkdir(parents=True, exist_ok=True)
