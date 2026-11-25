"""
check_time.py
발행 시각(pubts)이 한국 시간인지 세계 표준시(UTC)인지 다시 확인하고, KOTE 감정 4개의 상관을 계산한다. (확인용, 결과 파일 없음)

왜
  예전 build_panel.py 의 시간대 점검은 발행 시각이 00:00:00 인 값(날짜만 있는 값)까지 섞어서 비교했다 (지금은 수정됨).
  날짜만 있는 값은 어느 시간대로 읽어도 시각이 맞지 않으므로, 이 값을 빼고 '시각이 실제로 적힌 기사'만으로 다시 본다.

보는 것
  1) 발행 시각을 한국 시간 / UTC 로 읽었을 때
     - 발행이 GDELT 발견보다 15분 넘게 늦은 기사 비율 (말이 안 되는 경우)
     - 발행 -> 발견까지 걸린 시간 (중앙값, 10%, 90%)
     GDELT는 보통 몇 분~몇 시간 안에 기사를 발견하므로, 걸린 시간이 짧고 '말이 안 되는 경우'가 0에 가까운 쪽이 맞다.
  2) 직접 확인용 기사 10건: 기사 주소와 두 방식으로 읽은 시각. 기사 페이지에 찍힌 시각과 비교하면 확정할 수 있다.
  3) KOTE 감정 4개(기대감, 안심/신뢰, 불안/걱정, 공포/무서움)의 기사 단위 상관 (감정 묶음 근거)

실행
  python src/features/check_time.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CRAWL
from build_panel import parse_ts, repair_csv

f = CRAWL / "news_scores.csv"
if not f.exists():
    sys.exit("data/crawl/news_scores.csv 가 없습니다.")
repair_csv(f)
news = pd.read_csv(f, dtype={"date_raw": str, "pub_time": str}, on_bad_lines="skip")
if "pub_time" not in news.columns:
    sys.exit("news_scores.csv 에 pub_time 칸이 없습니다.")

seen = parse_ts(news["date_raw"], "UTC")                    # GDELT 발견 시각 (UTC -> 한국 시간)
raw = news["pub_time"].astype(str).str.strip()
tz_marked = raw.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)   # 시간대가 적힌 값은 헷갈릴 일이 없으므로 제외
wall = parse_ts(news["pub_time"], "UTC").dt.tz_convert("UTC").dt.tz_localize(None)   # 적힌 숫자 그대로의 시각
wall = wall.mask(tz_marked)
kst = wall.dt.tz_localize("Asia/Seoul")                                       # 발행 시각을 한국 시간으로 읽음
utc = wall.dt.tz_localize("UTC").dt.tz_convert("Asia/Seoul")                  # 발행 시각을 UTC 로 읽음
if tz_marked.any():
    print(f"[참고] 시간대가 적혀 있는 발행 시각 {tz_marked.sum():,}건은 비교에서 뺌")

has_pub = kst.notna() & seen.notna()
midnight = has_pub & (kst.dt.hour == 0) & (kst.dt.minute == 0) & (kst.dt.second == 0)
real = has_pub & ~midnight
print(f"기사 {len(news):,}건 | 발행 시각 있음 {has_pub.sum():,}건 = 시각까지 적힘 {real.sum():,}건 + 00:00:00(날짜만) {midnight.sum():,}건")
if real.sum() == 0:
    sys.exit("시각까지 적힌 발행 시각이 없습니다.")

print("\n=== 1) 시각까지 적힌 기사만으로 비교 ===")
rows = []
for name, p in [("한국 시간으로 읽음", kst), ("UTC로 읽음", utc)]:
    lag = (seen[real] - p[real]).dt.total_seconds() / 3600
    rows.append({"읽는 방식": name,
                 "발행이 발견보다 늦음(말 안 됨)": f"{(lag < -0.25).mean():.1%}",
                 "발견까지 걸린 시간 중앙값(시간)": round(lag.median(), 2),
                 "10%(시간)": round(lag.quantile(0.1), 2),
                 "90%(시간)": round(lag.quantile(0.9), 2)})
print(pd.DataFrame(rows).to_string(index=False))
print("  -> '말 안 됨'이 0%에 가깝고 걸린 시간이 짧은(0~몇 시간) 쪽이 맞는 시간대")

print("\n=== 2) 직접 확인용 기사 10건 (기사 페이지에 찍힌 시각과 비교) ===")
s = news[real].sample(min(10, int(real.sum())), random_state=0).index
show = pd.DataFrame({"url": news.loc[s, "url"],
                     "한국 시간으로 읽으면": kst[s].dt.strftime("%m-%d %H:%M"),
                     "UTC로 읽으면(한국 시간)": utc[s].dt.strftime("%m-%d %H:%M"),
                     "GDELT 발견(한국 시간)": seen[s].dt.strftime("%m-%d %H:%M")})
with pd.option_context("display.max_colwidth", 80, "display.width", 200):
    print(show.to_string(index=False))

print("\n=== 3) KOTE 감정 4개 상관 (기사 단위) ===")
cols = [c for c in ["kote_기대감", "kote_안심/신뢰", "kote_불안/걱정", "kote_공포/무서움"] if c in news.columns]
if len(cols) == 4:
    c = news[cols].apply(pd.to_numeric, errors="coerce").corr()
    c.index = c.columns = [x.replace("kote_", "") for x in cols]
    print(c.round(2).to_string())
    print(f"  기대감-안심/신뢰 {c.iloc[0, 1]:.2f}, 불안/걱정-공포/무서움 {c.iloc[2, 3]:.2f}")
else:
    print(f"  감정 칸이 부족합니다: {cols}")
