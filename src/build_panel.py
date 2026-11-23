"""
build_panel.py
기사 점수(news_scores.csv) + 개인 매매(y_individual.csv) + 주가(prices.csv)를
'회사 x 거래일' 한 줄로 합친다.

  모델 A용 장 전 뉴스  : (전 거래일 15:30, 당일 09:00]   예) 월요일 = 금 15:30 ~ 월 09:00
  모델 B용 장중 뉴스   : [당일 09:00, 15:30]  단, 제목이 시황 기사(특징주, 급락, 순매수 …)인 것은 뺀다
  y                   : 당일 개인순매수 > 0 이면 1 (샀다), 아니면 0 (팔았다)
  통제변수            : 전일 수익률, 전일 코스피 수익률, 전일 개인 매수 여부, 전일 net_ratio, 회사, 요일

준비 (모두 data/processed 폴더에)
  news_scores.csv   <- embed_news.py
  y_individual.csv  <- fetch_individual.py
  prices.csv        <- fetch_prices.py

실행
  python src/build_panel.py

결과
  data/processed/panel.csv          : 분석용 표 (회사 x 거래일)
  data/processed/news_assigned.csv  : 기사마다 어느 거래일·어느 시간대(장전/장중/장중-시황제외)에 배정됐는지 (확인용)
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from paths import PROC
OUT = PROC
OPEN, CLOSE = "09:00", "15:30"

# 사용할 KOTE 감정 (미정 -> 일단 투자 심리와 가까운 4개. 바꾸려면 여기만 수정)
KOTE_USE = ["불안/걱정", "공포/무서움", "기대감", "안심/신뢰"]
# 감정 변수 쓰는 방식
#   "group": 서로 많이 겹치는 감정을 묶어 2개로 (기대감-안심 상관 0.94, 불안-공포 0.87 이라 따로 넣으면 계수가 불안정)
#   "each" : KOTE_USE 4개를 따로
KOTE_MODE = "group"
KOTE_GROUPS = {"긍정감정": ["기대감", "안심/신뢰"],
               "부정감정": ["불안/걱정", "공포/무서움"]}

# 장중 시황 기사(매매·주가 움직임을 보도한 기사) 제목 표현 -> 모델 B 장중 뉴스에서 제외
MARKET_REPORT = r"특징주|급등|급락|강세|약세|상승세|하락세|상승 마감|하락 마감|장중|마감|순매수|순매도|주가|시총|신고가|신저가|[0-9.]+%\s*(?:↑|↓|상승|하락|올라|내려)"

# 뉴스 없는 날 처리: "zero" = 감성 0 + has_news 표시 / "drop" = 그날 제외 (미정)
#NO_NEWS = "zero"
NO_NEWS = "drop"


# ---------------------------------------------------------------- CSV 칸 맞추기 (embed_news.py 와 같은 함수)
def repair_csv(path):
    """중간에 칸(title_gdelt)이 새로 생겨 줄마다 칸 수가 달라진 CSV를 고친다. 원본은 .bak 으로 남김."""
    import csv
    if not path.exists():
        return
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    head = rows[0]
    if all(len(r) == len(head) for r in rows[1:]):
        return
    new_head = head
    if "title_gdelt" not in head and any(len(r) == len(head) + 1 for r in rows[1:]):
        new_head = head[:6] + ["title_gdelt"] + head[6:]       # 새 줄들은 6번째(상태) 다음에 title_gdelt 가 있음
    fixed, bad = [new_head], 0
    for r in rows[1:]:
        if len(r) == len(new_head):
            fixed.append(r)
        elif new_head is not head and len(r) == len(head):
            fixed.append(r[:6] + [""] + r[6:])
        elif len(r) < len(new_head):
            fixed.append(r + [""] * (len(new_head) - len(r)))
        else:
            bad += 1
    path.replace(path.with_suffix(path.suffix + ".bak"))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(fixed)
    print(f"[고침] {path.name}: 칸 수가 다른 줄을 맞췄습니다 (원본: {path.name}.bak){f', 못 고친 줄 {bad}개 제외' if bad else ''}")



# ---------------------------------------------------------------- 시각 정리
def parse_ts(series, tz_naive):
    """pubts / DATE 를 한국 시간으로. 숫자 14자리(시간대 없음)는 tz_naive 로 간주."""
    s = series.astype(str).str.strip()
    # 숫자가 실수로 저장된 경우 (20261120123000.0) -> 14자리로
    s = s.str.replace(r"^(\d{14})\.0+$", r"\1", regex=True)
    # 예전 실행에서 pandas가 14자리 숫자를 '1970-01-01 기준 마이크로초'로 잘못 읽어 저장한 값 복원
    # 예) 1970-08-23 12:05:19.234500 -> 20261119234500
    bad = s.str.startswith("1970-")
    if bad.any():
        us = (pd.to_datetime(s[bad], errors="coerce") - pd.Timestamp("1970-01-01")) // pd.Timedelta(microseconds=1)
        s[bad] = us.astype("Int64").astype(str)
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns, Asia/Seoul]")
    digits = s.str.fullmatch(r"\d{14}")
    if digits.any():
        t = pd.to_datetime(s[digits], format="%Y%m%d%H%M%S", errors="coerce")
        out[digits] = t.dt.tz_localize(tz_naive).dt.tz_convert("Asia/Seoul")
    other = ~digits & s.ne("") & s.ne("nan") & s.ne("None")
    if other.any():
        t = pd.to_datetime(s[other], errors="coerce", utc=True)
        out[other] = t.dt.tz_convert("Asia/Seoul")
    return out


def choose_pubts_tz(pub, seen):
    """pubts 시간대를 모르므로: 게재 시각이 GDELT 발견 시각보다 늦으면 말이 안 된다는 점으로 판단."""
    res = {}
    for tz in ["Asia/Seoul", "UTC"]:
        p = parse_ts(pub, tz)
        lag = (seen - p).dt.total_seconds() / 3600
        ok = lag.notna()
        if ok.sum() == 0:
            return "Asia/Seoul", None
        res[tz] = {"게재>발견(말 안 됨) 비율": round((lag[ok] < -0.25).mean(), 3),
                   "지연 중앙값(시간)": round(lag[ok].median(), 2), "n": int(ok.sum())}
    print("  pubts 시간대 점검:", res)
    best = min(res, key=lambda k: (res[k]["게재>발견(말 안 됨) 비율"], abs(res[k]["지연 중앙값(시간)"])))
    if res[best]["게재>발견(말 안 됨) 비율"] > 0.2:
        # 어느 쪽으로 봐도 게재 시각이 발견 시각보다 늦은 기사가 많음 -> pubts 를 믿을 수 없음
        print("  -> pubts 가 어느 시간대로 봐도 앞뒤가 안 맞는 기사가 20% 이상이라 쓰지 않고, 모두 DATE(GDELT 발견 시각)를 씁니다.")
        return None, res
    print(f"  -> pubts 를 {best} 로 간주합니다. (위 비율이 0에 가까운 쪽)")
    return best, res


# ---------------------------------------------------------------- 거래일·시간대 배정
def assign_window(ts, days):
    """ts(한국시간) -> (거래일, 'pre'|'intra')"""
    opens = pd.DatetimeIndex([pd.Timestamp(f"{d} {OPEN}", tz="Asia/Seoul") for d in days])
    closes = pd.DatetimeIndex([pd.Timestamp(f"{d} {CLOSE}", tz="Asia/Seoul") for d in days])
    day_out, win_out = [], []
    for t in ts:
        if pd.isna(t):
            day_out.append(None); win_out.append(None); continue
        i = opens.searchsorted(t, side="left")          # t 이상인 첫 개장 시각
        if i > 0 and t <= closes[i - 1] and t > opens[i - 1]:
            day_out.append(days[i - 1]); win_out.append("intra")    # 장중 (09:00 초과 ~ 15:30)
        elif i < len(days):
            day_out.append(days[i]); win_out.append("pre")          # 다음 개장 전 (09:00 정각 포함)
        else:
            day_out.append(None); win_out.append(None)              # 마지막 거래일 이후
    return day_out, win_out


SAMSUNG_RE = r"삼성전자|삼전|\d+\s*만\s*전자|Samsung\s*Elec"          # embed_news.py 와 같은 패턴
HYNIX_RE = r"하이닉스|하닉|(?<!피)닉스|hynix|Hynix|HYNIX"                 # 삼전닉스 -> 둘 다


def companies(title, title2=""):
    t = f"{title} {title2}"
    out = []
    if re.search(SAMSUNG_RE, t):
        out.append("삼성전자")
    if re.search(HYNIX_RE, t):
        out.append("SK하이닉스")
    return out


# ---------------------------------------------------------------- 실행
def main():
    for f in ["news_scores.csv", "y_individual.csv", "prices.csv"]:
        if not (OUT / f).exists():
            sys.exit(f"[오류] data/processed/{f} 가 없습니다. 파일 맨 위 '준비' 참고.")
    repair_csv(OUT / "news_scores.csv")        # 칸 수가 어긋난 줄이 있으면 먼저 고침
    news = pd.read_csv(OUT / "news_scores.csv", dtype={"date_raw": str, "pub_time": str})
    news = news[news.get("상태", "성공") == "성공"].copy()
    y = pd.read_csv(OUT / "y_individual.csv")
    px = pd.read_csv(OUT / "prices.csv")
    print(f"기사 {len(news):,}건, y {len(y):,}행, 주가 {len(px):,}행")

    # 1) 기사 시각 (한국시간)
    seen = parse_ts(news["date_raw"], "UTC")                       # GDELT DATE 는 UTC
    pub_col = news["pub_time"] if "pub_time" in news.columns else pd.Series("", index=news.index)
    tz, _ = choose_pubts_tz(pub_col, seen)
    pub = parse_ts(pub_col, tz) if tz else pd.Series(pd.NaT, index=news.index, dtype="datetime64[ns, Asia/Seoul]")
    news["ts"] = pub.fillna(seen)
    news["ts_source"] = np.where(pub.notna(), "pubts", "DATE")
    print(f"  시각 출처: {news['ts_source'].value_counts().to_dict()}")

    # 2) 거래일·시간대 배정
    days = sorted(y["date"].unique())
    news["trade_date"], news["window"] = assign_window(news["ts"], days)
    news["market_report"] = news["title"].fillna("").str.contains(MARKET_REPORT, regex=True)
    news.loc[(news["window"] == "intra") & news["market_report"], "window"] = "intra_report"
    t2 = news["title_gdelt"].fillna("") if "title_gdelt" in news.columns else ""
    news["companies"] = [companies(x, y) for x, y in zip(news["title"].fillna(""), t2 if len(t2) else [""] * len(news))]
    news = news.explode("companies").rename(columns={"companies": "company"})
    news = news.dropna(subset=["company", "trade_date"])
    news[["url", "title", "ts", "ts_source", "trade_date", "window", "company"]].to_csv(
        OUT / "news_assigned.csv", index=False, encoding="utf-8-sig")
    print("  배정 결과(기사 x 회사):")
    print(news.groupby(["company", "window"]).size().unstack(fill_value=0).to_string())

    # 3) 뉴스 심리 변수 (회사 x 거래일 x 시간대 평균)
    news["fb_net"] = news["fb_body_positive"] - news["fb_body_negative"]
    # FinBert는 긍정+중립+부정=1 이라 셋을 다 넣으면 겹친다 -> 순감성(긍정−부정) 하나만
    feat_cols = {"fb_net": "fb_net"}
    if KOTE_MODE == "group":
        for gname, members in KOTE_GROUPS.items():
            cols = [f"kote_{k}" for k in members if f"kote_{k}" in news.columns]
            if len(cols) < len(members):
                print(f"  [주의] {gname}: news_scores.csv 에 없는 감정이 있습니다 -> {set(f'kote_{k}' for k in members) - set(cols)}")
            if cols:
                news[f"kote_{gname}"] = news[cols].mean(axis=1)     # 기사별로 두 감정 점수의 평균
                feat_cols[f"kote_{gname}"] = f"kote_{gname}"
        print(f"  감정 변수: 묶음 방식 {KOTE_GROUPS}")
    else:
        for k in KOTE_USE:
            if f"kote_{k}" in news.columns:
                feat_cols[f"kote_{k}"] = "kote_" + re.sub(r"\W", "", k)
            else:
                print(f"  [주의] news_scores.csv 에 kote_{k} 가 없습니다.")
    agg = {}
    for win, tag in [("pre", "pre"), ("intra", "intra")]:
        g = news[news["window"] == win].groupby(["company", "trade_date"])
        a = g[list(feat_cols)].mean().rename(columns={c: f"{tag}_{v}" for c, v in feat_cols.items()})
        a[f"{tag}_n_news"] = g.size()
        agg[tag] = a

    # 4) y + 통제변수
    y = y.sort_values(["company", "date"]).copy()
    y["buy"] = (y["개인순매수"] > 0).astype(int)
    y["buy_lag1"] = y.groupby("company")["buy"].shift(1)
    y["net_ratio_lag1"] = y.groupby("company")["net_ratio"].shift(1)
    px = px.sort_values(["company", "date"]).copy()
    px["ret_lag1"] = px.groupby("company")["ret"].shift(1)
    px["kospi_ret_lag1"] = px.groupby("company")["kospi_ret"].shift(1)
    panel = y.merge(px[["company", "date", "ret_lag1", "kospi_ret_lag1"]], on=["company", "date"], how="left")
    panel = panel.rename(columns={"date": "trade_date"})
    for tag in ["pre", "intra"]:
        panel = panel.merge(agg[tag].reset_index(), on=["company", "trade_date"], how="left")
        n = f"{tag}_n_news"
        panel[n] = panel[n].fillna(0)
        panel[f"{tag}_has_news"] = (panel[n] > 0).astype(int)
        cols = [c for c in panel.columns if c.startswith(f"{tag}_") and c not in (n, f"{tag}_has_news")]
        panel[cols] = panel[cols].fillna(0.0)          # 뉴스 없는 날 = 감성 0(중립)
    panel["is_hynix"] = (panel["company"] == "SK하이닉스").astype(int)
    wd = pd.to_datetime(panel["trade_date"]).dt.dayofweek
    for d, nm in enumerate(["mon", "tue", "wed", "thu"]):      # 금요일이 기준
        panel[f"dow_{nm}"] = (wd == d).astype(int)

    before = len(panel)
    panel = panel.dropna(subset=["buy_lag1", "net_ratio_lag1", "ret_lag1", "kospi_ret_lag1"])
    if NO_NEWS == "drop":
        panel = panel[panel["pre_has_news"] == 1]
    print(f"\n분석용 행: {len(panel):,} (첫날 등 전일값 없는 {before - len(panel)}행 제외)")

    # 기사가 실제로 있는 기간
    nd = panel.loc[panel["pre_has_news"] == 1, "trade_date"]
    if len(nd):
        print(f"  장 전 기사가 있는 날짜 범위: {nd.min()} ~ {nd.max()}  (회사x날짜 {len(nd)}개)")
    if "--news-period" in sys.argv and len(nd):
        panel = panel[(panel["trade_date"] >= nd.min()) & (panel["trade_date"] <= nd.max())]
        print(f"  --news-period: 기사가 있는 기간으로 줄임 -> {len(panel)}행")
    print(f"  개인이 산 날 비율: {panel['buy'].mean():.1%}   장 전 뉴스 있는 날: {panel['pre_has_news'].mean():.1%}")
    if panel["pre_has_news"].mean() < 0.3:
        print("  [주의] 장 전 뉴스가 있는 날이 30% 미만입니다. 대부분의 날이 '뉴스 없음'이라 모델 결과에 의미가 약합니다.\n"
              "         기사를 더 수집하거나, 'python src/build_panel.py --news-period' 로 기사가 있는 기간만 분석하세요.")
    panel.to_csv(OUT / "panel.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT / 'panel.csv'}, {OUT / 'news_assigned.csv'}")


if __name__ == "__main__":
    main()
