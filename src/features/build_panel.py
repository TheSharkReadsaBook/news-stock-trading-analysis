"""
build_panel.py
기사 점수(news_scores.csv) + 투자자별 거래실적(krx_investor_trading.csv)을
'회사 x 거래일' 한 줄로 합친다.

  장 전 뉴스 (모형에 사용) : (전 거래일 15:30, 당일 09:00]   예) 월요일 = 금 15:30 ~ 월 09:00
  장중 뉴스 (EDA 그림용)   : [당일 09:00, 15:30]  (시황 기사도 포함. 장 전·장중 모두 시간 기준으로만 나눔)
  순매수 여부 (buy)        : 당일 개인 매수 금액 - 개인 매도 금액 > 0 이면 1, 아니면 0

준비
  data/crawl/news_scores.csv        <- embed_news.py   기사별 점수
  data/raw/krx_investor_trading.csv <- fetch_krx.py  투자자별 매수·매도·순매수 금액 (원, 받은 그대로)

파생변수는 모두 여기서 만든다
  종속변수 : buy (모형에 사용), net_ratio·buy_intensity (EDA 참고용)
  독립변수 : pre_* (장 전 뉴스 심리, 모형에 사용), intra_* (장중 뉴스 심리, EDA 참고용)
  기타     : buy_lag1, net_ratio_lag1, is_hynix, dow_* (모형에 쓰지 않음. 첫 거래일 제외와 EDA 참고용으로만 남김)

실행
  python src/features/build_panel.py
  python src/features/build_panel.py --snapshot     <- 기사 수집이 아직 돌고 있을 때 (원본을 건드리지 않고 복사본으로 분석)

결과
  data/processed/panel.csv          : 분석용 표 (회사 x 거래일)
  data/processed/panel_columns.csv  : panel.csv 컬럼 설명 (구분, 뜻, 계산식)
  data/processed/news_assigned.csv  : 기사마다 어느 거래일·어느 시간대(장전/장중)에 배정됐는지, 분석에 썼는지(used) (확인용)
"""

import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import CRAWL, PROC, RAW
OUT = PROC
OPEN, CLOSE = "09:00", "15:30"

# 사용할 KOTE 감정 (미정 -> 일단 투자 심리와 가까운 4개. 바꾸려면 여기만 수정)
KOTE_USE = ["불안/걱정", "공포/무서움", "기대감", "안심/신뢰"]
# 감정 변수 쓰는 방식
#   "group": 서로 많이 겹치는 감정을 묶어 2개로 (기사 단위 상관 기대감-안심 0.84, 불안-공포 0.80 (check_time.py) 이라 따로 넣으면 계수가 불안정)
#   "each" : KOTE_USE 4개를 따로
KOTE_MODE = "group"
KOTE_GROUPS = {"긍정감정": ["기대감", "안심/신뢰"],
               "부정감정": ["불안/걱정", "공포/무서움"]}


# 뉴스 없는 날 처리: "zero" = 감성 0 + has_news 표시 / "drop" = 그날 제외 (미정)
NO_NEWS = "drop"

# 회사 x 거래일 x 시간대마다 쓰는 최대 기사 수 (embed_news.py --cap 과 같은 값, 같은 md5(url) 순서)
# 두 회사를 같이 언급한 기사, 예전 실행분 때문에 어떤 날은 10건을 넘게 모여 있어서 모든 날을 같은 기준으로 맞춘다
MAX_PER_WINDOW = 10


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
        td = pd.to_datetime(s[bad], errors="coerce") - pd.Timestamp("1970-01-01")
        us = td.astype("timedelta64[us]").astype("int64")                  # 마이크로초 정수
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


def pub_midnight(pub):
    """발행 시각이 적힌 숫자 그대로 00:00:00 인지 (날짜만 있고 시각은 없는 값). 시간대를 바꾸기 전 값으로 판단."""
    wall = parse_ts(pub, "UTC").dt.tz_convert("UTC")              # 적힌 숫자 그대로의 시각
    return wall.notna() & (wall.dt.hour == 0) & (wall.dt.minute == 0) & (wall.dt.second == 0)


def choose_pubts_tz(pub, seen):
    """pubts 시간대를 모르므로 GDELT 발견 시각과 비교해 정한다.
    - 날짜만 있는 값(00:00:00)은 실제 시각이 아니므로 비교에서 뺀다.
    - 발행이 발견보다 늦으면 말이 안 되므로 그런 비율이 낮은 쪽, 같으면 발견까지 걸린 시간이 짧은 쪽을 고른다.
      (GDELT 는 보통 몇 분~몇 시간 안에 기사를 발견한다)"""
    real = ~pub_midnight(pub)
    res = {}
    for tz in ["Asia/Seoul", "UTC"]:
        p = parse_ts(pub, tz).where(real)
        lag = (seen - p).dt.total_seconds() / 3600
        ok = lag.notna()
        if ok.sum() == 0:
            return "Asia/Seoul", None
        res[tz] = {"게재>발견(말 안 됨) 비율": round((lag[ok] < -0.25).mean(), 3),
                   "지연 중앙값(시간)": round(lag[ok].median(), 2), "n": int(ok.sum())}
    print("  pubts 시간대 점검 (00:00:00 값 제외):", res)
    best = min(res, key=lambda k: (round(res[k]["게재>발견(말 안 됨) 비율"], 2), abs(res[k]["지연 중앙값(시간)"])))
    if res[best]["게재>발견(말 안 됨) 비율"] > 0.2:
        # 어느 쪽으로 봐도 게재 시각이 발견 시각보다 늦은 기사가 많음 -> pubts 를 믿을 수 없음
        print("  -> pubts 가 어느 시간대로 봐도 앞뒤가 안 맞는 기사가 20% 이상이라 쓰지 않고, 모두 DATE(GDELT 발견 시각)를 씁니다.")
        return None, res
    print(f"  -> pubts 를 {best} 로 간주합니다. (말 안 되는 비율이 낮고, 발견까지 걸린 시간이 짧은 쪽)")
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
def describe_columns(cols):
    """panel.csv 컬럼 설명표"""
    fixed = {
        "company": ("식별", "종목", ""),
        "trade_date": ("식별", "거래일", ""),
        "buy": ("종속변수", "순매수 여부: 개인이 순매수했으면 1, 아니면 0", "개인 매수 금액 - 개인 매도 금액 > 0"),
        "net_ratio": ("EDA 참고", "순매수 비율 (-1~+1)", "(개인 매수 금액 - 개인 매도 금액) / (개인 매수 금액 + 개인 매도 금액)"),
        "buy_intensity": ("EDA 참고", "매수 비중: 그날 전체 매수 금액 중 개인 비중 (0~1)", "개인 매수 금액 / 전체 매수 금액"),
        "buy_lag1": ("모형 미사용", "전 거래일 순매수 여부", ""),
        "net_ratio_lag1": ("모형 미사용", "전 거래일 순매수 비율", ""),
        "is_hynix": ("모형 미사용", "SK하이닉스이면 1", ""),
    }
    feat = {"fb_net": ("금융 감성: 긍정 확률 - 부정 확률 (KR-FinBert-SC)", "기사별 값의 평균"),
            "has_news": ("점수를 계산한 기사가 1건 이상이면 1", "")}
    rows = []
    for c in cols:
        if c in fixed:
            g, m, f = fixed[c]
        elif c.startswith("dow_"):
            g, m, f = "모형 미사용", f"요일 ({c[4:]})", ""
        elif c.startswith(("pre_", "intra_")):
            tag, name = c.split("_", 1)
            g = "독립변수 (장 전 뉴스)" if tag == "pre" else "EDA 참고 (장중 뉴스)"
            if name in feat:
                m, f = feat[name]
            elif name.startswith("kote_"):
                k = name[5:]
                members = KOTE_GROUPS.get(k)
                m = f"{k}: KOTE " + (f"{' · '.join(members)} 점수 평균" if members else "점수")
                f = "기사별 값의 평균"
            else:
                m, f = name, ""
        else:
            g, m, f = "", c, ""
        rows.append({"컬럼": c, "구분": g, "뜻": m, "계산": f})
    return pd.DataFrame(rows)


def main():
    # KRX 원자료는 data/raw. 예전 위치·이름(data/processed/y_individual.csv)도 읽음
    def find(new, old):
        for p in (RAW / new, OUT / new, OUT / old):
            if p.exists():
                if p.name == old or p.parent != RAW:
                    print(f"  [알림] {p} 를 읽습니다. python src/collect/fetch_krx.py 를 다시 돌리면 data/raw/{new} 로 저장됩니다.")
                return p
        sys.exit(f"[오류] data/raw/{new} 가 없습니다. 먼저 python src/collect/fetch_krx.py")
    if not (CRAWL / "news_scores.csv").exists():
        sys.exit("[오류] data/crawl/news_scores.csv 가 없습니다. 먼저 python src/collect/embed_news.py")
    TRADING = find("krx_investor_trading.csv", "y_individual.csv")
    scores = CRAWL / "news_scores.csv"
    if "--snapshot" in sys.argv:
        # 수집이 돌고 있는 중에 분석할 때: 원본은 건드리지 않고 복사본을 읽는다
        import shutil
        snap = OUT / "news_scores_snapshot.csv"
        shutil.copyfile(scores, snap)
        lines = snap.read_bytes().split(b"\n")
        if lines and lines[-1].strip():                      # 쓰는 도중 잘린 마지막 줄은 버림
            snap.write_bytes(b"\n".join(lines[:-1]) + b"\n")
        print(f"  [스냅샷] 수집 중인 news_scores.csv 를 복사해서 읽습니다 -> {snap.name}")
        scores = snap
    repair_csv(scores)
    news = pd.read_csv(scores, dtype={"date_raw": str, "pub_time": str}, on_bad_lines="skip")
    for c in ("title", "title_gdelt"):                     # &hellip; &middot; 같은 HTML 코드를 글자로 (… ·)
        if c in news.columns:
            news[c] = news[c].fillna("").astype(str).map(html.unescape)
    # 기사 페이지에서 제목을 못 읽은 기사는 GDELT 제목으로, 둘 다 없으면 "(제목 없음)" (빈 제목이 나중에 "nan"으로 보이는 것 방지)
    blank = news["title"].str.strip().isin(["", "nan", "None"])
    gd = news["title_gdelt"].str.strip() if "title_gdelt" in news.columns else pd.Series("", index=news.index)
    gd_ok = blank & ~gd.isin(["", "nan", "None"])
    news.loc[gd_ok, "title"] = gd[gd_ok]
    news.loc[blank & ~gd_ok, "title"] = "(제목 없음)"
    if blank.any():
        print(f"  제목이 빈 기사 {int(blank.sum()):,}건: GDELT 제목으로 채움 {int(gd_ok.sum()):,}건, "
              f"'(제목 없음)' {int((blank & ~gd_ok).sum()):,}건")
    y = pd.read_csv(TRADING)
    print(f"기사 {len(news):,}건, 투자자별 거래실적 {len(y):,}행")

    # 1) 기사 시각 (한국시간)
    seen = parse_ts(news["date_raw"], "UTC")                       # GDELT DATE 는 UTC
    pub_col = news["pub_time"] if "pub_time" in news.columns else pd.Series("", index=news.index)
    tz, _ = choose_pubts_tz(pub_col, seen)
    pub = parse_ts(pub_col, tz) if tz else pd.Series(pd.NaT, index=news.index, dtype="datetime64[ns, Asia/Seoul]")
    # 발행 시각이 정확히 00:00:00 이면 '날짜만 있고 시각은 없는' 값으로 보고 쓰지 않는다
    # (그대로 쓰면 낮에 나온 기사도 전부 자정 = 장 전으로 잘못 배정됨)
    midnight = pub.notna() & pub_midnight(pub_col)      # 시간대 변환 전 숫자로 판단 (UTC로 읽으면 00:00 이 09:00 이 되므로)
    if midnight.any():
        print(f"  발행 시각이 00:00:00 인 {midnight.sum()}건은 시각 정보가 없는 것으로 보고 GDELT 발견 시각을 씁니다.")
        pub[midnight] = pd.NaT
    news["ts"] = pub.fillna(seen)
    news["ts_source"] = np.where(pub.notna(), "pubts", "DATE")
    print(f"  시각 출처: {news['ts_source'].value_counts().to_dict()}")

    # 2) 거래일·시간대 배정
    days = sorted(y["date"].unique())
    news["trade_date"], news["window"] = assign_window(news["ts"], days)
    # 시황 기사(주가 움직임 보도)도 빼지 않음: 장 전 기사는 모두 9시 전에 알 수 있는 정보 (2026-11-26 설계 변경)
    t2 = news["title_gdelt"].fillna("") if "title_gdelt" in news.columns else ""
    news["companies"] = [companies(x, y) for x, y in zip(news["title"].fillna(""), t2 if len(t2) else [""] * len(news))]
    news = news.explode("companies").rename(columns={"companies": "company"})
    news = news.dropna(subset=["company", "trade_date"])
    # 같은 기사가 두 번 들어간 경우 제거 후, 회사 x 거래일 x 시간대마다 최대 MAX_PER_WINDOW 건만 사용
    import hashlib
    news = news.drop_duplicates(["url", "company"])
    news["_key"] = news["url"].astype(str).map(lambda u: hashlib.md5(u.encode()).hexdigest())
    news = news.sort_values(["company", "trade_date", "window", "_key"])
    news["used"] = (news.groupby(["company", "trade_date", "window"]).cumcount() < MAX_PER_WINDOW).astype(int)
    news[["url", "title", "ts", "ts_source", "trade_date", "window", "company", "used"]].to_csv(
        OUT / "news_assigned.csv", index=False, encoding="utf-8-sig")
    n_cut = int((news["used"] == 0).sum())
    print(f"  시간대별 최대 {MAX_PER_WINDOW}건 기준으로 {n_cut:,}건 제외 (news_assigned.csv 의 used=0)")
    news = news[news["used"] == 1].drop(columns=["_key", "used"])
    print("  배정 결과(기사 x 회사, 사용분):")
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
        a[f"{tag}_n_used"] = g.size()                  # 점수를 계산한 기사 수 (최대 MAX_PER_WINDOW) -> has_news 판단용
        agg[tag] = a

    # 4) 파생변수: 순매수 여부 등 (원자료 금액으로 계산)
    y = y.sort_values(["company", "date"]).copy()
    y["buy"] = (y["개인순매수"] > 0).astype(int)                                       # 종속변수
    y["net_ratio"] = (y["개인매수"] - y["개인매도"]) / (y["개인매수"] + y["개인매도"])  # EDA 참고
    y["buy_intensity"] = y["개인매수"] / y["전체매수"]                                  # EDA 참고
    #    전 거래일 값 (모형에는 쓰지 않음. 전 거래일이 없는 첫 거래일을 빼는 기준)
    y["buy_lag1"] = y.groupby("company")["buy"].shift(1)
    y["net_ratio_lag1"] = y.groupby("company")["net_ratio"].shift(1)
    panel = y[["company", "date", "buy", "net_ratio", "buy_intensity", "buy_lag1", "net_ratio_lag1"]]
    panel = panel.rename(columns={"date": "trade_date"})
    for tag in ["pre", "intra"]:
        panel = panel.merge(agg[tag].reset_index(), on=["company", "trade_date"], how="left")
        used = f"{tag}_n_used"
        panel[used] = panel[used].fillna(0)
        panel[f"{tag}_has_news"] = (panel[used] > 0).astype(int)   # 점수 매긴 기사가 있는 날
        panel = panel.drop(columns=[used])
        cols = [c for c in panel.columns if c.startswith(f"{tag}_") and c != f"{tag}_has_news"]
        panel[cols] = panel[cols].fillna(0.0)          # 뉴스 없는 날 = 감성 0(중립)
    panel["is_hynix"] = (panel["company"] == "SK하이닉스").astype(int)
    wd = pd.to_datetime(panel["trade_date"]).dt.dayofweek
    for d, nm in enumerate(["mon", "tue", "wed", "thu"]):      # 금요일이 기준
        panel[f"dow_{nm}"] = (wd == d).astype(int)

    before = len(panel)
    panel = panel.dropna(subset=["buy_lag1", "net_ratio_lag1"])
    n_lag = before - len(panel)
    n_nonews = 0
    if NO_NEWS == "drop":
        n_nonews = int((panel["pre_has_news"] == 0).sum())
        panel = panel[panel["pre_has_news"] == 1]
    print(f"\n분석용 행: {len(panel):,} (전일값 없는 첫날 등 {n_lag}행"
          + (f", 장 전 기사 없는 날 {n_nonews}행" if NO_NEWS == "drop" else "") + " 제외)")

    # 기사가 실제로 있는 기간
    nd = panel.loc[panel["pre_has_news"] == 1, "trade_date"]
    if len(nd):
        print(f"  장 전 기사가 있는 날짜 범위: {nd.min()} ~ {nd.max()}  (회사x날짜 {len(nd)}개)")
    if "--news-period" in sys.argv and len(nd):
        panel = panel[(panel["trade_date"] >= nd.min()) & (panel["trade_date"] <= nd.max())]
        print(f"  --news-period: 기사가 있는 기간으로 줄임 -> {len(panel)}행")
    print(f"  순매수일 비율: {panel['buy'].mean():.1%}   장 전 뉴스 있는 날: {panel['pre_has_news'].mean():.1%}")
    if panel["pre_has_news"].mean() < 0.3:
        print("  [주의] 장 전 뉴스가 있는 날이 30% 미만입니다. 대부분의 날이 '뉴스 없음'이라 모델 결과에 의미가 약합니다.\n"
              "         기사를 더 수집하거나, 'python src/features/build_panel.py --news-period' 로 기사가 있는 기간만 분석하세요.")
    # 컬럼 순서: 식별 -> 종속변수 -> 장 전 뉴스 -> 장중 뉴스 -> 모형 미사용 열
    pre_c = [c for c in panel.columns if c.startswith("pre_")]
    intra_c = [c for c in panel.columns if c.startswith("intra_")]
    ctrl_c = ["buy_lag1", "net_ratio_lag1", "is_hynix", "dow_mon", "dow_tue", "dow_wed", "dow_thu"]
    order = ["company", "trade_date", "buy", "net_ratio", "buy_intensity"] + pre_c + intra_c + ctrl_c
    panel = panel[order]
    panel.to_csv(OUT / "panel.csv", index=False, encoding="utf-8-sig")
    describe_columns(order).to_csv(OUT / "panel_columns.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT / 'panel.csv'}, {OUT / 'panel_columns.csv'}, {OUT / 'news_assigned.csv'}")


if __name__ == "__main__":
    main()
