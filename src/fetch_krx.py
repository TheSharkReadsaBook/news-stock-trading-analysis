"""
fetch_krx.py
한국거래소(KRX) 데이터를 pykrx로 한 번에 받는다. (예전 fetch_individual.py + fetch_prices.py)

  1) 투자자별 거래실적 -> y (개인 순매수)
  2) 일별 주가         -> 통제변수 (전날 수익률)

준비
  pip install pykrx pandas
  KRX 사이트가 로그인을 요구하면 환경변수 KRX_ID, KRX_PW 설정 (코드에 직접 쓰지 말 것)
    PowerShell:  $env:KRX_ID="아이디";  $env:KRX_PW="비밀번호"

실행
  python src/fetch_krx.py                       <- 2025-10-01 ~ 오늘 (전날 값 계산용으로 한 달 앞부터)
  python src/fetch_krx.py 20251001 20261120     <- 기간 지정
  python src/fetch_krx.py --only y              <- 개인 매매만
  python src/fetch_krx.py --only prices         <- 주가만

결과 (파일 이름·컬럼은 예전과 같음)
  data/processed/y_individual.csv  : company, date, 개인매수, 개인매도, 개인순매수, 전체매수,
                             외국인순매수, 기관순매수, 기타법인순매수, net_ratio, buy_intensity
  data/raw/investor_raw.csv  : 날짜 x 회사 x (매수/매도/순매수) x 투자자별 금액(원) 원자료 (확인용)
  data/processed/prices.csv        : company, date, close, volume, ret(%), kospi_close, kospi_ret(%)

  net_ratio     = (개인매수 - 개인매도) / (개인매수 + 개인매도)   -1 ~ +1
  buy_intensity =  개인매수 / 전체매수                           0 ~ 1
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

TICKERS = {"삼성전자": "005930", "SK하이닉스": "000660"}
KINDS = {"매수": "매수", "매도": "매도", "순매수": None}      # pykrx on= 값 (None = 기본 = 순매수)
KOSPI = "1001"
MARKET_ETF = "069500"                                         # KODEX 200 (코스피 지수 대용)
from paths import RAW, PROC
SLEEP = 1.0                                                   # KRX 사이트 부담 줄이기


def chunks(start, end, days=360):
    """KRX가 긴 기간 조회를 막는 경우가 있어 1년 이내로 나눠 받는다."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        t = min(s + pd.Timedelta(days=days), e)
        yield s.strftime("%Y%m%d"), t.strftime("%Y%m%d")
        s = t + pd.Timedelta(days=1)


# ================================================================ 1) 투자자별 거래실적 -> y
def fetch_trading(stock, ticker, on, start, end):
    parts = []
    for s, e in chunks(start, end):
        kw = {"on": on} if on else {}
        df = stock.get_market_trading_value_by_date(s, e, ticker, **kw)
        time.sleep(SLEEP)
        if df is not None and len(df):
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    df = df[~df.index.duplicated()]
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    return df


def get_individual(stock, start, end):
    print("\n[1/2] 투자자별 거래실적 (y)")
    raw, ys = [], []
    for name, tk in TICKERS.items():
        got = {}
        for kind, on in KINDS.items():
            df = fetch_trading(stock, tk, on, start, end)
            print(f"  {name}({tk}) {kind}: {len(df)}일, 칸 {list(df.columns)}")
            if df.empty:
                sys.exit("\n[멈춤] 데이터가 비었습니다. KRX 로그인이 필요할 수 있습니다.\n"
                         "  data.krx.co.kr 회원가입 후 환경변수 KRX_ID, KRX_PW 를 설정하고 다시 실행하세요.")
            got[kind] = df
            r = df.reset_index().melt(id_vars="date", var_name="투자자", value_name="금액")
            r["company"], r["구분"] = name, kind
            raw.append(r)

        if not {"개인", "전체"} <= set(got["매수"].columns):
            sys.exit(f"[멈춤] '개인' 또는 '전체' 칸이 없습니다: {list(got['매수'].columns)}")
        y = pd.DataFrame({
            "개인매수": got["매수"]["개인"],
            "개인매도": got["매도"]["개인"],
            "개인순매수": got["순매수"]["개인"],
            "전체매수": got["매수"]["전체"],
        })
        for col, new in [("외국인합계", "외국인순매수"), ("기관합계", "기관순매수"), ("기타법인", "기타법인순매수")]:
            if col in got["순매수"].columns:
                y[new] = got["순매수"][col]
        y["net_ratio"] = (y["개인매수"] - y["개인매도"]) / (y["개인매수"] + y["개인매도"])
        y["buy_intensity"] = y["개인매수"] / y["전체매수"]

        bad = ((y["개인매수"] - y["개인매도"] - y["개인순매수"]).abs() > 1).sum()
        print(f"  검산(개인 매수-매도 = 순매수) 불일치: {bad}일 / {len(y)}일")
        y.insert(0, "company", name)
        ys.append(y.reset_index())

    pd.concat(raw).to_csv(RAW / "investor_raw.csv", index=False, encoding="utf-8-sig")
    yy = pd.concat(ys, ignore_index=True)
    yy["date"] = yy["date"].dt.strftime("%Y-%m-%d")
    yy = yy[["company", "date"] + [c for c in yy.columns if c not in ("company", "date")]]
    yy.to_csv(PROC / "y_individual.csv", index=False, encoding="utf-8-sig")
    print(f"  저장: {RAW / 'investor_raw.csv'}, {PROC / 'y_individual.csv'}")
    print(yy.groupby("company")[["net_ratio", "buy_intensity"]].describe().T.round(3).to_string())
    if (yy["buy_intensity"] > 1).any() or (yy["buy_intensity"] < 0).any():
        print("  [주의] 매수 강도가 0~1 범위를 벗어난 날이 있습니다. '전체' 칸 의미를 확인하세요.")


# ================================================================ 2) 주가 -> 통제변수
def get_market_index(stock, start, end):
    """코스피 지수. pykrx 지수 함수가 '지수명' 오류를 내는 경우가 있어 순서대로 시도하고,
       안 되면 KODEX 200 ETF 종가를 시장 대용으로 쓴다."""
    tries = [
        ("코스피 지수", lambda: stock.get_index_ohlcv(start, end, KOSPI, name_display=False)),
        ("코스피 지수", lambda: stock.get_index_ohlcv_by_date(start, end, KOSPI, name_display=False)),
        ("KODEX 200 ETF(069500) - 코스피200 대용", lambda: stock.get_market_ohlcv(start, end, MARKET_ETF)),
        ("KODEX 200 ETF(069500) - 코스피200 대용", lambda: stock.get_etf_ohlcv_by_date(start, end, MARKET_ETF)),
    ]
    for label, fn in tries:
        try:
            df = fn()
            time.sleep(SLEEP)
            if df is not None and len(df) and "종가" in df.columns:
                return df, label
        except Exception as e:
            print(f"  ({label} 시도 실패: {e.__class__.__name__} {str(e)[:60]})")
            time.sleep(SLEEP)
    sys.exit("[멈춤] 코스피도 ETF 대용도 못 받았습니다. KRX_ID, KRX_PW 설정이 필요할 수 있습니다.")


def get_prices(stock, start, end):
    print("\n[2/2] 주가 (통제변수)")
    k, source = get_market_index(stock, start, end)
    k = k[["종가"]].rename(columns={"종가": "kospi_close"})
    k["kospi_ret"] = k["kospi_close"].pct_change() * 100
    print(f"  시장 지표: {source}, {len(k)}일")

    rows = []
    for name, tk in TICKERS.items():
        p = stock.get_market_ohlcv(start, end, tk)
        time.sleep(SLEEP)
        if p is None or p.empty:
            sys.exit(f"[멈춤] {name} 주가가 비었습니다.")
        p = p[["종가", "거래량"]].rename(columns={"종가": "close", "거래량": "volume"})
        p["ret"] = p["close"].pct_change() * 100
        p = p.join(k, how="left")
        p.insert(0, "company", name)
        rows.append(p)
        print(f"  {name}: {len(p)}일")

    df = pd.concat(rows)
    df.index = pd.to_datetime(df.index)
    df.index.name = "date"
    df = df.reset_index()
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df.to_csv(PROC / "prices.csv", index=False, encoding="utf-8-sig")
    print(f"  저장: {PROC / 'prices.csv'}")


# ================================================================ 실행
def main():
    ap = argparse.ArgumentParser(description="KRX 개인 매매(y)와 주가(통제변수) 수집")
    ap.add_argument("start", nargs="?", default="20251001", help="시작일 YYYYMMDD")
    ap.add_argument("end", nargs="?", default=pd.Timestamp.today().strftime("%Y%m%d"), help="종료일 YYYYMMDD")
    ap.add_argument("--only", choices=["y", "prices"], help="하나만 받기")
    args = ap.parse_args()

    try:
        from pykrx import stock
    except ImportError:
        sys.exit("pip install pykrx 를 먼저 하세요.")

    print(f"기간: {args.start} ~ {args.end}")
    if args.only in (None, "y"):
        get_individual(stock, args.start, args.end)
    if args.only in (None, "prices"):
        get_prices(stock, args.start, args.end)
    print("\n완료")


if __name__ == "__main__":
    main()
