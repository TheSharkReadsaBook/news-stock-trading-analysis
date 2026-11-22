"""
fetch_prices.py
통제변수용 주가(삼성전자, SK하이닉스)와 코스피 지수를 pykrx로 받는다.

준비
  pip install pykrx pandas
  (fetch_individual.py 와 같은 방식. 데이터가 비면 KRX_ID, KRX_PW 환경변수 설정)

실행
  python fetch_prices.py                        <- 2025-10-01 ~ 오늘 (전일 수익률 계산용으로 한 달 앞부터)
  python fetch_prices.py 20251001 20261120

결과
  output/prices.csv : company, date, close, ret(당일 수익률 %), kospi_close, kospi_ret
"""

import sys
import time
from pathlib import Path

import pandas as pd

START = sys.argv[1] if len(sys.argv) > 2 else "20251001"
END = sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.today().strftime("%Y%m%d")
TICKERS = {"삼성전자": "005930", "SK하이닉스": "000660"}
KOSPI = "1001"
OUT = Path("output")


def get_market_index(stock):
    """코스피 지수. pykrx 지수 함수가 '지수명' 오류를 내는 경우가 있어 순서대로 시도한다.
       1) 지수 이름 조회를 끄고 코스피 지수
       2) 그래도 안 되면 KODEX 200 ETF(069500) 종가를 시장 대용으로 사용"""
    tries = [
        ("코스피 지수", lambda: stock.get_index_ohlcv(START, END, KOSPI, name_display=False)),
        ("코스피 지수", lambda: stock.get_index_ohlcv_by_date(START, END, KOSPI, name_display=False)),
        ("KODEX 200 ETF(069500) - 코스피200 대용", lambda: stock.get_market_ohlcv(START, END, "069500")),
        ("KODEX 200 ETF(069500) - 코스피200 대용", lambda: stock.get_etf_ohlcv_by_date(START, END, "069500")),
    ]
    for label, fn in tries:
        try:
            df = fn()
            time.sleep(1)
            if df is not None and len(df) and "종가" in df.columns:
                return df, label
        except Exception as e:
            print(f"  ({label} 시도 실패: {e.__class__.__name__} {str(e)[:60]})")
            time.sleep(1)
    sys.exit("[멈춤] 코스피도 ETF 대용도 못 받았습니다. KRX_ID, KRX_PW 설정이 필요할 수 있습니다.")


def main():
    try:
        from pykrx import stock
    except ImportError:
        sys.exit("pip install pykrx 를 먼저 하세요.")
    print(f"기간: {START} ~ {END}")

    k, source = get_market_index(stock)
    k = k[["종가"]].rename(columns={"종가": "kospi_close"})
    k["kospi_ret"] = k["kospi_close"].pct_change() * 100
    print(f"  시장 지표: {source}, {len(k)}일")

    rows = []
    for name, tk in TICKERS.items():
        p = stock.get_market_ohlcv(START, END, tk)
        time.sleep(1)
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
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "prices.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT / 'prices.csv'}")


if __name__ == "__main__":
    main()
