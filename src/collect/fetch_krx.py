"""
fetch_krx.py
한국거래소(KRX) 투자자별 거래실적을 pykrx로 받는다. -> 종속변수 순매수 여부(buy)의 원자료

준비
  pip install pykrx pandas
  KRX 사이트가 로그인을 요구하면 환경변수 KRX_ID, KRX_PW 설정 (코드에 직접 쓰지 말 것)
    PowerShell:  $env:KRX_ID="아이디";  $env:KRX_PW="비밀번호"

실행
  python src/collect/fetch_krx.py                       <- 2025-10-01 ~ 오늘 (전날 값 계산용으로 한 달 앞부터)
  python src/collect/fetch_krx.py 20251001 20261120     <- 기간 지정

검산 (받을 때 화면에 출력)
  1) 개인 매수 - 개인 매도 = 개인 순매수
  2) 개인·외국인·기관·기타법인 순매수 합 = 0

결과 (KRX에서 받은 값 그대로만 저장. 순매수 여부 같은 파생변수는 build_panel.py 에서 만든다)
  data/raw/krx_investor_trading.csv : company, date, 개인매수, 개인매도, 개인순매수, 전체매수,
                                            외국인순매수, 기관순매수, 기타법인순매수   (단위 원)
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

TICKERS = {"삼성전자": "005930", "SK하이닉스": "000660"}
KINDS = {"매수": "매수", "매도": "매도", "순매수": None}      # pykrx on= 값 (None = 기본 = 순매수)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import RAW
SLEEP = 1.0                                                   # KRX 사이트 부담 줄이기


def chunks(start, end, days=360):
    """KRX가 긴 기간 조회를 막는 경우가 있어 1년 이내로 나눠 받는다."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        t = min(s + pd.Timedelta(days=days), e)
        yield s.strftime("%Y%m%d"), t.strftime("%Y%m%d")
        s = t + pd.Timedelta(days=1)


# ================================================================ 투자자별 거래실적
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
    print("\n투자자별 거래실적")
    ys = []
    for name, tk in TICKERS.items():
        got = {}
        for kind, on in KINDS.items():
            df = fetch_trading(stock, tk, on, start, end)
            print(f"  {name}({tk}) {kind}: {len(df)}일, 칸 {list(df.columns)}")
            if df.empty:
                sys.exit("\n[멈춤] 데이터가 비었습니다. KRX 로그인이 필요할 수 있습니다.\n"
                         "  data.krx.co.kr 회원가입 후 환경변수 KRX_ID, KRX_PW 를 설정하고 다시 실행하세요.")
            got[kind] = df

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

        # 검산 1: 개인 매수 - 개인 매도 = 개인 순매수
        bad = ((y["개인매수"] - y["개인매도"] - y["개인순매수"]).abs() > 1).sum()
        print(f"  검산 1 (개인 매수 - 매도 = 개인 순매수) 불일치: {bad}일 / {len(y)}일")
        # 검산 2: 개인 + 외국인 + 기관 + 기타법인 순매수 합 = 0 (누군가 산 만큼 누군가 판다)
        four = ["개인순매수", "외국인순매수", "기관순매수", "기타법인순매수"]
        if all(c in y.columns for c in four):
            total = y[four].sum(axis=1)
            tol = (got["매수"]["전체"] * 1e-6).clip(lower=10)       # 반올림 오차 허용 (거래대금의 0.0001%, 최소 10원)
            bad2 = (total.abs() > tol).sum()
            print(f"  검산 2 (개인·외국인·기관·기타법인 순매수 합 = 0) 불일치: {bad2}일 / {len(y)}일"
                  + (f"  [주의] 최대 차이 {total.abs().max():,.0f}원" if bad2 else ""))
        else:
            print(f"  검산 2 건너뜀: 칸이 없음 {[c for c in four if c not in y.columns]}")
        y.insert(0, "company", name)
        ys.append(y.reset_index())

    yy = pd.concat(ys, ignore_index=True)
    yy["date"] = yy["date"].dt.strftime("%Y-%m-%d")
    yy = yy[["company", "date"] + [c for c in yy.columns if c not in ("company", "date")]]
    yy.to_csv(RAW / "krx_investor_trading.csv", index=False, encoding="utf-8-sig")
    print(f"  저장: {RAW / 'krx_investor_trading.csv'}")
    if (yy["개인매수"] > yy["전체매수"]).any():
        print("  [주의] 개인매수가 전체매수보다 큰 날이 있습니다. '전체' 칸 의미를 확인하세요.")


# ================================================================ 실행
def main():
    ap = argparse.ArgumentParser(description="KRX 투자자별 거래실적 수집")
    ap.add_argument("start", nargs="?", default="20251001", help="시작일 YYYYMMDD")
    ap.add_argument("end", nargs="?", default=pd.Timestamp.today().strftime("%Y%m%d"), help="종료일 YYYYMMDD")
    args = ap.parse_args()

    try:
        from pykrx import stock
    except ImportError:
        sys.exit("pip install pykrx 를 먼저 하세요.")

    print(f"기간: {args.start} ~ {args.end}")
    get_individual(stock, args.start, args.end)
    print("\n완료")


if __name__ == "__main__":
    main()
