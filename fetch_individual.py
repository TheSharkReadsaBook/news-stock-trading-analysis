"""
fetch_individual.py
삼성전자(005930) / SK하이닉스(000660)의 투자자별 일별 거래대금(매수·매도·순매수)을
한국거래소(KRX) 정보데이터시스템에서 pykrx로 받아, 개인 y 변수 2개를 만든다.

  net_ratio     = (개인 매수 - 개인 매도) / (개인 매수 + 개인 매도)     -1 ~ +1
  buy_intensity =  개인 매수 / 전체 매수 (= 그날 거래대금)              0 ~ 1

준비
  pip install pykrx pandas
  KRX 사이트가 로그인을 요구하는 경우가 있어, pykrx는 환경변수 KRX_ID, KRX_PW 를 쓴다.
  (data.krx.co.kr 회원가입 후)  Windows(cmd):  set KRX_ID=아이디   set KRX_PW=비밀번호
  처음엔 설정 없이 실행해 보고, 데이터가 비어 나오면 설정한다. 비밀번호를 코드에 쓰지 말 것.

실행
  python fetch_individual.py                         <- 아래 START~END
  python fetch_individual.py 20251101 20261120       <- 기간 지정

결과
  output/investor_raw.csv   : 날짜 x 회사 x (매수/매도/순매수) x 투자자별 금액(원) 원자료
  output/y_individual.csv   : company, date, 개인매수, 개인매도, 개인순매수, 전체매수, net_ratio, buy_intensity
                              + 외국인·기관 순매수 (나중에 통제변수/확장 분석용)
"""

import sys
import time
from pathlib import Path

import pandas as pd

START = sys.argv[1] if len(sys.argv) > 2 else "20251101"
END = sys.argv[2] if len(sys.argv) > 2 else pd.Timestamp.today().strftime("%Y%m%d")
TICKERS = {"삼성전자": "005930", "SK하이닉스": "000660"}
KINDS = {"매수": "매수", "매도": "매도", "순매수": None}      # pykrx on= 값 (None = 기본 = 순매수)
OUT = Path("output")
SLEEP = 1.0                                                   # KRX 사이트 부담 줄이기


def chunks(start, end, days=360):
    """KRX가 긴 기간 조회를 막는 경우가 있어 1년 이내로 나눠 받는다."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        t = min(s + pd.Timedelta(days=days), e)
        yield s.strftime("%Y%m%d"), t.strftime("%Y%m%d")
        s = t + pd.Timedelta(days=1)


def fetch(stock, ticker, kind, on):
    parts = []
    for s, e in chunks(START, END):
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


def main():
    try:
        from pykrx import stock
    except ImportError:
        sys.exit("pip install pykrx 를 먼저 하세요.")

    print(f"기간: {START} ~ {END}")
    raw, ys = [], []
    for name, tk in TICKERS.items():
        got = {}
        for kind, on in KINDS.items():
            df = fetch(stock, tk, kind, on)
            print(f"  {name}({tk}) {kind}: {len(df)}일, 칸 {list(df.columns)}")
            if df.empty:
                sys.exit("\n[멈춤] 데이터가 비었습니다. KRX 로그인이 필요할 수 있습니다.\n"
                         "  data.krx.co.kr 회원가입 후 환경변수 KRX_ID, KRX_PW 를 설정하고 다시 실행하세요.")
            got[kind] = df
            r = df.reset_index().melt(id_vars="date", var_name="투자자", value_name="금액")
            r["company"], r["구분"] = name, kind
            raw.append(r)

        need = {"개인", "전체"}
        if not need <= set(got["매수"].columns):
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

        # 검산: 순매수 = 매수 - 매도
        bad = ((y["개인매수"] - y["개인매도"] - y["개인순매수"]).abs() > 1).sum()
        print(f"  검산(개인 매수-매도 = 순매수) 불일치: {bad}일 / {len(y)}일")
        y.insert(0, "company", name)
        ys.append(y.reset_index())

    OUT.mkdir(exist_ok=True)
    pd.concat(raw).to_csv(OUT / "investor_raw.csv", index=False, encoding="utf-8-sig")
    yy = pd.concat(ys, ignore_index=True)
    yy["date"] = yy["date"].dt.strftime("%Y-%m-%d")
    yy = yy[["company", "date"] + [c for c in yy.columns if c not in ("company", "date")]]
    yy.to_csv(OUT / "y_individual.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT / 'investor_raw.csv'}, {OUT / 'y_individual.csv'}")
    print("\n=== 요약 ===")
    print(yy.groupby("company")[["net_ratio", "buy_intensity"]].describe().T.round(3).to_string())
    if (yy["buy_intensity"] > 1).any() or (yy["buy_intensity"] < 0).any():
        print("\n[주의] 매수 강도가 0~1 범위를 벗어난 날이 있습니다. '전체' 칸 의미를 확인하세요.")


if __name__ == "__main__":
    main()
