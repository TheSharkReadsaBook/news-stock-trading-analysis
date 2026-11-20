"""
fetch_external.py
통제변수용 외부 데이터 2개를 받는다.

  1) 한국은행 뉴스심리지수(NSI)  -> output/bok_nsi.csv
       한국은행 경제통계시스템(ECOS) Open API. 무료, 인증키 필요.
       인증키: https://ecos.bok.or.kr/api/  -> 회원가입 -> 인증키 신청
       통계표 코드를 몰라도 되게, 이름에 '뉴스심리'가 들어간 통계표를 자동으로 찾는다.

  2) 네이버 검색량(데이터랩 검색어 트렌드) -> output/search_trend.csv
       값은 실제 검색 횟수가 아니라 '기간 중 최대값 = 100'인 상대값이다.
       두 회사를 한 번에 요청해서 같은 눈금(서로 비교 가능)으로 받는다.
       키를 받은 곳에 따라 NAVER_API_MODE=hub (네이버 클라우드 API HUB) 또는 developers (네이버 개발자센터)

키는 코드에 쓰지 말고 환경변수로:
  Windows(cmd):  set ECOS_API_KEY=발급받은키
                 set NAVER_CLIENT_ID=...    set NAVER_CLIENT_SECRET=...    set NAVER_API_MODE=hub
실행:
  python fetch_external.py                 <- 둘 다
  python fetch_external.py nsi             <- 뉴스심리지수만
  python fetch_external.py trend           <- 검색량만
기간은 아래 START, END 를 바꾼다.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests

START = "2025-11-01"
END = "2026-11-20"
OUT = Path("output")

# 검색량: 그룹 이름 -> 묶어서 셀 검색어들 (그룹당 최대 20개, 그룹은 최대 5개)
TREND_GROUPS = {
    "삼성전자": ["삼성전자", "삼전", "삼성전자 주가"],
    "SK하이닉스": ["SK하이닉스", "하이닉스", "하닉", "SK하이닉스 주가"],
    "삼전닉스": ["삼전닉스"],
}


# ================================================================ 1) 한국은행 뉴스심리지수
ECOS = "https://ecos.bok.or.kr/api"


def ecos_get(*parts):
    key = os.environ.get("ECOS_API_KEY")
    if not key:
        sys.exit("[오류] 환경변수 ECOS_API_KEY 를 먼저 설정하세요. (파일 맨 위 설명 참고)")
    url = "/".join([ECOS, parts[0], key, "json", "kr"] + [str(p) for p in parts[1:]])
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    data = r.json()
    if parts[0] not in data:       # 오류일 때는 {"RESULT": {"CODE":..., "MESSAGE":...}}
        return [], data
    return data[parts[0]].get("row", []), data


def fetch_nsi():
    print("\n[한국은행 뉴스심리지수]")
    tables, raw = ecos_get("StatisticTableList", 1, 10000)
    if not tables:
        sys.exit(f"  통계표 목록을 못 받았습니다: {json.dumps(raw, ensure_ascii=False)[:300]}")
    nsi = [t for t in tables if "뉴스심리" in str(t.get("STAT_NAME", ""))]
    if not nsi:
        sys.exit("  이름에 '뉴스심리'가 들어간 통계표가 없습니다. ECOS 사이트에서 직접 검색해 코드를 확인하세요.")
    print("  찾은 통계표:")
    for t in nsi:
        print(f"    {t.get('STAT_CODE')}  {t.get('STAT_NAME')}  (주기: {t.get('CYCLE')})")

    rows = []
    for t in nsi:
        code = t["STAT_CODE"]
        items, _ = ecos_get("StatisticItemList", 1, 1000, code)
        cycles = sorted({i.get("CYCLE") for i in items if i.get("CYCLE")}) or [t.get("CYCLE") or "D"]
        for cyc in cycles:            # D(일), M(월) 등 있는 주기 모두
            s, e = fmt_period(START, cyc), fmt_period(END, cyc)
            data, raw = ecos_get("StatisticSearch", 1, 100000, code, cyc, s, e)
            if not data:
                msg = raw.get("RESULT", {}).get("MESSAGE", raw)
                print(f"    {code} 주기 {cyc}: 데이터 없음 ({str(msg)[:80]})")
                continue
            print(f"    {code} 주기 {cyc}: {len(data)}행")
            rows += data
    if not rows:
        sys.exit("  받은 데이터가 없습니다.")
    df = pd.DataFrame(rows)
    keep = [c for c in ["STAT_CODE", "STAT_NAME", "ITEM_CODE1", "ITEM_NAME1", "ITEM_CODE2", "ITEM_NAME2",
                        "UNIT_NAME", "TIME", "DATA_VALUE"] if c in df.columns]
    df = df[keep]
    df["DATA_VALUE"] = pd.to_numeric(df["DATA_VALUE"], errors="coerce")
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "bok_nsi.csv", index=False, encoding="utf-8-sig")
    print(f"  저장: {OUT / 'bok_nsi.csv'}  ({len(df):,}행)")
    print("  항목별 행 수:")
    name_cols = [c for c in ["STAT_NAME", "ITEM_NAME1", "ITEM_NAME2"] if c in df.columns]
    print(df.groupby(name_cols).size().to_string())


def fmt_period(date, cycle):
    d = pd.Timestamp(date)
    return {"D": d.strftime("%Y%m%d"), "M": d.strftime("%Y%m"), "A": d.strftime("%Y"),
            "Q": f"{d.year}Q{(d.month - 1) // 3 + 1}"}.get(cycle, d.strftime("%Y%m%d"))


# ================================================================ 2) 네이버 검색량
TREND_API = {
    "hub": ("https://naverapihub.apigw.ntruss.com/search-trend/v1/search",
            "X-NCP-APIGW-API-KEY-ID", "X-NCP-APIGW-API-KEY"),
    "developers": ("https://openapi.naver.com/v1/datalab/search",
                   "X-Naver-Client-Id", "X-Naver-Client-Secret"),
}


def fetch_trend():
    print("\n[네이버 검색량]")
    mode = os.environ.get("NAVER_API_MODE", "hub")
    cid, secret = os.environ.get("NAVER_CLIENT_ID"), os.environ.get("NAVER_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit("[오류] 환경변수 NAVER_CLIENT_ID, NAVER_CLIENT_SECRET 을 먼저 설정하세요.")
    url, h_id, h_sec = TREND_API[mode]
    body = {
        "startDate": START, "endDate": END, "timeUnit": "date",
        "keywordGroups": [{"groupName": g, "keywords": kw} for g, kw in TREND_GROUPS.items()],
    }
    r = requests.post(url, headers={h_id: cid, h_sec: secret, "Content-Type": "application/json"},
                      data=json.dumps(body, ensure_ascii=False).encode("utf-8"), timeout=30)
    if r.status_code != 200:
        sys.exit(f"  API 오류 {r.status_code}: {r.text[:300]}\n"
                 f"  (지금 모드: {mode}. 키를 받은 곳이 다르면 NAVER_API_MODE 를 hub / developers 로 바꾸세요)")
    res = r.json().get("results", [])
    rows = [{"date": d["period"], "group": g["title"], "ratio": d["ratio"]} for g in res for d in g.get("data", [])]
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("  받은 데이터가 없습니다.")
    wide = df.pivot(index="date", columns="group", values="ratio").reset_index()
    OUT.mkdir(exist_ok=True)
    wide.to_csv(OUT / "search_trend.csv", index=False, encoding="utf-8-sig")
    print(f"  저장: {OUT / 'search_trend.csv'}  ({len(wide)}일 x {len(res)}개 그룹)")
    print("  ※ 값은 상대값(이 요청 전체에서 최대 = 100). 기간이나 그룹을 바꿔 다시 받으면 눈금이 달라집니다.")
    print(wide.describe().round(1).to_string())


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "nsi"):
        fetch_nsi()
    if what in ("all", "trend"):
        fetch_trend()
