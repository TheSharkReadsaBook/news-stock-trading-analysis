"""
news_body_stats.py
기사 본문을 '저장하지 않고' 읽어서 숫자(글자 수, 키워드 수, 긍정/부정 단어 수)만 남긴다.

순서
  1) GDELT에 딱 1번 요청해서 삼성전자/SK하이닉스 기사 목록을 받는다 (브라우저 링크와 같은 요청)
  2) 제목에 회사 이름이 있는 기사 N개(기본 10개)만 고른다
  3) 각 기사 URL에 들어가기 전에 그 사이트의 robots.txt가 허용하는지 확인한다 (거부면 건너뜀)
  4) 기사 하나 읽을 때마다 5초 쉰다
  5) 본문은 메모리에서 숫자로 바꾼 뒤 바로 버린다. 파일에는 본문이 저장되지 않는다.

준비
  pip install requests pandas beautifulsoup4

실행
  python news_body_stats.py        <- 10개
  python news_body_stats.py 30     <- 30개

결과
  output/news_stats.csv  : 날짜, 제목, 언론사, URL, 숫자들 (본문 없음)
"""

import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib import robotparser

import pandas as pd
import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------- 설정
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
GDELT_QUERY = '("Samsung Electronics" OR Hynix) sourcelang:kor'
GDELT_TIMESPAN = "7d"                 # 최근 7일
TITLE_MUST = ["삼성전자", "삼전", "하이닉스", "하닉", "삼성"]
SLEEP_SEC = 5                         # 기사 사이 쉬는 시간 (초). 테스트용. 본 수집 때는 20으로
# 이용약관을 직접 읽고 '자동 수집 금지' 문구가 없다고 확인한 언론사만 여기에 넣는다.
# 비어 있으면 본문을 하나도 읽지 않고, 확인해야 할 언론사 목록만 보여주고 끝난다.
ALLOWED_DOMAINS = [
    # "example.co.kr",
]
UA = "Mozilla/5.0 (capstone research bot; contact: your-email@example.com)"
OUT = Path("output") / "news_stats.csv"

# 세고 싶은 단어 (원하는 대로 바꿔도 됨)
KEYWORDS = ["HBM", "D램", "낸드", "파운드리", "반도체", "실적", "영업이익", "주가", "엔비디아", "AI", "수출", "중국"]
# 아주 단순한 금융 긍정/부정 단어 목록 (본격 분석은 나중에 감성 모델로 교체)
POS = ["상승", "증가", "호조", "개선", "흑자", "급등", "강세", "회복", "성장", "상회", "최대", "돌파", "수혜"]
NEG = ["하락", "감소", "부진", "악화", "적자", "급락", "약세", "우려", "둔화", "하회", "손실", "위기", "쇼크"]

# 한국 언론사들이 본문에 자주 쓰는 위치
BODY_SELECTORS = [
    "[itemprop=articleBody]", "#article-view-content-div", "#articleBody", "#articleBodyContents",
    "#newsct_article", "#dic_area", ".article_body", ".article-body", ".news_body", ".view_con",
    "#news_body_area", ".article_txt", ".story-news", "article",
]


# ---------------------------------------------------------------- 1) 기사 목록 (GDELT 1번 호출)
def get_article_list():
    params = {"query": GDELT_QUERY, "mode": "artlist", "format": "json",
              "maxrecords": 250, "timespan": GDELT_TIMESPAN, "sort": "datedesc"}
    r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params,
                     headers={"User-Agent": UA}, timeout=60)
    if r.status_code != 200 or "limit requests" in r.text.lower():
        sys.exit(f"[GDELT 거절] HTTP {r.status_code}: {r.text[:200]}\n  몇 분 뒤 다시 실행하세요.")
    arts = r.json().get("articles", []) if r.text.strip() else []
    df = pd.DataFrame(arts)
    if df.empty:
        sys.exit("GDELT에서 기사를 못 받았습니다.")
    df = df.drop_duplicates("url")
    df = df[df["title"].fillna("").str.contains("|".join(TITLE_MUST))]
    print(f"GDELT 기사 {len(arts)}건 중 제목에 회사 이름 있는 기사 {len(df)}건")
    return df


# ---------------------------------------------------------------- 2) robots.txt 확인
_robots = {}


def allowed(url):
    p = urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = robotparser.RobotFileParser()
        try:
            r = requests.get(base + "/robots.txt", headers={"User-Agent": UA}, timeout=15)
            rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        except requests.RequestException:
            rp.parse([])          # robots.txt가 없으면 제한 없음으로 본다
        _robots[base] = rp
    return _robots[base].can_fetch(UA, url)


def wait_sec(url):
    """사이트가 robots.txt에 Crawl-delay(요청 간격)를 적어뒀으면 그걸 따르고, 없으면 SLEEP_SEC."""
    p = urlparse(url)
    rp = _robots.get(f"{p.scheme}://{p.netloc}")
    d = rp.crawl_delay(UA) if rp else None
    return max(SLEEP_SEC, float(d)) if d else SLEEP_SEC


# ---------------------------------------------------------------- 3) 본문 읽기 (저장 안 함)
def read_body(url):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
    r.raise_for_status()
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding          # 한글 깨짐 방지
    soup = BeautifulSoup(r.text, "html.parser")
    for t in soup(["script", "style", "noscript", "iframe", "figure", "figcaption"]):
        t.decompose()
    for sel in BODY_SELECTORS:
        node = soup.select_one(sel)
        if node:
            text = node.get_text(" ", strip=True)
            if len(text) > 200:
                return text, sel
    # 못 찾으면: <p> 글을 다 이어 붙인 것
    text = " ".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
    return text, "p태그"


def to_numbers(text):
    """본문 -> 숫자만. 본문 자체는 돌려주지 않는다."""
    nums = {
        "글자수": len(text),
        "문장수": len(re.findall(r"[.!?다]\s", text)) + 1,
        "삼성_언급": text.count("삼성"),            # '삼성전자'도 여기 포함됨
        "하이닉스_언급": text.count("하이닉스"),
    }
    for k in KEYWORDS:
        nums[f"kw_{k}"] = text.count(k)
    pos = sum(text.count(w) for w in POS)
    neg = sum(text.count(w) for w in NEG)
    nums["긍정단어"] = pos
    nums["부정단어"] = neg
    nums["감성점수"] = round((pos - neg) / (pos + neg), 3) if pos + neg else 0.0   # -1 ~ +1
    return nums


# ---------------------------------------------------------------- 실행
def main():
    df = get_article_list()
    if not ALLOWED_DOMAINS:
        print("\n[멈춤] ALLOWED_DOMAINS가 비어 있습니다. 본문은 하나도 읽지 않았습니다.")
        print("아래 언론사 사이트의 '이용약관'을 열어 '자동', '크롤링', '수집', '로봇' 같은 단어를 찾아보세요.")
        print("금지 문구가 없는 곳만 파일 위쪽 ALLOWED_DOMAINS에 넣고 다시 실행하세요.\n")
        print(df["domain"].value_counts().to_string())
        return
    df = df[df["domain"].isin(ALLOWED_DOMAINS)].head(N)
    print(f"약관 확인한 언론사 기사 중 {len(df)}개 사용")
    if df.empty:
        sys.exit("ALLOWED_DOMAINS에 있는 언론사의 기사가 이번 목록에 없습니다.")
    rows = []
    for i, a in enumerate(df.itertuples(), 1):
        row = {"date": str(a.seendate)[:8], "title": a.title, "domain": a.domain, "url": a.url}
        try:
            if a.domain not in ALLOWED_DOMAINS:
                row["상태"] = "약관 미확인(건너뜀)"
            elif not allowed(a.url):
                row["상태"] = "robots 거부(건너뜀)"
            else:
                text, where = read_body(a.url)
                row.update(to_numbers(text))
                row["상태"] = f"성공({where})"
                del text                                # 본문 버림
                time.sleep(wait_sec(a.url))
        except Exception as e:
            row["상태"] = f"실패({e.__class__.__name__})"
            time.sleep(SLEEP_SEC)
        print(f"[{i}/{len(df)}] {row['상태']:<28} 글자수 {row.get('글자수', '-'):>6}  "
              f"감성 {row.get('감성점수', '-'):>6}  {a.title[:40]}")
        rows.append(row)

    out = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"\n저장: {OUT}  (본문은 저장 안 됨, 숫자만)")
    print("상태 요약:", out["상태"].str.extract(r"^(\w+)")[0].value_counts().to_dict())
    print("\n[확인] 글자수가 300 미만이면 본문을 제대로 못 찾은 것일 수 있습니다.")


if __name__ == "__main__":
    main()
