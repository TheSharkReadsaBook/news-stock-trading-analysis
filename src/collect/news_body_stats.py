"""
news_body_stats.py
기사 본문을 '저장하지 않고' 읽어서 숫자(글자 수, 키워드 수, 긍정/부정 단어 수)만 남긴다.

순서
  1) GDELT에 딱 1번 요청해서 삼성전자/SK하이닉스 기사 목록을 받는다 (브라우저 링크와 같은 요청)
  2) 제목에 회사 이름이 있는 기사만 남긴다
  3) 언론사마다 이용약관을 자동으로 찾아 읽고 (허용/금지/확인불가 + 근거 문장),
     그걸 화면에 보여준 뒤 사용자가 y/n으로 최종 결정한다. 답은 data/crawl/terms_decisions.csv에 쌓인다.
  4) 남은 언론사 기사 N개(기본 10개)를 고르고, 각 URL이 robots.txt로 허용되는지 확인한다 (거부면 건너뜀)
  5) 요청 사이마다 SLEEP_SEC초 쉰다
  6) 본문은 메모리에서 숫자로 바꾼 뒤 바로 버린다. 파일에는 본문이 저장되지 않는다.

준비
  pip install requests pandas beautifulsoup4

실행
  python src/collect/news_body_stats.py        <- 10개
  python src/collect/news_body_stats.py 30     <- 30개

결과
  data/crawl/terms_decisions.csv : 언론사별 약관 자동판정, 근거 문장, 내가 답한 y/n, 확인 일시
                               (한 번 답한 언론사는 다시 안 물어봄. 바꾸려면 그 줄을 지우면 됨)
  data/crawl/news_stats.csv  : 날짜, 제목, 언론사, URL, 숫자들 (본문 없음)
"""

import json
import os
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
# (embed_news.py가 이 파일을 불러갈 때 '--input' 같은 인자가 들어와도 오류 나지 않게 숫자일 때만 사용)
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 10
GDELT_QUERY = '("Samsung Electronics" OR Hynix) sourcelang:kor'
GDELT_TIMESPAN = "7d"                 # 최근 7일
TITLE_MUST = ["삼성전자", "삼전", "하이닉스", "하닉", "삼성"]
SLEEP_SEC = 5                         # 기사 사이 쉬는 시간 (초). 테스트용. 본 수집 때는 20으로
# 이용약관 자동 검사
#   각 언론사 첫 화면에서 '이용약관' 링크를 찾아 열고, 자동 수집을 금지하는 문장이 있는지 찾는다.
#   - 금지 문장이 있음            -> 그 언론사는 건너뜀
#   - 약관 페이지를 못 찾거나 못 읽음 -> 확인 불가이므로 역시 건너뜀 (안전한 쪽)
#   - 약관을 읽었고 금지 문장이 없음  -> 사용
#   결과는 data/crawl/terms_check.csv 에 남는다 (어떤 문장 때문에 막았는지 포함).
# 자동 검사가 틀렸다고 직접 확인한 경우에만 아래 두 목록을 쓴다.
MANUAL_ALLOW = []      # 약관을 직접 읽고 괜찮다고 확인한 도메인
MANUAL_BLOCK = []      # 직접 읽고 금지라고 확인한 도메인
# '자동/프로그램/로봇/크롤링...' 과 '수집/복제/추출/접근...' 이 가까이(40자 이내) 같이 나오면 금지로 본다
BAN_PATTERN = re.compile(
    r"(자동화|자동으로|자동\s*수집|프로그램|로봇|봇|크롤|스크랩|스크래핑|스파이더|매크로|기계적)"
    r".{0,40}?(수집|복제|추출|접근|긁어|저장)"
    r"|(수집|복제|추출).{0,40}?(자동화|프로그램|로봇|크롤|스크래핑|스파이더|매크로)"
    r"|crawl|scrap|spider|robot", re.I)
TERMS_LINK_WORDS = ["이용약관", "서비스약관", "서비스 약관", "회원약관", "약관"]
# 언론사 서버에 남는 '이름표'. 연락처는 꼭 실제 이메일로 (아래 CONTACT_EMAIL 또는 환경변수 CONTACT_EMAIL)
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "여기에_실제_이메일")
if "@" not in CONTACT_EMAIL:
    sys.exit("[멈춤] 연락처 이메일이 없습니다.\n"
             "  news_body_stats.py 위쪽의 CONTACT_EMAIL = \"여기에_실제_이메일\" 을 실제 이메일로 바꾸거나\n"
             "  PowerShell:  $env:CONTACT_EMAIL=\"내이메일@학교.ac.kr\"  로 설정한 뒤 다시 실행하세요.\n"
             "  (언론사가 문제를 느끼면 연락할 수 있게 밝혀 두는 것이 선의의 수집 표시입니다)")
UA = f"Mozilla/5.0 (capstone research bot; contact: {CONTACT_EMAIL})"
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import RAW, CRAWL
OUT = CRAWL / "news_stats.csv"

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
LIST_CSV = RAW / "gdelt_list.csv"     # 브라우저에서 받은 기사 목록 CSV (있으면 GDELT를 안 부름)
LIST_FILE = RAW / "gdelt_list.json"   # 브라우저에서 저장한 기사 목록 JSON (있으면 GDELT를 안 부름)
BROWSER_LINK = ("https://api.gdeltproject.org/api/v2/doc/doc?query=(%22Samsung%20Electronics%22%20OR%20Hynix)"
                "%20sourcelang:kor&mode=artlist&format=csv&maxrecords=250&timespan=7d&sort=datedesc")


def get_article_list():
    if LIST_CSV.exists():
        print(f"브라우저에서 받은 {LIST_CSV} 를 사용합니다 (GDELT 호출 안 함)")
        c = pd.read_csv(LIST_CSV, encoding="utf-8-sig")
        c.columns = [x.strip().lower() for x in c.columns]
        url_col = next((x for x in c.columns if x == "url"), None)
        title_col = next((x for x in c.columns if "title" in x), None)
        date_col = next((x for x in c.columns if "date" in x), None)
        if not url_col or not title_col:
            sys.exit(f"{LIST_CSV}에서 URL/제목 열을 못 찾았습니다. 열 이름: {list(c.columns)}")
        arts = [{"url": r[url_col], "title": r[title_col],
                 "seendate": str(r[date_col]) if date_col else "",
                 "domain": urlparse(str(r[url_col])).netloc.removeprefix("www.")}
                for _, r in c.iterrows()]
    elif LIST_FILE.exists():
        print(f"브라우저에서 저장한 {LIST_FILE} 를 사용합니다 (GDELT 호출 안 함)")
        arts = json.loads(LIST_FILE.read_text(encoding="utf-8-sig")).get("articles", [])
    else:
        params = {"query": GDELT_QUERY, "mode": "artlist", "format": "json",
                  "maxrecords": 250, "timespan": GDELT_TIMESPAN, "sort": "datedesc"}
        for wait in [60, 120, 0]:
            r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc", params=params,
                             headers={"User-Agent": UA}, timeout=60)
            if r.status_code == 200 and "limit requests" not in r.text.lower():
                break
            if wait:
                print(f"GDELT 호출 제한(HTTP {r.status_code}) -> {wait}초 기다렸다 다시")
                time.sleep(wait)
        else:
            sys.exit("\n[GDELT 거절] 파이썬 요청이 계속 막힙니다. 브라우저로 받아서 쓰세요:\n"
                     f"  1) 이 주소를 크롬에서 엽니다:\n     {BROWSER_LINK}\n"
                     f"  2) 받은 파일을 이 코드와 같은 폴더에 '{LIST_CSV}' 이름으로 저장\n"
                     "  3) 다시 python src/collect/news_body_stats.py")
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


# ---------------------------------------------------------------- 2-1) 이용약관 자동 검사
def fetch_soup(url):
    r = requests.get(url, headers={"User-Agent": UA}, timeout=20)
    r.raise_for_status()
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding
    return BeautifulSoup(r.text, "html.parser"), r.url


def check_terms(domain):
    """반환: (결과, 약관URL, 걸린 문장)  결과는 '허용' / '금지' / '확인불가'"""
    if domain in MANUAL_BLOCK:
        return "금지", "", "직접 확인(MANUAL_BLOCK)"
    if domain in MANUAL_ALLOW:
        return "허용", "", "직접 확인(MANUAL_ALLOW)"

    # 1) 첫 화면에서 약관 링크 찾기
    home, terms_url = None, None
    for base in (f"https://{domain}", f"https://www.{domain}"):
        try:
            if not allowed(base + "/"):
                continue
            home, home_url = fetch_soup(base + "/")
            break
        except Exception:
            time.sleep(2)
    if home is None:
        return "확인불가", "", "첫 화면을 못 엶"
    links = [(a.get_text(" ", strip=True), a.get("href", "")) for a in home.find_all("a")]
    for word in TERMS_LINK_WORDS:
        for text, href in links:
            if word in text and "개인정보" not in text and href and not href.startswith(("javascript", "#")):
                terms_url = requests.compat.urljoin(home_url, href)
                break
        if terms_url:
            break
    if not terms_url:
        return "확인불가", "", "약관 링크를 못 찾음"

    # 2) 약관 읽고 금지 문장 찾기
    time.sleep(SLEEP_SEC)
    try:
        if not allowed(terms_url):
            return "확인불가", terms_url, "약관 페이지가 robots.txt로 막힘"
        soup, _ = fetch_soup(terms_url)
    except Exception as e:
        return "확인불가", terms_url, f"약관 페이지 오류({e.__class__.__name__})"
    text = soup.get_text(" ", strip=True)
    if len(text) < 500 or "약관" not in text:
        return "확인불가", terms_url, "약관 내용을 못 읽음(이미지·팝업일 수 있음)"
    hits = []
    for m in BAN_PATTERN.finditer(text):
        ctx = text[max(0, m.start() - 40): m.end() + 40]
        # '쿠키 등 자동으로 수집되는 정보'처럼 개인정보 이야기는 크롤링 금지가 아니므로 제외
        if re.search(r"쿠키|cookie|개인정보|IP\s*주소|접속\s*기록|접속\s*로그", ctx, re.I):
            continue
        hits.append(ctx)
    if hits:
        return "금지", terms_url, " || ".join(hits[:3])
    return "허용", terms_url, ""


# ---------------------------------------------------------------- 2-2) 사람이 최종 확인 (y/n)
DECISIONS = CRAWL / "terms_decisions.csv"   # 한 번 답한 언론사는 다음 실행 때 다시 안 물어봄


def load_decisions():
    if DECISIONS.exists():
        d = pd.read_csv(DECISIONS, dtype=str)
        return dict(zip(d["domain"], d["사용"]))
    return {}


def save_decision(domain, auto, url, why, use):
    DECISIONS.parent.mkdir(exist_ok=True)
    row = pd.DataFrame([{"domain": domain, "자동판정": auto, "약관URL": url, "근거": why,
                         "사용": use, "확인일시": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}])
    row.to_csv(DECISIONS, mode="a", header=not DECISIONS.exists(), index=False, encoding="utf-8-sig")


def ask_user(domain, auto, url, why):
    """자동 판정과 근거를 보여주고 y/n을 받는다. Enter만 치면 자동 판정을 따른다."""
    default = "y" if auto == "허용" else "n"
    print("\n" + "-" * 70)
    print(f"언론사: {domain}")
    print(f"자동판정: {auto}")
    print(f"약관 주소: {url or '(못 찾음)'}   <- 브라우저로 열어 직접 읽어보세요")
    if why:
        print("근거:")
        for h in why.split(" || "):
            print(f"   … {h} …")
    while True:
        ans = input(f"이 언론사 기사 본문을 분석에 쓸까요? (y/n, Enter={default}): ").strip().lower() or default
        if ans in ("y", "n"):
            return ans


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

    # 기사가 많은 언론사부터 약관 검사. 허용된 언론사 기사가 N개 모이면 검사 멈춤
    print("\n[이용약관 검사] 자동으로 약관을 찾아 읽은 뒤, 언론사마다 y/n으로 최종 확인합니다.")
    decided = load_decisions()
    ok_domains = []
    for dom, cnt in df["domain"].value_counts().items():
        if dom in decided:
            print(f"  이전에 답함: {dom} -> {decided[dom]}")
            use = decided[dom]
        else:
            auto, url, why = check_terms(dom)
            use = ask_user(dom, auto, url, why)
            save_decision(dom, auto, url, why, use)
            time.sleep(SLEEP_SEC)
        if use == "y":
            ok_domains.append(dom)
        if df["domain"].isin(ok_domains).sum() >= N:
            break
    print(f"\n  -> 언론사별 판단 기록: {DECISIONS}")

    df = df[df["domain"].isin(ok_domains)].head(N)
    if df.empty:
        sys.exit(f"\n사용하기로 한 언론사가 없습니다. 판단을 바꾸려면 {DECISIONS} 에서 해당 줄을 지우고 다시 실행하세요.")
    print(f"\n허용된 언론사 기사 {len(df)}개의 본문을 읽습니다.\n")
    rows = []
    for i, a in enumerate(df.itertuples(), 1):
        d = re.sub(r"\D", "", str(a.seendate))[:8]          # 20261118 / 2026-11-18 둘 다 처리
        row = {"date": f"{d[:4]}-{d[4:6]}-{d[6:]}" if len(d) == 8 else "",
               "title": a.title, "domain": a.domain, "url": a.url}
        try:
            if not allowed(a.url):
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
