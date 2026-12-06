"""
news_body_stats.py
embed_news.py 가 가져다 쓰는 수집 규칙 모음 (직접 실행하지 않음). 본문은 저장하지 않는다.

  - robots.txt 확인 (allowed), 요청 간격 (wait_sec: Crawl-delay 또는 SLEEP_SEC초)
  - 언론사 이용약관 자동 검사 (check_terms: 허용/금지/확인불가 + 근거 문장)
  - 언론사별 판단 기록 (load_decisions, save_decision)
  - 본문 위치 (BODY_SELECTORS), 연락처를 밝힌 User-Agent (UA)

준비
  pip install requests pandas beautifulsoup4
  환경변수 CONTACT_EMAIL 설정 (코드에 직접 쓰지 말 것)

결과
  data/crawl/terms_decisions.csv : 언론사별 약관 자동판정, 근거 문장, 사용 여부(y/n), 확인 일시
                               (한 번 판단한 언론사는 다시 안 물어봄. 바꾸려면 그 줄을 지우면 됨)
"""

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
SLEEP_SEC = 5                         # 기사 사이 쉬는 시간 (초)
# 이용약관 자동 검사
#   각 언론사 첫 화면에서 '이용약관' 링크를 찾아 열고, 자동 수집을 금지하는 문장이 있는지 찾는다.
#   - 금지 문장이 있음            -> 그 언론사는 건너뜀
#   - 약관 페이지를 못 찾거나 못 읽음 -> 확인 불가이므로 역시 건너뜀 (안전한 쪽)
#   - 약관을 읽었고 금지 문장이 없음  -> 사용
#   결과는 data/crawl/terms_decisions.csv 에 남는다 (어떤 문장 때문에 막았는지 포함).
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
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import CRAWL

# 한국 언론사들이 본문에 자주 쓰는 위치
BODY_SELECTORS = [
    "[itemprop=articleBody]", "#article-view-content-div", "#articleBody", "#articleBodyContents",
    "#newsct_article", "#dic_area", ".article_body", ".article-body", ".news_body", ".view_con",
    "#news_body_area", ".article_txt", ".story-news", "article",
]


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


# ---------------------------------------------------------------- 2-2) 언론사별 판단 기록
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
