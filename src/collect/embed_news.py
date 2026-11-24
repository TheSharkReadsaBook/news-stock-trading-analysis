"""
embed_news.py
기사 URL 목록(CSV)을 받아 기사마다
  1) 언론사 이용약관 확인(y/n) + robots.txt 확인   <- news_body_stats.py 의 기능을 그대로 사용
  2) 기사 제목에 삼성전자/하이닉스가 있는지 확인 (없으면 건너뜀: 삼성 라이온즈 같은 기사 제거)
  3) 본문만 뽑아 정리 (기자 이름, 이메일, '무단전재 금지', 사진 설명 등 제거) -> 문장으로 나눔
  4) 세 모델로 수치화
       KR-FinBert-SC : 금융 감성 확률 (제목 1개 + 본문 문장 평균)
       KOTE          : 감정 44개 확률 (본문 문장 평균)
       KF-DeBERTa    : 768차원 문장 임베딩 (본문 문장 평균)
  5) 본문은 버리고 숫자만 CSV에 저장

준비
  pip install requests pandas beautifulsoup4 torch transformers sentencepiece
  news_body_stats.py 를 이 파일과 같은 폴더에 둔다 (약관·robots 확인 기능을 가져다 씀)
  처음 실행 때 모델 3개(합계 약 1~2GB)를 자동으로 내려받는다.

실행
  python src/collect/embed_news.py                         <- data/raw 의 최신 bq-results-*.json 에서 성공 10건까지 (테스트)
  python src/collect/embed_news.py --n 200                 <- 200건
  python src/collect/embed_news.py --input gdelt_list.csv  <- 다른 URL 목록 (url 열만 있으면 됨)

결과 (이어서 실행하면 이미 한 URL은 건너뜀)
  data/crawl/news_scores.csv     : URL, 날짜, 언론사, 제목, 상태, FinBert 확률, KOTE 감정 44개
  data/crawl/news_kfdeberta.csv  : URL + KF-DeBERTa 768차원
  data/crawl/news_log.csv        : 건너뛴 기사와 이유 (robots 거부, 제목에 회사 없음, 본문 못 찾음 등)
"""

import argparse
import html
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

import news_body_stats as nbs   # allowed, wait_sec, check_terms, ask_user, load_decisions, save_decision, UA

# ---------------------------------------------------------------- 설정
# 제목에서 회사를 알아보는 패턴 (별명 포함: 21만전자, 삼전닉스, 하닉, SK닉스, 20만닉스 …)
SAMSUNG_RE = r"삼성전자|삼전|\d+\s*만\s*전자|Samsung\s*Elec"
HYNIX_RE = r"하이닉스|하닉|(?<!피)닉스|hynix|Hynix|HYNIX"
TITLE_RE = f"(?:{SAMSUNG_RE})|(?:{HYNIX_RE})"
TITLE_MUST = TITLE_RE   # (예전 이름 호환)
MAX_SENT = 40            # 기사당 최대 문장 수 (너무 긴 기사는 앞 40문장)
MIN_SENT_LEN = 10        # 이보다 짧은 문장은 버림
MAX_TOKENS = 256         # 문장 1개 최대 토큰
BATCH = 16
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import RAW, CRAWL
SCORES = CRAWL / "news_scores.csv"
LOG = CRAWL / "news_log.csv"          # 건너뛴 기사 기록 (URL, 상태)
EMB = CRAWL / "news_kfdeberta.csv"

# 약관 자동판정 처리 (묻지 않음)
#   '금지'     -> 항상 제외
#   '확인불가' -> USE_UNVERIFIED = True 면 사용, False 면 아래 규칙
#   '허용'     -> AUTO_ACCEPT_ALLOWED = True 면 바로 사용, False 면 y/n 물어봄
USE_UNVERIFIED = True
AUTO_ACCEPT_ALLOWED = True

M_FINBERT = "snunlp/KR-FinBert-SC"
M_KOTE = "searle-j/kote_for_easygoing_people"
M_KFDEB = "kakaobank/kf-deberta-base"

# KOTE 감정 이름 (Hugging Face searle-j/kote 데이터셋의 _LABELS 순서)
# 모델 설정에 이름이 없을 때만 사용한다.
KOTE_LABELS = ["불평/불만", "환영/호의", "감동/감탄", "지긋지긋", "고마움", "슬픔", "화남/분노", "존경", "기대감",
               "우쭐댐/무시함", "안타까움/실망", "비장함", "의심/불신", "뿌듯함", "편안/쾌적", "신기함/관심", "아껴주는",
               "부끄러움", "공포/무서움", "절망", "한심함", "역겨움/징그러움", "짜증", "어이없음", "없음",
               "패배/자기혐오", "귀찮음", "힘듦/지침", "즐거움/신남", "깨달음", "죄책감", "증오/혐오",
               "흐뭇함(귀여움/예쁨)", "당황/난처", "경악", "부담/안_내킴", "서러움", "재미없음", "불쌍함/연민",
               "놀람", "행복", "불안/걱정", "기쁨", "안심/신뢰"]

# 본문 정리용 패턴 (한국 언론 기사에 흔한 군더더기)
CLEAN_PATTERNS = [
    r"\[[^\]]{0,40}=[^\]]{0,40}\]",                 # [서울=뉴시스]
    r"\([^)]{0,30}=[^)]{0,30}\)",                   # (서울=연합뉴스)
    r"[가-힣]{2,4}\s*(기자|특파원|인턴기자)\s*=?",     # 홍길동 기자 =
    r"\S+@\S+\.\S+",                                # 이메일
    r"\(사진\s*=?[^)]{0,40}\)|\[사진[^\]]{0,40}\]",   # (사진=삼성전자 제공)
    r"(저작권자|Copyright|ⓒ|©)[^.\n]{0,80}",          # 저작권 문구
    r"무단\s*전재[^.\n]{0,40}(금지)?",
    r"재배포\s*금지",
    r"▶[^\n]{0,100}",                               # ▶ 관련 기사
    r"https?://\S+",
]


# ---------------------------------------------------------------- 기사 읽기 (저장 안 함)
def fetch_article(url):
    r = requests.get(url, headers={"User-Agent": nbs.UA}, timeout=20)
    r.raise_for_status()
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding
    soup = BeautifulSoup(r.text, "html.parser")
    og = soup.find("meta", property="og:title")
    title = (og.get("content") if og and og.get("content") else
             (soup.title.get_text(" ", strip=True) if soup.title else "")).strip()
    for t in soup(["script", "style", "noscript", "iframe", "figure", "figcaption", "aside", "nav", "footer"]):
        t.decompose()
    body = ""
    for sel in nbs.BODY_SELECTORS:
        node = soup.select_one(sel)
        if node:
            txt = node.get_text("\n", strip=True)
            if len(txt) > 200:
                body = txt
                break
    if not body:
        body = "\n".join(p.get_text(" ", strip=True) for p in soup.find_all("p"))
    return title, body


def clean_and_split(body):
    text = body
    for p in CLEAN_PATTERNS:
        text = re.sub(p, " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text)]
    sents = [s for s in sents if len(s) >= MIN_SENT_LEN]
    return sents[:MAX_SENT]


# ---------------------------------------------------------------- 모델
class Models:
    def __init__(self):
        try:
            import torch
            from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        except ImportError:
            sys.exit("pip install torch transformers sentencepiece 를 먼저 하세요.")
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"모델 불러오는 중 (장치: {self.dev}). 처음엔 다운로드 때문에 몇 분 걸립니다.")

        def load_clf(name):
            tok = AutoTokenizer.from_pretrained(name)
            m = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()
            return tok, m

        self.fb_tok, self.fb = load_clf(M_FINBERT)
        self.fb_labels = self._labels(self.fb, None)
        self.ko_tok, self.ko = load_clf(M_KOTE)
        self.ko_labels = self._labels(self.ko, KOTE_LABELS)
        self.kf_tok = AutoTokenizer.from_pretrained(M_KFDEB)
        self.kf = AutoModel.from_pretrained(M_KFDEB).to(self.dev).eval()
        print(f"  FinBert 라벨: {self.fb_labels}")
        print(f"  KOTE 라벨 {len(self.ko_labels)}개 (앞 5개: {self.ko_labels[:5]})")
        print(f"  KF-DeBERTa 차원: {self.kf.config.hidden_size}")

    @staticmethod
    def _labels(model, fallback):
        id2 = model.config.id2label
        names = [str(id2[i]) for i in range(len(id2))]
        if all(n.upper().startswith("LABEL_") for n in names):
            if fallback and len(fallback) == len(names):
                return list(fallback)
            print(f"  [주의] {model.name_or_path} 라벨 이름이 없어 번호로 저장합니다: {names[:3]}…")
        return names

    def _batches(self, texts):
        for i in range(0, len(texts), BATCH):
            yield texts[i:i + BATCH]

    def _logits(self, tok, model, texts):
        out = []
        with self.torch.no_grad():
            for b in self._batches(texts):
                enc = tok(b, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(self.dev)
                out.append(model(**enc).logits.float().cpu())
        return self.torch.cat(out)

    def finbert(self, texts):          # 감성: 하나만 고르는 분류 -> softmax
        return self._logits(self.fb_tok, self.fb, texts).softmax(-1).mean(0).tolist()

    def kote(self, texts):             # 감정: 여러 개가 동시에 가능 -> sigmoid
        return self._logits(self.ko_tok, self.ko, texts).sigmoid().mean(0).tolist()

    def kfdeberta(self, texts):        # 임베딩: 토큰 벡터 평균(mean pooling) -> 문장 평균
        vecs = []
        with self.torch.no_grad():
            for b in self._batches(texts):
                enc = self.kf_tok(b, padding=True, truncation=True, max_length=MAX_TOKENS,
                                  return_tensors="pt").to(self.dev)
                h = self.kf(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(((h * mask).sum(1) / mask.sum(1)).float().cpu())
        return self.torch.cat(vecs).mean(0).tolist()


# ---------------------------------------------------------------- 저장 (한 건씩 바로 추가 -> 중간에 꺼져도 안전)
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


def append_row(path, row):
    """한 줄 추가. 새 칸이 생기면 파일 전체 칸을 맞춰서 다시 쓴다 (칸 수 어긋남 방지)."""
    import csv
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        pd.DataFrame([row]).to_csv(path, index=False, encoding="utf-8-sig")
        return
    with open(path, encoding="utf-8-sig", newline="") as f:
        head = next(csv.reader(f), [])
    if set(row) - set(head):
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        cols = head + [c for c in row if c not in head]
        pd.concat([old, pd.DataFrame([row]).astype(str)], ignore_index=True).reindex(columns=cols).to_csv(
            path, index=False, encoding="utf-8-sig")
    else:
        pd.DataFrame([row]).reindex(columns=head).to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")


def done_urls():
    for p in (SCORES, LOG):
        repair_csv(p)
    """이미 처리한 URL. 단, 예전에 '제목에 회사 없음'으로 건너뛴 기사는 패턴이 바뀌었으니 다시 시도한다."""
    done = set()
    if SCORES.exists():
        done |= set(pd.read_csv(SCORES, usecols=["url"])["url"])
    if LOG.exists():
        lg = pd.read_csv(LOG, usecols=["url", "상태"])
        done |= set(lg.loc[lg["상태"] != "제목에 회사 없음", "url"])
    return done


# ---------------------------------------------------------------- 진행 상황 출력
def step(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def nap(sec):
    step(f"    {sec:.0f}초 쉬는 중 (서버 부담 줄이기)")
    time.sleep(sec)


# ---------------------------------------------------------------- 입력 읽기 (CSV / JSON)
def read_input(path):
    """BigQuery에서 받은 CSV나 JSON(한 줄에 하나씩 또는 배열) 모두 읽는다. 날짜·시각은 글자로 유지."""
    p = Path(path)
    if not p.exists() and (RAW / p.name).exists():
        p = RAW / p.name                                   # 이름만 주면 data/raw 에서 찾음
    if not p.exists():
        sys.exit(f"[오류] 파일 없음: {path}  (data/raw 에 넣고 파일 이름만 줘도 됩니다)")
    keep_str = {"DATE": str, "pubts": str, "date": str}
    if p.suffix.lower() in (".json", ".jsonl", ".ndjson"):
        with open(p, encoding="utf-8-sig") as f:
            first = f.read(1024).lstrip()[:1]
        if first == "[":
            df = pd.read_json(p, dtype=keep_str, encoding="utf-8-sig", convert_dates=False, keep_default_dates=False)              # 전체가 [ ... ] 배열
        else:
            df = pd.read_json(p, lines=True, dtype=keep_str, encoding="utf-8-sig", convert_dates=False, keep_default_dates=False)  # 한 줄에 하나씩 (JSONL)
    else:
        df = pd.read_csv(p, dtype=keep_str)
    print(f"입력 {p.name}: {len(df):,}행, 칸 {list(df.columns)}")
    return df


# ---------------------------------------------------------------- 하루치 상한 / 장 전만
def approx_window(ts):
    """한국시간 -> (거래일, 'pre'|'intra'). 주말만 건너뛰는 근사 (공휴일은 build_panel.py 가 정확히 다시 배정)."""
    t = ts
    hm = t.hour * 100 + t.minute
    if t.weekday() < 5 and 900 < hm <= 1530:
        return t.date(), "intra"
    d = t.normalize()
    if t.weekday() < 5 and hm <= 900:
        return d.date(), "pre"
    d = d + pd.Timedelta(days=1)                       # 15:30 이후 또는 주말 -> 다음 평일 장 전
    while d.weekday() >= 5:
        d = d + pd.Timedelta(days=1)
    return d.date(), "pre"


def select_per_day(src, cols, cap, pre_only):
    import hashlib
    tcol, dcol = cols.get("title"), cols.get("date")
    if not tcol or not dcol:
        print("[주의] --cap/--pre-only 는 입력 파일에 title, DATE 열이 있어야 합니다. 건너뜀.")
        return src
    s = src.copy()
    s["_title"] = s[tcol].fillna("").astype(str).map(html.unescape)
    ts = pd.to_datetime(s[dcol].astype(str).str.replace(r"\D", "", regex=True).str[:14],
                        format="%Y%m%d%H%M%S", errors="coerce", utc=True).dt.tz_convert("Asia/Seoul")
    s = s[ts.notna()]
    ts = ts[ts.notna()]
    w = [approx_window(t) for t in ts]
    s["_day"], s["_win"] = [x[0] for x in w], [x[1] for x in w]
    s["_comp"] = np.where(s["_title"].str.contains(SAMSUNG_RE, regex=True), "삼성전자",
                          np.where(s["_title"].str.contains(HYNIX_RE, regex=True), "SK하이닉스", "기타"))
    n0 = len(s)
    if pre_only:
        s = s[s["_win"] == "pre"]
    if cap > 0:
        # url 로 정해지는 고정 순서 -> 다시 실행해도 같은 기사가 뽑혀서 이어하기가 꼬이지 않음
        s["_key"] = s["url"].map(lambda u: hashlib.md5(str(u).encode()).hexdigest())
        s = s.sort_values("_key").groupby(["_comp", "_day", "_win"], group_keys=False).head(cap)
    groups = s.groupby(["_comp", "_day", "_win"]).ngroups
    print(f"하루치 선택{' (장 전만)' if pre_only else ''}{f', 회사x날짜x시간대마다 최대 {cap}건' if cap else ''}: "
          f"{n0:,} -> {len(s):,}개  ({groups}개 묶음, {s['_day'].min()} ~ {s['_day'].max()})")
    return s.drop(columns=[c for c in s.columns if c.startswith("_")])


# ---------------------------------------------------------------- 실행
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None,
                    help="기사 목록 파일. 안 주면 data/raw 의 가장 최근 bq-results-*.json/csv")
    ap.add_argument("--n", type=int, default=10, help="성공(점수 계산)한 기사 수가 이만큼 되면 멈춤")
    ap.add_argument("--days", type=int, default=0,
                    help="최근 며칠 치 기사만 (GDELT 발견 시각 기준, 한국 시간). 0 = 전체")
    ap.add_argument("--cap", type=int, default=0,
                    help="회사 x 거래일 x 시간대(장전/장중)마다 최대 몇 건만 수집. 0 = 제한 없음")
    ap.add_argument("--pre-only", action="store_true", help="장 전 기사(전날 15:30 ~ 당일 09:00)만 수집")
    args = ap.parse_args()
    if args.input is None:
        cands = sorted(list(RAW.glob("bq-results-*.json")) + list(RAW.glob("bq-results-*.csv")),
                       key=lambda f: f.stat().st_mtime)
        if not cands:
            sys.exit("[오류] data/raw 에 bq-results-*.json 이 없습니다. 넣거나 --input 으로 지정하세요.")
        args.input = str(cands[-1])

    src = read_input(args.input)
    cols = {c.lower(): c for c in src.columns}
    if "url" not in cols:
        sys.exit(f"{args.input}에 url 열이 없습니다. 열: {list(src.columns)}")
    src = src.rename(columns={cols["url"]: "url"}).drop_duplicates("url")
    date_col = cols.get("date") or cols.get("seendate")
    src["domain"] = src["url"].map(lambda u: urlparse(str(u)).netloc.removeprefix("www."))
    if args.days > 0:
        dcol = cols.get("date")
        if not dcol:
            sys.exit("--days 를 쓰려면 입력 파일에 DATE 열이 있어야 합니다.")
        seen = pd.to_datetime(src[dcol].astype(str).str.replace(r"\D", "", regex=True).str[:14],
                              format="%Y%m%d%H%M%S", errors="coerce", utc=True)
        seen = seen.dt.tz_convert("Asia/Seoul")
        since = seen.max() - pd.Timedelta(days=args.days)
        n0 = len(src)
        src = src[seen >= since]
        print(f"최근 {args.days}일만: {since:%Y-%m-%d %H:%M} 이후  ({n0:,} -> {len(src):,}개)")

    if args.cap > 0 or args.pre_only:
        src = select_per_day(src, cols, args.cap, args.pre_only)

    skip = done_urls()
    src = src[~src["url"].isin(skip)]

    # 접속하기 전에 거르기 (거른 기사에는 아예 접속하지 않음)
    n0 = len(src)
    title_col = cols.get("title") or cols.get("page_title")
    if title_col:
        # 입력 CSV에 제목이 있으면: 제목에 회사 이름이 있는 것만
        # (BigQuery PAGE_TITLE은 '&#xC0BC;&#xC131;…' 처럼 인코딩돼 있어 한글로 풀어준다)
        src[title_col] = src[title_col].fillna("").astype(str).map(html.unescape)
        src = src[src[title_col].str.contains(TITLE_RE, regex=True)]
        print(f"접속 전 제목 필터: {n0:,} -> {len(src):,}개")
    elif "v2organizations" in cols:
        # 제목이 없으면(GKG): 기관 목록에 하이닉스가 있거나, Samsung이 2번 이상 + 야구 관련 기관 없음
        orgs = src[cols["v2organizations"]].fillna("").str.lower()
        n_sam = orgs.str.count(r"samsung")
        sports = orgs.str.contains(r"kbo|baseball|lions|twins|tigers|giants|bears|wiz|landers|eagles|heroes|dinos")
        keep = orgs.str.contains("hynix") | ((n_sam >= 2) & ~sports)
        src = src[keep]
        print(f"접속 전 기관 필터(야구 기사 등 제외): {n0:,} -> {len(src):,}개")
    print(f"URL {len(src):,}개 (이미 처리한 {len(skip):,}개 제외), 목표 성공 {args.n}건")

    decided = nbs.load_decisions()
    models = None
    n_ok = 0
    for i, a in enumerate(src.itertuples(), 1):
        if n_ok >= args.n:
            break
        dom, url = a.domain, a.url
        row = {"url": url, "domain": dom,
               "date_raw": getattr(a, date_col) if date_col else "",
               "pub_time": getattr(a, cols["pubts"]) if "pubts" in cols else "",   # 실제 게재 시각(있으면)
               "title": "", "상태": ""}

        step(f"[{i}] {dom}  {url[:70]}")
        # 1) 약관 (언론사마다 처음 한 번만 물어봄)
        if dom not in decided:
            step("    약관 확인 중 (첫 화면 -> 약관 페이지 찾기, 최대 1분 걸릴 수 있음)")
            auto, turl, why = nbs.check_terms(dom)
            if auto == "금지":
                # 금지 -> 묻지 않고 자동으로 제외
                decided[dom] = "n"
                step(f"    자동 제외: 약관 판정 '금지' ({why[:60]})")
            elif auto == "확인불가" and USE_UNVERIFIED:
                # 약관을 못 찾았거나 못 읽음 -> 사용 (robots.txt 는 그대로 지킴)
                decided[dom] = "y"
                step(f"    자동 사용: 약관 판정 '확인불가' ({why[:60]})")
            elif AUTO_ACCEPT_ALLOWED:
                decided[dom] = "y"
                step(f"    자동 사용: 약관 판정 '{auto}'")
            else:
                decided[dom] = nbs.ask_user(dom, auto, turl, why)
            nbs.save_decision(dom, auto, turl, why, decided[dom])
            nap(nbs.SLEEP_SEC)
        if decided[dom] != "y":
            step(f"    건너뜀: {dom} 은(는) 쓰지 않기로 한 언론사")
            continue                                    # 쓰지 않기로 한 언론사: 기록도 안 남김

        # 2) robots.txt
        step("    robots.txt 확인 중")
        if not nbs.allowed(url):
            step("    건너뜀: robots.txt가 막음")
            row["상태"] = "robots 거부"
            append_row(LOG, row)
            continue

        # 3) 읽기 -> 제목 확인 -> 정리
        step("    기사 접속 중")
        try:
            title, body = fetch_article(url)
        except Exception as e:
            row["상태"] = f"읽기 실패({e.__class__.__name__})"
            append_row(LOG, row)
            step(f"    읽기 실패: {e.__class__.__name__} {str(e)[:80]}")
            nap(nbs.wait_sec(url))
            continue
        step(f"    제목: {title[:50]}  (본문 {len(body):,}자)")
        nap(nbs.wait_sec(url))
        row["title"] = title
        gdelt_title = html.unescape(str(getattr(a, title_col))) if title_col else ""
        row["title_gdelt"] = gdelt_title
        # 페이지 제목이나 GDELT 제목 중 하나라도 회사가 보이면 사용
        if not (re.search(TITLE_RE, title) or re.search(TITLE_RE, gdelt_title)):
            row["상태"] = "제목에 회사 없음"
            append_row(LOG, row)
            print(f"[{i}] 건너뜀(제목에 회사 없음): {title[:40]}")
            continue
        sents = clean_and_split(body)
        del body                                        # 본문 원문 버림
        if len(sents) < 2:
            row["상태"] = "본문 못 찾음"
            append_row(LOG, row)
            print(f"[{i}] 본문 못 찾음: {title[:40]}")
            continue

        # 4) 수치화
        if models is None:
            step("    모델 3개 불러오는 중 (처음 한 번만. 다운로드 때문에 수 분 걸릴 수 있음)")
            models = Models()
            step("    모델 준비 완료")
        step(f"    점수 계산 중 (문장 {len(sents)}개)")
        fb_title = models.finbert([title])
        fb_body = models.finbert(sents)
        ko_body = models.kote(sents)
        kf_body = models.kfdeberta(sents)
        row.update({"상태": "성공", "n_sent": len(sents), "n_chars": sum(len(s) for s in sents)})
        del sents                                       # 정리된 문장도 버림
        row.update({f"fb_title_{l}": round(v, 4) for l, v in zip(models.fb_labels, fb_title)})
        row.update({f"fb_body_{l}": round(v, 4) for l, v in zip(models.fb_labels, fb_body)})
        row.update({f"kote_{l}": round(v, 4) for l, v in zip(models.ko_labels, ko_body)})
        top3 = sorted(zip(models.ko_labels, ko_body), key=lambda x: -x[1])[:3]
        row["kote_top3"] = ", ".join(f"{l}({v:.2f})" for l, v in top3)
        append_row(SCORES, row)
        append_row(EMB, {"url": url, **{f"kf_{j}": round(v, 5) for j, v in enumerate(kf_body)}})
        n_ok += 1
        print(f"[{i}] 성공 {n_ok}/{args.n}  {title[:35]:<35}  FinBert(본문) "
              + " ".join(f"{l}={v:.2f}" for l, v in zip(models.fb_labels, fb_body))
              + f"  | 감정 {row['kote_top3']}")

    print(f"\n완료: 성공 {n_ok}건")
    print(f"  {SCORES}  (본문 없음, 점수만)")
    print(f"  {EMB}  (768차원)")


if __name__ == "__main__":
    main()
