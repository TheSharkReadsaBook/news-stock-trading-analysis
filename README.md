# 투자는 심리다

장 시작 전 뉴스의 심리(긍정·부정, 불안·기대 등 감정)가 그날 개인 투자자의 매매(샀나 / 팔았나)를 움직이는지 분석하는 캡스톤 프로젝트.

- 대상: 삼성전자(005930), SK하이닉스(000660)
- 단위: 회사 × 거래일, 약 1년
- y: 개인 순매수 > 0 이면 1, 아니면 0
- X: 장 전 뉴스(전날 15:30 ~ 당일 09:00)의 심리 점수

---

## 전체 흐름

```
[0] BigQuery에서 받은 기사 목록 (data/raw/bq-results-*.json)
        │
        ▼
[1] src/embed_news.py     기사 접속 → 심리 점수 계산 (본문 저장 안 함)
[2] src/fetch_krx.py      KRX 개인 매매 (y) + 주가·시장 수익률 (통제변수)
        │  두 결과를 합침
        ▼
[3] src/build_panel.py     기사를 장 전 / 장중으로 나눠 하루 단위로 합침
        ▼
[4] src/model_ab.py       모델 M0 / A / B 비교
        ▼
[5] src/make_dashboard.py    대시보드 생성
```

- 1, 2번은 서로 독립이라 순서 상관없음
- 3~5번은 반드시 이 순서

---

## 폴더 구조

```
capstone/
├─ README.md
├─ .gitignore
├─ requirements.txt
├─ src/                  코드
├─ data/
│   ├─ raw/              받은 그대로 (bq-results-*.json, investor_raw.csv)
│   └─ processed/        가공본 (점수, y, 주가, panel, 수집 로그)
├─ results/              모델 결과, dashboard.html
└─ docs/                 보고서, PPT
```

- 코드 위치는 `src/paths.py` 한곳에서 정함. 어느 폴더에서 실행해도 같은 위치를 씀
- `data/`, `results/` 폴더가 없으면 코드가 자동으로 만듦

## 파일 설명

### 코드

| 파일 | 하는 일 |
|---|---|
| `embed_news.py` | 기사 목록을 읽고 기사마다 접속해 심리 점수 계산. 본문은 메모리에서만 쓰고 버림 |
| `news_body_stats.py` | 직접 실행 X. robots.txt 확인, 약관 자동판정, 요청 간격(5초) 등 `embed_news.py`가 가져다 쓰는 기능 |
| `fetch_krx.py` | KRX에서 ① 투자자별 거래실적(개인 매수·매도·순매수 → y), ② 종목 종가·수익률과 시장 수익률(KODEX 200 ETF → 통제변수)을 한 번에 수집 |
| `build_panel.py` | 기사 시각으로 장 전 / 장중 / 장중 시황 기사 구분, 회사 × 날짜 표 생성 |
| `model_ab.py` | 로지스틱 회귀·부스팅으로 모델 비교, 우도비 검정, 시간 분할 AUC |
| `make_dashboard.py` | 결과를 하나의 HTML 대시보드로 생성 |
| `paths.py` | 직접 실행 X. 폴더 위치(data/raw, data/processed, results)를 정함 |

### 입력 (`data/raw/`)

| 파일 | 내용 |
|---|---|
| `bq-results-*.json` | BigQuery로 뽑은 GDELT 한국어 기사 목록 (url, title, pubts, DATE) |

### 결과

| 파일 | 위치 | 만드는 코드 | 내용 |
|---|---|---|---|
| `news_scores.csv` | data/processed | embed_news | ★ 기사별 심리 점수 (FinBert 긍정/부정, KOTE 감정 44개) |
| `news_kfdeberta.csv` | data/processed | embed_news | 기사별 KF-DeBERTa 임베딩 768차원 (비교용, 현재 미사용) |
| `news_log.csv` | data/processed | embed_news | 기사마다 성공 / 건너뜀과 이유 |
| `terms_decisions.csv` | data/processed | embed_news | 언론사별 약관 판정 (허용 / 금지 / 확인불가) |
| `y_individual.csv` | data/processed | fetch_krx | ★ 개인 순매수, net_ratio, buy_intensity |
| `investor_raw.csv` | data/raw | fetch_krx | KRX에서 받은 원본 (확인용) |
| `prices.csv` | data/processed | fetch_krx | ★ 종가·수익률, 시장 수익률 |
| `panel.csv` | data/processed | build_panel | ★ 분석용 최종 표 (회사 × 거래일) |
| `news_assigned.csv` | data/processed | build_panel | 기사별로 배정된 날짜·시간대 (확인용) |
| `model_coef.csv` | results | model_ab | 뉴스 심리 1표준편차당 살 확률 변화(%p), p값 |
| `model_compare.csv` | results | model_ab | 모델별 AUC·정확도, 우도비 검정 |
| `dashboard.html` | results | make_dashboard | 브라우저로 여는 대시보드 |
| `*.bak` | data/processed | embed_news, build_panel | CSV 자동 수정 전 백업. 문제 없으면 삭제 가능 |

---

## 설치

```bash
pip install -r requirements.txt
```

## 환경변수 (코드에 직접 쓰지 말 것)

PowerShell:
```powershell
$env:CONTACT_EMAIL="본인이메일@example.com"   # 기사 수집 시 연락처 (필수)
$env:KRX_ID="KRX 아이디"                      # 개인 매매·주가 수집용
$env:KRX_PW="KRX 비밀번호"
```

macOS / Linux:
```bash
export CONTACT_EMAIL="본인이메일@example.com"
export KRX_ID="..."
export KRX_PW="..."
```

## 실행

`capstone/` 폴더에서:

```bash
python src/embed_news.py --pre-only --cap 5 --n 100000   # data/raw 의 최신 bq-results-*.json 자동 사용
python src/fetch_krx.py            # --only y 또는 --only prices 로 하나만 받기 가능
python src/build_panel.py
python src/model_ab.py
python src/make_dashboard.py
```

- `embed_news.py` 옵션
  - `--pre-only`: 장 전 기사만 수집
  - `--cap 5`: 회사·날·시간대마다 최대 5건
  - `--days N`: 최근 N일만
  - `--n`: 최대 기사 수
  - `--input 파일이름`: 특정 기사 목록 지정 (data/raw 에 있으면 이름만 써도 됨)
- 1년 치 `--pre-only --cap 5` 기준 최대 약 2,500건, 약 7시간
- 중간에 멈춰도 다시 실행하면 이미 받은 기사는 건너뛰고 이어서 진행
- `model_ab.py`는 거래일 30일 미만이면 자동으로 멈춤
- 모델을 다시 돌리기 전 이전 `model_coef.csv`, `model_compare.csv`는 지우는 것이 안전

---

## BigQuery 쿼리 (기사 목록)

```sql
SELECT DocumentIdentifier AS url,
  REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
  REGEXP_EXTRACT(Extras, r'<PAGE_PRECISEPUBTIMESTAMP>(.*?)</PAGE_PRECISEPUBTIMESTAMP>') AS pubts,
  DATE
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE _PARTITIONTIME BETWEEN TIMESTAMP('2025-11-01') AND TIMESTAMP('2026-11-21')
  AND TranslationInfo LIKE '%srclc:kor%'
  AND REGEXP_CONTAINS(REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>'),
    r'(?i)삼성전자|하이닉스|삼전닉스|삼전|하닉|&#xC0BC;&#xC131;&#xC804;&#xC790;|&#xD558;&#xC774;&#xB2C9;&#xC2A4;|&#xC0BC;&#xC804;&#xB2C9;&#xC2A4;|&#xC0BC;&#xC804;|&#xD558;&#xB2C9;')
```

결과는 JSON으로 저장해 `data/raw/`에 넣는다.

---

## 수집 원칙

1. 기사 본문은 저장하지 않음. 점수·임베딩만 저장
2. robots.txt에서 금지한 경로는 접속하지 않음. Crawl-delay가 있으면 따름
3. 약관에 자동수집 금지 문구가 있는 언론사는 제외 (허용·확인불가는 사용)
4. 요청마다 연구용 봇 표시와 연락처 이메일 포함
5. 요청 사이 5초 대기, 로그인·유료벽 우회 없음

## GitHub에 올리지 않는 것

- `data/`, `results/`, `*.csv`, `*.json` (데이터)
- 아이디·비밀번호·이메일 등 개인정보 (환경변수로만 사용)
