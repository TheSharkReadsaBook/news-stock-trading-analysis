# 뉴스 심리와 개인 투자자 매매 방향 (투자는 심리다)

장 시작 전 뉴스의 심리(긍정·부정, 불안·기대 등 감정)가 그날 개인 투자자의 매매(샀나 / 팔았나)를 움직이는지 분석하는 캡스톤 프로젝트.

- 대상: 삼성전자(005930), SK하이닉스(000660)
- 단위: 회사 × 거래일, 약 1년
- 종속변수: 순매수 여부 (개인 매수 금액 − 개인 매도 금액 > 0 이면 1, 아니면 0)
- 독립변수: 장 전 뉴스(전날 15:30 ~ 당일 09:00)의 심리 3개 = 장 전 금융 감성(KR-FinBert-SC), 장 전 긍정감정·부정감정(KOTE)
- 분석: 머신러닝 분류 5종(로지스틱·부스팅·랜덤포레스트·KNN·SVM)으로 예측 성능 평가

---

## 전체 흐름

```
[0] BigQuery에서 받은 기사 목록 (data/raw/bq-results-*.json)
        │
        ▼
[1] src/collect/embed_news.py     기사 접속 → 심리 점수 계산 (본문 저장 안 함)
[2] src/collect/fetch_krx.py      KRX 투자자별 거래실적 (순매수 여부의 원자료)
        │  두 결과를 합침
        ▼
[3] src/features/build_panel.py     기사를 장 전 / 장중으로 나눠 하루 단위로 합침 (모형에는 장 전만)
        ▼
[4] src/analysis/eda.py            탐색적 데이터 분석
    src/analysis/model_ab.py       머신러닝 분류 (장 전 뉴스 심리 -> 순매수 여부)
        ▼
[5] src/dashboard/make_dashboard.py    대시보드 생성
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
│   ├─ paths.py          폴더 위치 (공통, 직접 실행 X)
│   ├─ collect/          ① 수집: embed_news, news_body_stats, fetch_krx
│   ├─ features/         ② 분석표 만들기: build_panel
│   ├─ analysis/         ③ 분석: eda, model_ab
│   └─ dashboard/        ④ 대시보드: make_dashboard
├─ data/
│   ├─ raw/              받은 그대로 (bq-results-*.json, krx_investor_trading.csv)
│   ├─ crawl/            기사 크롤링 결과 (기사별 점수, 수집 로그, 약관 판정)
│   └─ processed/        분석용으로 만든 표 (panel, 컬럼 설명, 기사 배정)
├─ results/              모델 결과, dashboard.html
└─ docs/                 보고서, PPT
```

- 폴더 위치는 `src/paths.py` 한곳에서 정함. 예전에 data/processed 에 있던 크롤링 파일은 자동으로 data/crawl 로 옮겨짐. 어느 폴더에서 실행해도 같은 위치를 씀
- `data/`, `results/` 폴더가 없으면 코드가 자동으로 만듦

## 파일 설명

### 코드

| 파일 (src/폴더) | 하는 일 |
|---|---|
| `collect/embed_news.py` | 기사 목록을 읽고 기사마다 접속해 심리 점수 계산. 본문은 메모리에서만 쓰고 버림 |
| `collect/news_body_stats.py` | 직접 실행 X. robots.txt 확인, 약관 자동판정, 요청 간격(5초) 등 `embed_news.py`가 가져다 쓰는 기능 |
| `collect/fetch_krx.py` | KRX 투자자별 거래실적(개인 매수·매도·순매수 금액) 수집 |
| `features/build_panel.py` | 기사 시각으로 장 전 / 장중 / 장중 시황 기사 구분, 회사 × 날짜 표 생성 |
| `analysis/eda.py` | 탐색적 데이터 분석 (results/eda/): 중복·결측 점검, 범주형·수치형 요약, 이상값(IQR), 히스토그램·상자그림, 추이·상관 그래프, 기사 시각 분포 |
| `analysis/model_ab.py` | 장 전 금융 감성·긍정감정·부정감정으로 순매수 여부를 예측하는 분류 모델 5종(로지스틱·부스팅·랜덤포레스트·KNN·SVM). 시간 순서 5분할·75/25 테스트의 분류 평가지표(혼동행렬, 정확도, 정밀도, 재현율, F1, ROC-AUC), ROC-AUC 신뢰구간 |
| `dashboard/make_dashboard.py` | 결과를 하나의 HTML 대시보드로 생성 |
| `paths.py` | 직접 실행 X. 폴더 위치(data/raw, data/processed, results)를 정함 |

### 입력 (`data/raw/`)

| 파일 | 내용 |
|---|---|
| `bq-results-*.json` | BigQuery로 뽑은 GDELT 한국어 기사 목록 (url, title, pubts, DATE) |

### 결과

| 파일 | 위치 | 만드는 코드 | 내용 |
|---|---|---|---|
| `news_scores.csv` | data/crawl | embed_news | ★ 기사별 심리 점수 (FinBert 긍정/중립/부정, KOTE 감정 43개+없음) |
| `news_kfdeberta.csv` | data/crawl | embed_news | 기사별 KF-DeBERTa 임베딩 768차원 (비교용, 현재 미사용) |
| `news_log.csv` | data/crawl | embed_news | 기사마다 성공 / 건너뜀과 이유 |
| `terms_decisions.csv` | data/crawl | embed_news | 언론사별 약관 판정 (허용 / 금지 / 확인불가) |
| `krx_investor_trading.csv` | data/raw | fetch_krx | ★ 투자자별 매수·매도·순매수 금액 (KRX 원값 그대로) |
| `panel.csv` | data/processed | build_panel | ★ 분석용 최종 표 (회사 × 거래일). 파생변수는 모두 여기서 계산: 식별 → 종속변수 → 장 전 뉴스 → 장중 뉴스(EDA용) → 모형 미사용 열 순 |
| `panel_columns.csv` | data/processed | build_panel | panel.csv 컬럼 설명 (구분, 뜻, 계산식) |
| `news_assigned.csv` | data/processed | build_panel | 기사별로 배정된 날짜·시간대 (확인용) |
| `model_compare.csv` | results | model_ab | 5분할 평균 ROC-AUC·F1, 테스트 분류 평가지표·혼동행렬, ROC-AUC 신뢰구간 |
| `dashboard.html` | results | make_dashboard | 브라우저로 여는 대시보드 |
| `*.bak` | data/crawl | embed_news, build_panel | CSV 자동 수정 전 백업. 문제 없으면 삭제 가능 |

---

## 설치

```bash
pip install -r requirements.txt
```

## 환경변수 (코드에 직접 쓰지 말 것)

PowerShell:
```powershell
$env:CONTACT_EMAIL="본인이메일@example.com"   # 기사 수집 시 연락처 (필수)
$env:KRX_ID="KRX 아이디"                      # 투자자별 거래실적 수집용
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
python src/collect/embed_news.py --cap 10 --n 10000   # data/raw 의 최신 bq-results-*.json 자동 사용
python src/collect/fetch_krx.py
python src/features/build_panel.py
python src/analysis/eda.py               # 탐색적 데이터 분석 (표 + 그래프)
python src/analysis/model_ab.py          # 머신러닝 분류
python src/dashboard/make_dashboard.py
```

- `embed_news.py` 옵션
  - `--cap 10`: 회사·날·시간대(장 전 / 장중)마다 최대 10건
  - `--days N`: 최근 N일만
  - `--n`: 최대 기사 수
  - `--input 파일이름`: 특정 기사 목록 지정 (data/raw 에 있으면 이름만 써도 됨)
- 1년 치 `--cap 10` 기준 약 1만 건, 시간당 약 450건
- 중간에 멈춰도 다시 실행하면 이미 받은 기사는 건너뛰고 이어서 진행
- `model_ab.py`는 거래일 30일 미만이면 자동으로 멈춤
- 예전 버전에서 만든 `results/model_coef.csv`, `results/robust_checks.csv`는 더 쓰지 않으므로 지워도 됨

### 분석 설정 (`src/features/build_panel.py` 윗부분)

| 설정 | 값 | 뜻 |
|---|---|---|
| `KOTE_MODE` | `"group"` (기본) | 긍정감정 = (기대감 + 안심/신뢰) ÷ 2, 부정감정 = (불안/걱정 + 공포/무서움) ÷ 2. 감정끼리 상관이 높아(0.94, 0.87) 묶어 씀 |
| | `"each"` | 감정 4개를 따로 씀 |
| `NO_NEWS` | `"drop"` (기본) | 장 전 기사가 없는 날 제외 |
| | `"zero"` | 기사 없는 날 심리 점수를 0으로 채우고 has_news=0 표시 |

## 주요 결과

- 바뀐 분석 설계로 다시 실행한 뒤 기재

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

## GitHub에 올리는 것 / 올리지 않는 것

- 올림: 코드, `data/`, `results/` (자료와 결과도 함께 관리)
- 올리지 않음: `.env`, 아이디·비밀번호·이메일 등 개인정보 (환경변수로만 사용), 가상환경(`.venv/`)
