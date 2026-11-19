"""
gkg_analyze.py
BigQuery에서 받은 GDELT GKG 결과(CSV)를 정리해서
  1) 기사별 논조 점수를 꺼내고
  2) 회사별 · 날짜별 평균 논조와 기사 수를 만들고
  3) 주가(삼성전자 005930, SK하이닉스 000660)와 붙여서
  4) "오늘 뉴스 논조"와 "다음 날 주가 수익률"의 상관을 본다.

준비
  pip install pandas yfinance matplotlib
  BigQuery 결과를 CSV로 저장해서 이 파일과 같은 폴더에 'gkg_result.csv' 이름으로 둔다.
  (BigQuery 결과 화면 -> '결과 저장' -> 'CSV(로컬 파일)')

실행
  python gkg_analyze.py

결과
  output/gkg_articles.csv   : 기사 1개 = 1줄 (날짜, 회사, 언론사, URL, 논조 점수들)
  output/gkg_daily.csv      : 회사 x 날짜별 기사 수, 평균 논조, 주가 수익률
  output/gkg_daily.png      : 날짜별 평균 논조와 주가 그래프
"""

import sys
from pathlib import Path

import pandas as pd

IN_FILE = Path("gkg_result.csv")
OUT = Path("output")

# V2Tone 칸 안의 숫자 7개 (GDELT GKG 2.1 코드북 순서)
TONE_COLS = ["tone", "pos_score", "neg_score", "polarity", "activity_density", "self_ref_density", "word_count"]
COMPANIES = {
    # 실제 데이터에는 'Samsung Electronics'가 아니라 'Samsung'으로만 들어오는 경우가 많아 'samsung'으로 찾는다
    # (그래서 삼성바이오·삼성SDI 등 다른 삼성 계열사 기사도 섞일 수 있음)
    "삼성전자": ("samsung", "005930.KS"),
    "SK하이닉스": ("hynix", "000660.KS"),
}


def load():
    if not IN_FILE.exists():
        sys.exit(f"{IN_FILE} 가 없습니다. BigQuery 결과를 CSV로 저장해서 이 이름으로 두세요.")
    df = pd.read_csv(IN_FILE)
    df.columns = [c.strip() for c in df.columns]
    need = {"DATE", "V2Tone", "V2Organizations"}
    if not need <= set(df.columns):
        sys.exit(f"필요한 열 {need} 중 없는 게 있습니다. 실제 열: {list(df.columns)}")
    if "url" not in df.columns and "DocumentIdentifier" in df.columns:
        df = df.rename(columns={"DocumentIdentifier": "url"})
    print(f"읽은 행: {len(df):,}")

    # 논조: "tone,pos,neg,..." -> 숫자 7개
    tone = df["V2Tone"].astype(str).str.split(",", expand=True).iloc[:, :7]
    tone.columns = TONE_COLS[: tone.shape[1]]
    df = pd.concat([df, tone.apply(pd.to_numeric, errors="coerce")], axis=1)

    # 날짜: 20261118103000 -> 한국 시간 날짜
    t = pd.to_datetime(df["DATE"].astype(str).str[:14], format="%Y%m%d%H%M%S", utc=True, errors="coerce")
    df["published_kst"] = t.dt.tz_convert("Asia/Seoul")
    df["date"] = df["published_kst"].dt.date

    # 회사 표시 (한 기사가 두 회사 모두에 해당할 수 있음 -> 두 줄로)
    orgs = df["V2Organizations"].fillna("").str.lower()
    parts = []
    for name, (key, _) in COMPANIES.items():
        p = df[orgs.str.contains(key)].copy()
        p["company"] = name
        parts.append(p)
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["url", "company"])
    df = df.dropna(subset=["date", "tone"])
    return df


def add_prices(daily):
    try:
        import yfinance as yf
    except ImportError:
        print("[건너뜀] yfinance가 없어 주가는 안 붙였습니다. pip install yfinance 후 다시 실행하세요.")
        return daily
    start = pd.to_datetime(daily["date"]).min() - pd.Timedelta(days=7)
    end = pd.to_datetime(daily["date"]).max() + pd.Timedelta(days=7)
    out = []
    for name, (_, ticker) in COMPANIES.items():
        px = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if px.empty:
            print(f"[주의] {ticker} 주가를 못 받았습니다.")
            continue
        close = px["Close"].squeeze()
        p = pd.DataFrame({"date": close.index.date, "close": close.values})
        p["ret"] = p["close"].pct_change() * 100            # 그날 수익률(%)
        p["ret_next"] = p["ret"].shift(-1)                  # 다음 거래일 수익률(%)
        p["company"] = name
        out.append(p)
    if not out:
        return daily
    px = pd.concat(out)
    # 주말·휴일 뉴스는 다음 거래일에 붙이기 위해, 거래일 기준으로 뉴스 날짜를 앞으로 맞춘다
    merged = []
    for name, g in daily.groupby("company"):
        p = px[px["company"] == name].sort_values("date")
        g = g.sort_values("date").copy()
        g["date_dt"] = pd.to_datetime(g["date"])
        p["date_dt"] = pd.to_datetime(p["date"])
        m = pd.merge_asof(g, p.drop(columns=["company", "date"]), on="date_dt", direction="forward")
        merged.append(m.drop(columns="date_dt"))
    return pd.concat(merged, ignore_index=True)


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    keep = ["date", "published_kst", "company", "SourceCommonName", "url"] + [c for c in TONE_COLS if c in df.columns]
    df[[c for c in keep if c in df.columns]].to_csv(OUT / "gkg_articles.csv", index=False, encoding="utf-8-sig")
    print(f"회사별 기사 수: {df['company'].value_counts().to_dict()}")

    daily = (df.groupby(["company", "date"])
               .agg(n_articles=("url", "nunique"), tone_mean=("tone", "mean"),
                    pos_mean=("pos_score", "mean"), neg_mean=("neg_score", "mean"))
               .reset_index())
    daily = add_prices(daily)
    daily.to_csv(OUT / "gkg_daily.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT / 'gkg_articles.csv'}, {OUT / 'gkg_daily.csv'}")

    print("\n=== 회사별 요약 ===")
    for name, g in daily.groupby("company"):
        line = f"{name}: {len(g)}일, 하루 평균 기사 {g['n_articles'].mean():.1f}건, 평균 논조 {g['tone_mean'].mean():+.2f}"
        if "ret_next" in g:
            ok = g.dropna(subset=["tone_mean", "ret_next"])
            if len(ok) >= 10:
                r1 = ok["tone_mean"].corr(ok["ret"])
                r2 = ok["tone_mean"].corr(ok["ret_next"])
                line += f"\n   논조 vs 같은 날 수익률 상관 {r1:+.3f} / 논조 vs 다음 날 수익률 상관 {r2:+.3f}  (n={len(ok)}일)"
        print(line)
    print("\n※ 상관은 탐색용 숫자입니다. 유의성 검정과 통제변수(시장 전체 수익률 등)는 다음 단계에서 합니다.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(len(COMPANIES), 1, figsize=(11, 3.5 * len(COMPANIES)), sharex=True)
        for ax, (name, g) in zip(axes, daily.groupby("company")):
            g = g.sort_values("date")
            ax.plot(pd.to_datetime(g["date"]), g["tone_mean"], color="tab:blue", label="avg tone")
            ax.axhline(0, color="gray", lw=0.5)
            ax.set_ylabel("tone")
            ax.set_title(name if name.isascii() else ("Samsung Elec." if "삼성" in name else "SK hynix"))
            if "close" in g:
                ax2 = ax.twinx()
                ax2.plot(pd.to_datetime(g["date"]), g["close"], color="tab:orange", label="close")
                ax2.set_ylabel("close")
        fig.tight_layout()
        fig.savefig(OUT / "gkg_daily.png", dpi=120)
        print(f"그래프: {OUT / 'gkg_daily.png'}")
    except Exception as e:
        print(f"[그래프 건너뜀] {e}")


if __name__ == "__main__":
    main()
