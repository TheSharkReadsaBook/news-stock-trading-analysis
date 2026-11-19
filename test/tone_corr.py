"""
tone_corr.py
gkg_result.csv 의 V2Tone 안에 든 7개 변수끼리 상관분석을 한다.

준비
  pip install pandas scipy matplotlib
  gkg_result.csv 를 이 파일과 같은 폴더에 둔다.

실행
  python tone_corr.py

결과
  output/tone_corr_pearson.csv   : 피어슨 상관계수
  output/tone_corr_spearman.csv  : 스피어만 상관계수 (이상치에 덜 민감)
  output/tone_corr_pvalues.csv   : 피어슨 상관의 p값
  output/tone_corr_heatmap.png   : 상관계수 히트맵
  output/tone_describe.csv       : 7개 변수 기술통계
"""

import sys
from pathlib import Path

import pandas as pd

IN_FILE = Path("gkg_result.csv")
OUT = Path("output")

# V2Tone 안의 7개 숫자 (GDELT GKG 2.1 코드북 순서)
COLS = ["tone", "pos_score", "neg_score", "polarity",
        "activity_density", "self_ref_density", "word_count"]
KOR = {"tone": "논조", "pos_score": "긍정비율", "neg_score": "부정비율", "polarity": "감정강도",
       "activity_density": "행동어밀도", "self_ref_density": "자기지칭밀도", "word_count": "단어수"}


def main():
    if not IN_FILE.exists():
        sys.exit(f"{IN_FILE} 가 없습니다. 이 파일과 같은 폴더에 두세요.")
    raw = pd.read_csv(IN_FILE)
    if "V2Tone" not in raw.columns:
        sys.exit(f"V2Tone 열이 없습니다. 실제 열: {list(raw.columns)}")

    # 같은 기사가 여러 번 있으면 1번만
    if "url" in raw.columns:
        raw = raw.drop_duplicates("url")

    t = raw["V2Tone"].astype(str).str.split(",", expand=True).iloc[:, :7]
    t.columns = COLS
    df = t.apply(pd.to_numeric, errors="coerce").dropna()
    print(f"기사 수: {len(df):,} (결측 제외)")

    OUT.mkdir(exist_ok=True)

    # 1) 기술통계
    desc = df.describe().T.round(3)
    desc.index = [f"{c}({KOR[c]})" for c in desc.index]
    desc.to_csv(OUT / "tone_describe.csv", encoding="utf-8-sig")
    print("\n=== 기술통계 ===")
    print(desc[["mean", "std", "min", "50%", "max"]].to_string())

    # 2) 상관계수
    pear = df.corr(method="pearson").round(3)
    spear = df.corr(method="spearman").round(3)
    pear.to_csv(OUT / "tone_corr_pearson.csv", encoding="utf-8-sig")
    spear.to_csv(OUT / "tone_corr_spearman.csv", encoding="utf-8-sig")
    print("\n=== 피어슨 상관계수 ===")
    print(pear.to_string())
    print("\n=== 스피어만 상관계수 ===")
    print(spear.to_string())

    # 3) p값
    try:
        from scipy import stats
        p = pd.DataFrame(index=COLS, columns=COLS, dtype=float)
        for a in COLS:
            for b in COLS:
                p.loc[a, b] = 0.0 if a == b else stats.pearsonr(df[a], df[b])[1]
        p.to_csv(OUT / "tone_corr_pvalues.csv", encoding="utf-8-sig")
        stars = p.map(lambda v: "***" if v < .001 else "**" if v < .01 else "*" if v < .05 else "")
        for c in COLS:
            stars.loc[c, c] = ""          # 자기 자신과의 상관(1.0)에는 별 표시 안 함
        print("\n=== 피어슨 상관 + 유의성 (*** p<.001, ** p<.01, * p<.05) ===")
        print((pear.astype(str) + stars).to_string())
    except ImportError:
        print("\n[건너뜀] scipy가 없어 p값은 계산 안 함. pip install scipy")

    # 4) 히트맵
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 6.5))
        im = ax.imshow(pear.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(COLS)), COLS, rotation=45, ha="right")
        ax.set_yticks(range(len(COLS)), COLS)
        for i in range(len(COLS)):
            for j in range(len(COLS)):
                v = pear.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="white" if abs(v) > 0.6 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.8, label="Pearson r")
        ax.set_title(f"V2Tone variables correlation (n={len(df):,})")
        fig.tight_layout()
        fig.savefig(OUT / "tone_corr_heatmap.png", dpi=150)
        print(f"\n히트맵: {OUT / 'tone_corr_heatmap.png'}")
    except Exception as e:
        print(f"[히트맵 건너뜀] {e}")

    print("\n[해석 주의] 이 7개는 서로 계산으로 엮여 있습니다.")
    print("  논조 = 긍정비율 - 부정비율,  감정강도 = 긍정비율 + 부정비율")
    print("  그래서 이 쌍들의 높은 상관은 '정의상 당연한 결과'이지 발견이 아닙니다.")


if __name__ == "__main__":
    main()
