"""
make_dashboard.py
data/processed, results 폴더의 분석 결과로 웹 대시보드(HTML 파일 1개)를 만든다. 인터넷 없이 브라우저로 열린다.

  화면
    1) 요약 숫자: 기간, 거래일, 기사 수, 순매수일 비율, 장 전 뉴스 예측력(ROC-AUC)
    2) 날짜별: 장 전 뉴스 심리(순감성)  /  개인 순매수 비율   (같은 날짜 축, 그래프 2개)
    3) 순매수일과 순매도일의 장 전 뉴스 감정 평균 비교
    4) M0·A 결과 (5분할 평균 ROC-AUC, 테스트 분류 평가지표·혼동행렬, 뉴스 심리 1표준편차당 확률 변화)
    5) 날짜를 누르면 그날 배정된 기사 목록 (제목, 시간대, 감성, 대표 감정)

준비 (있는 것만 씀. panel.csv 는 꼭 필요)
  data/processed/panel.csv          <- build_panel.py
  data/processed/news_assigned.csv  <- build_panel.py
  data/crawl/news_scores.csv        <- embed_news.py
  results/model_coef.csv, results/model_compare.csv  <- model_ab.py

실행
  python src/dashboard/make_dashboard.py            -> results/dashboard.html  (더블클릭으로 열기)
  python src/dashboard/make_dashboard.py --watch    -> 5분마다 다시 만듦 (수집 중에 켜두기). 브라우저도 5분마다 새로고침
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # src 폴더(paths.py)를 찾을 수 있게
from paths import CRAWL, PROC, RES
HTML = RES / "dashboard.html"
WATCH_SEC = 300


def read(name, **kw):
    p = next((d / name for d in (PROC, CRAWL, RES) if (d / name).exists()), RES / name)   # 분석표 / 크롤링 결과 / 모델 결과
    return pd.read_csv(p, **kw) if p.exists() else None


def build():
    panel = read("panel.csv")
    if panel is None:
        sys.exit("data/processed/panel.csv 가 없습니다. 먼저 python src/features/build_panel.py")
    panel = panel.sort_values(["company", "trade_date"])
    kote_cols = [c for c in panel.columns if c.startswith("pre_kote_")]

    daily = panel[["company", "trade_date", "buy", "net_ratio", "pre_fb_net", "pre_n_news"] + kote_cols].copy()
    daily = daily.rename(columns={"trade_date": "date"})

    # 순매수일 vs 순매도일 감정 평균 (뉴스 있는 날만)
    emo = []
    has = panel[panel["pre_has_news"] == 1] if "pre_has_news" in panel else panel
    for comp, g in list(has.groupby("company")) + [("전체", has)]:
        for c in kote_cols:
            emo.append({"company": comp, "var": c.replace("pre_kote_", ""),
                        "buy": g.loc[g["buy"] == 1, c].mean(), "sell": g.loc[g["buy"] == 0, c].mean(),
                        "n_buy": int((g["buy"] == 1).sum()), "n_sell": int((g["buy"] == 0).sum())})

    # 기사 목록
    articles = []
    asg, sc = read("news_assigned.csv"), read("news_scores.csv")
    if asg is not None:
        a = asg.copy()
        if sc is not None:
            keep = [c for c in ["url", "fb_body_positive", "fb_body_negative", "kote_top3"] if c in sc.columns]
            a = a.merge(sc[keep].drop_duplicates("url"), on="url", how="left")
        a["fb_net"] = a.get("fb_body_positive", 0) - a.get("fb_body_negative", 0)
        win = {"pre": "장 전", "intra": "장중(사건)", "intra_report": "장중 시황(분석 제외)"}
        if "used" in a.columns:
            a = a[a["used"] == 1]                                   # 심리 점수 계산에 쓴 기사만
        for r in a.itertuples():
            articles.append({"company": r.company, "date": r.trade_date, "window": win.get(r.window, r.window),
                             "ts": str(r.ts)[:16], "title": str(r.title), "url": str(r.url),
                             "fb_net": None if pd.isna(r.fb_net) else round(float(r.fb_net), 3),
                             "top": str(getattr(r, "kote_top3", "") or "").replace("nan", "")})

    # 모델 결과
    model = {"perf": [], "coef": [], "test": []}
    cmp_, coef = read("model_compare.csv"), read("model_coef.csv")
    if cmp_ is not None:
        for r in cmp_.to_dict("records"):
            g = str(r.get("구분", ""))
            if "시간 순서" in g and pd.notna(r.get("평균 ROC-AUC")):          # 시간 순서 5분할 평균 ROC-AUC
                model["perf"].append({"model": str(r["모델"]), "auc": float(r["평균 ROC-AUC"]), "diff": False, "lo": None, "hi": None})
            elif "AUC 차이" in g and pd.notna(r.get("AUC 차이")):            # 장 전 뉴스를 더한 효과와 95% 신뢰구간
                model["perf"].append({"model": str(r["모델"]), "auc": float(r["AUC 차이"]), "diff": True,
                                      "lo": float(r["CI 하한"]), "hi": float(r["CI 상한"])})
            elif "테스트 성능" in g and pd.notna(r.get("정확도")):             # 75/25 테스트 분류 평가지표
                model["test"].append({k: (str(r[k]) if k == "모델" else float(r[k]) if pd.notna(r.get(k)) else None)
                                      for k in ["모델", "정확도", "정밀도", "재현율", "F1", "ROC-AUC", "TN", "FP", "FN", "TP"]})
    if coef is not None:
        c = coef[coef["변수"].str.startswith("pre_") & ~coef["변수"].str.endswith(("n_news", "has_news"))]
        for _, r in c.iterrows():
            model["coef"].append({"model": r["모델"], "var": r["변수"], "me": float(r["확률변화(%p)"]), "p": float(r["p값"])})

    meta = {
        "built": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "start": str(daily["date"].min()), "end": str(daily["date"].max()),
        "n_days": int(daily["date"].nunique()), "n_articles": len({x["url"] for x in articles}),
        "watch": "--watch" in sys.argv,
    }
    data = {"meta": meta, "daily": daily.round(4).where(daily.notna(), None).to_dict("records"),
            "emo": [{k: (None if isinstance(v, float) and pd.isna(v) else v) for k, v in e.items()} for e in emo],
            "articles": articles, "model": model}
    html = TEMPLATE.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    if meta["watch"]:
        html = html.replace("<!--REFRESH-->", f'<meta http-equiv="refresh" content="{WATCH_SEC}">')
    HTML.write_text(html, encoding="utf-8")
    print(f"{meta['built']} 저장: {HTML}  (거래일 {meta['n_days']}, 기사 {meta['n_articles']})")


TEMPLATE = r"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<!--REFRESH-->
<title>투자는 심리다</title>
<style>
:root{color-scheme:light;--bg:#f6f5f2;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--line:#e4e2dc;--axis:#c3c2b7;
 --s1:#2a78d6;--s2:#eb6834;--buy:#2a78d6;--sell:#e34948;--mid:#f0efec;--focus:#2a78d6}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#111110;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2b2b29;--axis:#383835;
 --s1:#3987e5;--s2:#d95926;--buy:#3987e5;--sell:#e66767;--mid:#383835}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#111110;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--line:#2b2b29;--axis:#383835;
 --s1:#3987e5;--s2:#d95926;--buy:#3987e5;--sell:#e66767;--mid:#383835}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:24px 16px 48px}
h1{font-size:22px;margin:0}h2{font-size:15px;margin:0 0 2px}.sub{color:var(--ink2);margin:2px 0 0}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:12px;flex-wrap:wrap;margin-bottom:16px}
.filters{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 16px}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--surface)}
.seg button{border:0;background:none;color:var(--ink2);padding:7px 12px;font:inherit;cursor:pointer}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--surface)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:16px}
.tile,.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.tile .k{color:var(--ink2);font-size:12px}.tile .v{font-size:22px;font-weight:650;margin-top:2px;font-variant-numeric:tabular-nums}.tile .n{color:var(--muted);font-size:12px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:820px){.grid2{grid-template-columns:1fr}}
.card{margin-bottom:12px}.note{color:var(--muted);font-size:12px;margin:4px 0 0}
svg{display:block;width:100%;height:auto;overflow:visible}svg text{fill:var(--muted);font-size:11px}
.legend{display:flex;gap:14px;flex-wrap:wrap;color:var(--ink2);font-size:12px;margin:6px 0 2px}.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--line);border-radius:8px;padding:8px 10px;font-size:12px;box-shadow:0 4px 16px rgba(0,0,0,.12);display:none;z-index:9;min-width:150px}
#tip b{font-size:14px;font-variant-numeric:tabular-nums}#tip .r{display:flex;align-items:center;gap:6px;margin-top:2px}#tip .r s{display:inline-block;width:12px;height:2px;text-decoration:none}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}th{color:var(--ink2);font-weight:600;font-size:12px}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}a{color:var(--s1)}
.pill{display:inline-block;font-size:11px;padding:1px 7px;border-radius:99px;border:1px solid var(--line);color:var(--ink2);white-space:nowrap}
.empty{color:var(--muted);padding:12px 0}.hit{cursor:pointer}
button.theme{border:1px solid var(--line);background:var(--surface);color:var(--ink2);border-radius:8px;padding:6px 10px;cursor:pointer;font:inherit}
</style></head><body><div class="wrap">
<div class="top"><div><h1>투자는 심리다</h1><p class="sub">장 시작 전 뉴스 심리가 그날 개인 투자자의 '사자 / 팔자'를 움직이는가 · 삼성전자 · SK하이닉스</p></div>
<div><span class="note" id="built"></span> <button class="theme" id="theme" type="button">화면 밝기</button></div></div>

<div class="filters"><div class="seg" id="fComp"></div><div class="seg" id="fRange"></div></div>
<div class="tiles" id="tiles"></div>

<div class="card"><h2>장 전 뉴스 심리 (순감성)</h2><p class="note">전날 15:30 ~ 당일 09:00 기사들의 FinBert 긍정 − 부정 평균. 위쪽일수록 낙관적인 뉴스. 점이 없는 날은 장 전 기사 없음. 날짜를 누르면 아래에 그날 기사가 나옵니다.</p><div id="cSent"></div></div>
<div class="card"><h2>개인 순매수 비율</h2><p class="note">(개인 매수 − 매도) ÷ (매수 + 매도). 위로 = 순매수일, 아래로 = 순매도일.</p>
<div class="legend"><span><i style="background:var(--buy)"></i>순매수</span><span><i style="background:var(--sell)"></i>순매도</span></div><div id="cNet"></div></div>

<div class="grid2">
<div class="card"><h2>순매수일 vs 순매도일, 장 전 뉴스 감정 (KOTE)</h2><p class="note">뉴스가 있었던 날만. 막대 차이가 클수록 그 감정이 개인의 선택과 함께 움직였다는 뜻(인과는 모델 결과로 판단).</p>
<div class="legend"><span><i style="background:var(--s1)"></i>순매수일</span><span><i style="background:var(--s2)"></i>순매도일</span></div><div id="cEmo"></div></div>
<div class="card"><h2>예측 성능 (시간 순서 5분할 평균 ROC-AUC)</h2><p class="note">앞 기간으로 학습해 바로 뒤 기간을 맞힌 점수의 평균. 0.5 = 무작위, 1 = 완벽. 통제변수만(M0)보다 높아야 장 전 뉴스 심리가 예측에 도움이 된다는 뜻. 아래 신뢰구간과 표는 앞 75% 학습 / 뒤 25% 테스트 기준.</p><div id="cAuc"></div><div id="cDiff"></div><div id="tTest"></div></div>
</div>
<div class="card"><h2>장 전 뉴스 심리 1표준편차 변화 → 순매수 확률 변화</h2><p class="note">로지스틱 회귀 평균 한계효과(%p), 모델 A(통제변수 + 장 전 뉴스). * p&lt;.05 ** p&lt;.01 *** p&lt;.001</p><div id="tCoef"></div></div>
<div class="card"><h2 id="artTitle">기사 목록</h2><p class="note">위 그래프에서 날짜를 누르세요. 본문은 저장하지 않았고 제목·점수만 보여줍니다.</p><div id="tArt"></div></div>
<p class="note">데이터: 한국거래소 투자자별 거래실적(pykrx) · GDELT GKG 기사 목록 · KR-FinBert-SC, KOTE 점수. 기사 본문은 저장하지 않음.</p>
</div><div id="tip" role="tooltip"></div>
<script>
const D=/*DATA*/null;
const $=s=>document.querySelector(s), tip=$('#tip');
const S={comp:'삼성전자',range:'all',day:null};
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const NS='http://www.w3.org/2000/svg';
function el(t,a={},p){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(p)p.appendChild(e);return e}
function txt(p,x,y,s,a={}){const t=el('text',Object.assign({x,y},a),p);t.textContent=s;return t}
function fmt(v,d=2){return v==null||isNaN(v)?'–':(+v).toFixed(d)}
function showTip(ev,rows,head){tip.replaceChildren();const h=document.createElement('div');h.style.color='var(--ink2)';h.textContent=head;tip.appendChild(h);
 for(const [col,val,lab] of rows){const r=document.createElement('div');r.className='r';const s=document.createElement('s');s.style.background=col;const b=document.createElement('b');b.textContent=val;const l=document.createElement('span');l.style.color='var(--ink2)';l.textContent=lab;r.append(s,b,l);tip.appendChild(r)}
 tip.style.display='block';const w=tip.offsetWidth,h2=tip.offsetHeight;let x=ev.clientX+14,y=ev.clientY+14;if(x+w>innerWidth-8)x=ev.clientX-w-14;if(y+h2>innerHeight-8)y=ev.clientY-h2-14;tip.style.left=x+'px';tip.style.top=y+'px'}
function hideTip(){tip.style.display='none'}

function rows(){let r=D.daily.filter(d=>d.company===S.comp);if(S.range!=='all'){const last=r.length?r[r.length-1].date:null;const n={'3m':63,'6m':126}[S.range];r=r.slice(-n)}return r}

function filters(){const comps=[...new Set(D.daily.map(d=>d.company))].sort((a,b)=>a==='삼성전자'?-1:b==='삼성전자'?1:0);
 const mk=(box,items,key)=>{box.replaceChildren();for(const [v,l] of items){const b=document.createElement('button');b.type='button';b.textContent=l;b.setAttribute('aria-pressed',S[key]===v);b.onclick=()=>{S[key]=v;S.day=null;render()};box.appendChild(b)}};
 mk($('#fComp'),comps.map(c=>[c,c]),'comp');mk($('#fRange'),[['all','전체 기간'],['6m','최근 6개월'],['3m','최근 3개월']],'range')}

function tiles(){const r=rows(),m=D.meta;const buy=r.filter(d=>d.buy===1).length;const withNews=r.filter(d=>d.pre_n_news>0).length;
 const a=D.model.perf.find(p=>p.model.startsWith('A ')&&p.model.includes('로지스틱')),base=D.model.perf.find(p=>p.model.includes('어제'));
 const T=[['거래일',`${r.length}일`,`${r.length?r[0].date:'–'} ~ ${r.length?r[r.length-1].date:'–'}`],
 ['순매수일',r.length?(100*buy/r.length).toFixed(0)+'%':'–',`${buy}일 / ${r.length}일`],
 ['장 전 뉴스 있는 날',r.length?(100*withNews/r.length).toFixed(0)+'%':'–',`분석 기사 ${m.n_articles.toLocaleString()}건 (두 회사)`],
 ['장 전 뉴스 예측력 (ROC-AUC)',a?fmt(a.auc,3):'–',a&&base?`비교 기준(어제 따라 하기) ${fmt(base.auc,3)}`:'model_ab.py 실행 후 표시']];
 const box=$('#tiles');box.replaceChildren();for(const [k,v,n] of T){const d=document.createElement('div');d.className='tile';const a1=document.createElement('div');a1.className='k';a1.textContent=k;const a2=document.createElement('div');a2.className='v';a2.textContent=v;const a3=document.createElement('div');a3.className='n';a3.textContent=n;d.append(a1,a2,a3);box.appendChild(d)}}

function timeChart(box,r,key,kind){box.replaceChildren();const W=1100,H=230,L=44,R=12,T=10,B=26;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`,role:'img'},box);
 if(!r.length){txt(svg,L,40,'데이터 없음');return}
 const vals=r.map(d=>d[key]).filter(v=>v!=null);let lo=Math.min(0,...vals),hi=Math.max(0,...vals);if(lo===hi){lo-=1;hi+=1}const pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const n=r.length,bw=(W-L-R)/n,x=i=>L+bw*(i+.5),y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo));
 for(const t of [lo+pad,(lo+hi)/2,hi-pad]){el('line',{x1:L,x2:W-R,y1:y(t),y2:y(t),stroke:css('--line')},svg);txt(svg,L-6,y(t)+4,fmt(t,2),{'text-anchor':'end'})}
 el('line',{x1:L,x2:W-R,y1:y(0),y2:y(0),stroke:css('--axis'),'stroke-width':1},svg);
 const step=Math.max(1,Math.ceil(n/8));r.forEach((d,i)=>{if(i%step===0)txt(svg,x(i),H-8,d.date.slice(2),{'text-anchor':'middle'})});
 if(kind==='bar'){r.forEach((d,i)=>{if(d[key]==null)return;const v=d[key],y0=y(0),y1=y(v);const w=Math.max(1,bw-2);
   el('rect',{x:x(i)-w/2,y:Math.min(y0,y1),width:w,height:Math.max(1,Math.abs(y1-y0)),rx:Math.min(2,w/2),fill:v>0?css('--buy'):css('--sell'),opacity:1},svg)})}
 else{let p='',on=false;r.forEach((d,i)=>{const v=d[key];if(v==null||d.pre_n_news===0){on=false;return}p+=(on?'L':'M')+x(i)+' '+y(v);on=true});
   el('path',{d:p,fill:'none',stroke:css('--s1'),'stroke-width':2,'stroke-linejoin':'round'},svg);
   r.forEach((d,i)=>{if(d.pre_n_news>0&&d[key]!=null&&n<=130)el('circle',{cx:x(i),cy:y(d[key]),r:S.day===d.date?5:2.5,fill:css('--s1'),stroke:css('--surface'),'stroke-width':1.5},svg)})}
 if(S.day){const i=r.findIndex(d=>d.date===S.day);if(i>=0)el('line',{x1:x(i),x2:x(i),y1:T,y2:H-B,stroke:css('--ink2'),'stroke-dasharray':'3 3'},svg)}
 const hair=el('line',{x1:0,x2:0,y1:T,y2:H-B,stroke:css('--muted'),visibility:'hidden'},svg);
 const hit=el('rect',{x:L,y:T,width:W-L-R,height:H-T-B,fill:'transparent',class:'hit'},svg);
 const idx=ev=>{const b=svg.getBoundingClientRect();const px=(ev.clientX-b.left)/b.width*W;return Math.max(0,Math.min(n-1,Math.floor((px-L)/bw)))};
 hit.addEventListener('pointermove',ev=>{const i=idx(ev),d=r[i];hair.setAttribute('x1',x(i));hair.setAttribute('x2',x(i));hair.setAttribute('visibility','visible');
  showTip(ev,[[css('--s1'),fmt(d.pre_fb_net,3),'장 전 뉴스 순감성'],[d.buy?css('--buy'):css('--sell'),fmt(d.net_ratio,3),d.buy?'개인 순매수 비율 (순매수)':'개인 순매수 비율 (순매도)'],['transparent',String(d.pre_n_news??0),'장 전 기사 수']],`${d.company} · ${d.date}`)});
 hit.addEventListener('pointerleave',()=>{hair.setAttribute('visibility','hidden');hideTip()});
 hit.addEventListener('click',ev=>{S.day=r[idx(ev)].date;render();$('#artTitle').scrollIntoView({behavior:'smooth',block:'start'})})}

function hbars(box,items,series,opt={}){box.replaceChildren();if(!items.length){const p=document.createElement('p');p.className='empty';p.textContent=opt.empty||'데이터 없음';box.appendChild(p);return}
 const rowH=series.length*14+16,W=540,L=opt.L||150,R=50,H=items.length*rowH+24;const svg=el('svg',{viewBox:`0 0 ${W} ${H}`},box);
 const all=items.flatMap(it=>series.map(s=>it[s.key])).filter(v=>v!=null);let lo=opt.lo??Math.min(0,...all),hi=opt.hi??Math.max(0,...all);if(lo===hi)hi=lo+1;
 const x=v=>L+(W-L-R)*(v-lo)/(hi-lo);el('line',{x1:x(Math.max(lo,0)),x2:x(Math.max(lo,0)),y1:4,y2:H-20,stroke:css('--axis')},svg);
 if(opt.ref!=null){el('line',{x1:x(opt.ref),x2:x(opt.ref),y1:4,y2:H-20,stroke:css('--muted'),'stroke-dasharray':'3 3'},svg);txt(svg,x(opt.ref),H-6,opt.refLabel||'',{'text-anchor':'middle'})}
 items.forEach((it,k)=>{const y0=8+k*rowH;txt(svg,L-8,y0+rowH/2,it.label,{'text-anchor':'end',fill:css('--ink2')});
  series.forEach((s,j)=>{const v=it[s.key];if(v==null)return;const a=x(Math.max(lo,Math.min(0,v))),b=x(v);const yy=y0+j*14;
   const r=el('rect',{x:Math.min(a,b),y:yy,width:Math.max(1,Math.abs(b-a)),height:12,rx:2,fill:s.color(it)},svg);
   txt(svg,Math.max(a,b)+4,yy+10,s.fmt(v),{fill:css('--ink2')});
   const h=el('rect',{x:L,y:yy-1,width:W-L-R,height:14,fill:'transparent'},svg);h.addEventListener('pointermove',ev=>showTip(ev,[[s.color(it),s.fmt(v),s.name]],it.label));h.addEventListener('pointerleave',hideTip)})});}

function emo(){const it=D.emo.filter(e=>e.company===S.comp).map(e=>({label:e.var,buy:e.buy,sell:e.sell}));
 hbars($('#cEmo'),it,[{key:'buy',name:'순매수일 평균',color:()=>css('--s1'),fmt:v=>fmt(v,3)},{key:'sell',name:'순매도일 평균',color:()=>css('--s2'),fmt:v=>fmt(v,3)}],{L:130})}

function auc(){const P=D.model.perf.filter(p=>!p.diff).map(p=>({label:p.model.replace(/ \((.+)\)$/,' · $1'),auc:p.auc,base:p.model.startsWith('비교 기준')}));
 hbars($('#cAuc'),P,[{key:'auc',name:'ROC-AUC',color:it=>it.base?css('--muted'):css('--s1'),fmt:v=>fmt(v,3)}],{lo:0.3,hi:Math.max(0.8,...P.map(p=>p.auc)),ref:0.5,refLabel:'0.5 무작위',L:205,empty:'model_ab.py 를 실행하면 표시됩니다.'});
 const box=$('#cDiff');box.replaceChildren();for(const p of D.model.perf.filter(p=>p.diff)){const d=document.createElement('p');d.className='note';const sig=(p.lo>0||p.hi<0)?'유의':'유의하지 않음';d.textContent=`${p.model}: ROC-AUC ${p.auc>=0?'+':''}${fmt(p.auc,3)} [95% 신뢰구간 ${fmt(p.lo,3)} ~ ${fmt(p.hi,3)}] → ${sig}`;box.appendChild(d)}}

function coef(){const box=$('#tCoef');box.replaceChildren();const C=D.model.coef;if(!C.length){const p=document.createElement('p');p.className='empty';p.textContent='model_ab.py 를 실행하면 표시됩니다.';box.appendChild(p);return}
 const models=[...new Set(C.map(c=>c.model))],vars=[...new Set(C.map(c=>c.var))];const st=p=>p<.001?'***':p<.01?'**':p<.05?'*':'';
 const name=v=>v.replace('pre_','장 전 · ').replace('intra_','장중 · ').replace('fb_net','순감성(FinBert)').replace('kote_','감정 ');
 const t=document.createElement('table'),h=t.createTHead().insertRow();for(const s of ['변수',...models]){const th=document.createElement('th');th.textContent=s;h.appendChild(th)}
 const b=t.createTBody();for(const v of vars){const r=b.insertRow();r.insertCell().textContent=name(v);for(const m of models){const c=C.find(x=>x.model===m&&x.var===v);const td=r.insertCell();td.className='num';td.textContent=c?`${c.me>=0?'+':''}${c.me.toFixed(1)}%p${st(c.p)}`:''}}box.appendChild(t)}

function arts(){const box=$('#tArt');box.replaceChildren();if(!S.day){$('#artTitle').textContent='기사 목록';const p=document.createElement('p');p.className='empty';p.textContent='날짜를 누르면 그날 배정된 기사가 나옵니다.';box.appendChild(p);return}
 const A=D.articles.filter(a=>a.company===S.comp&&a.date===S.day);const d=D.daily.find(x=>x.company===S.comp&&x.date===S.day);
 $('#artTitle').textContent=`${S.comp} · ${S.day} · 개인 ${d&&d.buy?'순매수':'순매도'} (순매수 비율 ${fmt(d&&d.net_ratio,3)}) · 기사 ${A.length}건`;
 if(!A.length){const p=document.createElement('p');p.className='empty';p.textContent='이 날짜에 배정된 기사가 없습니다.';box.appendChild(p);return}
 const t=document.createElement('table'),h=t.createTHead().insertRow();for(const s of ['시각','시간대','제목','순감성','대표 감정']){const th=document.createElement('th');th.textContent=s;h.appendChild(th)}
 const b=t.createTBody();for(const a of A.sort((x,y)=>x.ts<y.ts?-1:1)){const r=b.insertRow();r.insertCell().textContent=a.ts.slice(5);const w=r.insertCell(),pl=document.createElement('span');pl.className='pill';pl.textContent=a.window;w.appendChild(pl);
  const tc=r.insertCell(),ln=document.createElement('a');ln.href=a.url;ln.target='_blank';ln.rel='noopener';ln.textContent=a.title;tc.appendChild(ln);const n=r.insertCell();n.className='num';n.textContent=fmt(a.fb_net,2);r.insertCell().textContent=a.top}
 box.appendChild(t)}

function test(){const box=$('#tTest');box.replaceChildren();const R=D.model.test;if(!R.length)return;
 const t=document.createElement('table'),h=t.createTHead().insertRow();const K=['정확도','정밀도','재현율','F1','ROC-AUC'];
 for(const s of ['모델 (테스트 기간)',...K]){const th=document.createElement('th');th.textContent=s;h.appendChild(th)}
 const b=t.createTBody();for(const x of R){const r=b.insertRow();r.insertCell().textContent=x['모델'].replace(/ \((.+)\)$/,' · $1');for(const k of K){const td=r.insertCell();td.className='num';td.textContent=x[k]==null?'–':fmt(x[k],3)}}
 box.appendChild(t);
 for(const name of ['M0 통제만 (로지스틱)','A 장전뉴스 (로지스틱)']){const x=R.find(y=>y['모델']===name);if(!x)continue;
  const p=document.createElement('p');p.className='note';p.textContent=`혼동행렬 · ${name.replace(' (로지스틱)',' · 로지스틱')}`;box.appendChild(p);
  const c=document.createElement('table'),hh=c.createTHead().insertRow();for(const s of ['','예측 순매도','예측 순매수']){const th=document.createElement('th');th.textContent=s;hh.appendChild(th)}
  const bb=c.createTBody();for(const [lab,a,bv] of [['실제 순매도',x.TN,x.FP],['실제 순매수',x.FN,x.TP]]){const r=bb.insertRow();r.insertCell().textContent=lab;for(const v of [a,bv]){const td=r.insertCell();td.className='num';td.textContent=v==null?'–':String(Math.round(v))}}
  box.appendChild(c)}}

function render(){filters();tiles();const r=rows();timeChart($('#cSent'),r,'pre_fb_net','line');timeChart($('#cNet'),r,'net_ratio','bar');emo();auc();test();coef();arts()}
$('#built').textContent=`업데이트 ${D.meta.built}${D.meta.watch?' · 5분마다 자동 새로고침':''}`;
$('#theme').onclick=()=>{const r=document.documentElement,cur=r.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');r.dataset.theme=cur==='dark'?'light':'dark';render()};
render();
</script></body></html>"""


if __name__ == "__main__":
    if "--watch" in sys.argv:
        print(f"{WATCH_SEC // 60}분마다 대시보드를 다시 만듭니다. 끄려면 Ctrl+C")
        while True:
            try:
                build()
            except SystemExit as e:
                print(e)
            time.sleep(WATCH_SEC)
    else:
        build()
