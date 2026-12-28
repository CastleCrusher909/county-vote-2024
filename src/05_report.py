"""Build the self-contained report.html (inline SVG, no external requests)."""
from pathlib import Path
import json, html, numpy as np, pandas as pd, geopandas as gpd
ROOT = Path(__file__).resolve().parents[1]; D = ROOT/"data"
p = pd.read_csv(D/"processed/predictions.csv", dtype={"id": str}).set_index("id")
C = pd.read_csv(D/"processed/factors.csv").set_index("var"); S = json.load(open(D/"processed/scores.json")); K = json.load(open(D/"processed/checks.json"))
M = S["main"]; esc = html.escape
def side(v, n=0):
    r = round(v, n); return "Tie" if r == 0 else f"{'Trump' if r > 0 else 'Harris'} +{abs(r):.{n}f}"
def miss(v): return f"{abs(v):.0f} pts more {'Trump' if v > 0 else 'Harris'}"
def link(u, t): return f'<a href="{esc(u)}">{esc(t)}</a>'

# ---------- map ----------
g = gpd.read_file(D/"raw/cnty.zip"); g["id"] = g.GEOID
ak = gpd.read_file(D/"raw/aksldl.zip"); ak = ak[ak.STATEFP == "02"].copy(); ak["id"] = "AKHD"+ak.SLDLST.str[-2:]
st = gpd.read_file(D/"raw/states.zip")
low = g[(g.STATEFP.astype(int) < 60) & ~g.STATEFP.isin(["02","15"])].to_crs(5070)
W, H = 960, 600; x0, y0, x1, y1 = low.total_bounds; k = min(W/(x1-x0), (H-10)/(y1-y0)); YM = y1
def T(a, s, ox, oy, minx, maxy): return a.assign(geometry=a.geometry.affine_transform([s, 0, 0, -s, ox-minx*s, oy+maxy*s])).set_crs(None, allow_override=True)
A = ak.to_crs(3338); A["geometry"] = A.simplify(4000); b = A.total_bounds; A = T(A, k*.36, 0, 462, b[0], b[3])
Hh = g[(g.STATEFP == "15") & (g.GEOID != "15005")].cx[-161:-154, 18:23].to_crs("ESRI:102007"); b = Hh.total_bounds; Hh = T(Hh, k, 235, 520, b[0], b[3])
L = T(low, k, 0, 5, x0, YM); SB = T(st[(st.STATEFP.astype(int) < 60) & ~st.STATEFP.isin(["02","15"])].to_crs(5070), k, 0, 5, x0, YM)
def path(geom):
    out = []
    for poly in getattr(geom, "geoms", [geom]):
        if poly.is_empty or poly.geom_type != "Polygon": continue
        for ring in [poly.exterior, *poly.interiors]:
            q = [f"{x:.1f},{y:.1f}" for x, y in ring.coords]; q = [a for i, a in enumerate(q) if i == 0 or a != q[i-1]]
            if len(q) > 2: out.append("M"+"L".join(q)+"Z")
    return "".join(out)
cuts = [-40, -25, -10, 10, 25, 40]
ids = list(p.index); pos = {i: n for n, i in enumerate(ids)}; paths = []; drawn = set()
for i, geo in pd.concat([L[["id","geometry"]], A[["id","geometry"]], Hh[["id","geometry"]]]).itertuples(index=False):
    d = path(geo)
    if not d: continue
    if i in pos: paths.append(f'<path class="e{np.digitize(p.error[i], cuts)}" data-i="{pos[i]}" d="{d}"/>'); drawn.add(i)
    else: paths.append(f'<path class="na" d="{d}"/>')
print("not drawn (too small at this scale):", sorted(set(ids)-drawn))
MAP = f'<svg viewBox="0 0 {W} {H}" class="map" role="img" aria-label="Map of model error by county">{"".join(paths)}<path class="stb" d="{"".join(path(q) for q in SB.geometry)}"/></svg>'
LEG = "".join(f'<span><i class="e{n}"></i>{t}</span>' for n, t in enumerate(["40+ more Harris","25–40","10–25","within 10","10–25","25–40","40+ more Trump"]))

# ---------- factor bars ----------
order = C.dropna(subset=["beta"]).beta.abs().sort_values(ascending=False).index.tolist()
def bars(col, lim, title, dec, rows, whisk=False):
    w, lab, rh = 470, 185, 30; mid = lab+(w-lab)/2; sc = (w-lab)/2/lim; h = rh*len(rows)+30; o = [f'<line class="ax" x1="{mid}" x2="{mid}" y1="4" y2="{h-26}"/>']
    for n, v in enumerate(rows):
        val, y = C.loc[v, col], 6+n*rh; bw = abs(val)*sc; xx = mid if val > 0 else mid-bw; r = min(4, bw)
        dd = f"M{mid},{y}H{mid+bw-r:.1f}q{r},0 {r},{r}V{y+18-r}q0,{r} -{r},{r}H{mid}Z" if val > 0 else f"M{mid},{y}H{mid-bw+r:.1f}q-{r},0 -{r},{r}V{y+18-r}q0,{r} {r},{r}H{mid}Z"
        tip = f"{C.label[v]}|{title}: {val:+.{dec}f}" + (f"|95% range {C.lo[v]:+.1f} to {C.hi[v]:+.1f}" if whisk else f"|Weighted by votes: {C.r_weighted[v]:+.2f}|Rank correlation: {C.rho[v]:+.2f}")
        edge = (min(C.lo[v], val) if val < 0 else max(C.hi[v], val)) if whisk else val
        o.append(f'<g data-t="{esc(tip)}"><rect x="0" y="{y-6}" width="{w}" height="{rh}" fill="transparent"/><text class="lb" x="0" y="{y+13}">{esc(C.label[v])}</text><path class="{"gop" if val > 0 else "dem"}" d="{dd}"/>'
                 + (f'<line class="wk" x1="{mid+C.lo[v]*sc:.1f}" x2="{mid+C.hi[v]*sc:.1f}" y1="{y+9}" y2="{y+9}"/>' if whisk else "")
                 + f'<text class="vl" x="{mid+edge*sc+(5 if val > 0 else -5):.1f}" y="{y+13}" text-anchor="{"start" if val > 0 else "end"}">{val:+.{dec}f}</text></g>')
    o.append(f'<text class="tk" x="{mid-8}" y="{h-6}" text-anchor="end">← more Harris</text><text class="tk" x="{mid+8}" y="{h-6}">more Trump →</text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{esc(title)}">{"".join(o)}</svg>'
B1 = bars("r", 1.0, "Correlation", 2, ["pct_white"]+order); B2 = bars("beta", 36, "Points of margin per typical step", 1, order, True)
FT = "".join(f"<tr><td>{esc(r.label)}</td><td>{r.r:+.2f}</td><td>{r.r_weighted:+.2f}</td><td>{'—' if pd.isna(r.beta) else f'{r.beta:+.1f}'}</td><td>{'—' if pd.isna(r.beta) else f'{r.lo:+.1f} to {r.hi:+.1f}'}</td><td>{'—' if pd.isna(r.beta) else f'{r.rmse_rise_if_dropped:+.2f}'}</td></tr>" for r in C.loc[order+["pct_white"]].itertuples())

# ---------- model comparison ----------
cmp = [("Guess the average county", S["guess_average"]["mae"]),("Education only", S["education_only"]["mae"]),("Race/ethnicity only", S["race_only"]["mae"]),("Everything except race/ethnicity", S["without_race"]["mae"]),
       ("Everything except education", S["without_education"]["mae"]),("Whole state held out", S["leave_state_out"]["mae"]),("All nine factors (main model)", M["mae"]),("All nine factors + which state", K["mae_with_state"])]
o = []
for n, (l, v) in enumerate(cmp):
    y = 4+n*30; bw = v*15; o.append(f'<g data-t="{esc(l)}|Typical miss: {v:.1f} points"><text class="lb" x="0" y="{y+13}">{esc(l)}</text><path class="{"s1" if "main" in l else "mut"}" d="M230,{y}H{226+bw:.1f}q4,0 4,4v10q0,4 -4,4H230Z"/><text class="vl" x="{236+bw:.1f}" y="{y+13}">{v:.1f}</text></g>')
CMP = f'<svg viewBox="0 0 680 {30*len(cmp)+6}" role="img" aria-label="Average miss by model">{"".join(o)}</svg>'

# ---------- scatter ----------
sx = lambda v: 50+(v+100)*2.95; sy = lambda v: 420-(v+100)*2.0; o = []
for v in (-100,-50,0,50,100):
    t = side(v) if v else "Even"; o.append(f'<line class="gr" x1="50" x2="640" y1="{sy(v)}" y2="{sy(v)}"/><text class="tk" x="44" y="{sy(v)+4}" text-anchor="end">{t.replace("Trump ","T").replace("Harris ","H")}</text><text class="tk" x="{sx(v)}" y="438" text-anchor="middle">{t.replace("Trump ","T").replace("Harris ","H")}</text>')
for i, r in p.iloc[::-1].iterrows(): o.append(f'<circle class="{"hot" if i in ("13117","06045","48507","27075","50025") else "dot"}" data-i="{pos[i]}" cx="{sx(r.predicted):.1f}" cy="{sy(r.margin):.1f}" r="{5 if i in ("13117","06045","48507","27075","50025") else 3}"/>')
o.append(f'<line class="ref" x1="{sx(-100)}" y1="{sy(-100)}" x2="{sx(100)}" y2="{sy(100)}"/><text class="tk" x="{sx(97)}" y="{sy(100)-6}" text-anchor="end">Perfect prediction</text>')
for i, t, dx, an in [("13117","Forsyth, GA",-9,"end"),("06045","Mendocino, CA",9,"start"),("48507","Zavala, TX",9,"start"),("27075","Lake, MN",9,"start"),("50025","Windham, VT",-9,"end")]:
    o.append(f'<text class="pt" x="{sx(p.predicted[i])+dx:.1f}" y="{sy(p.margin[i])+4:.1f}" text-anchor="{an}">{t}</text>')
o.append('<text class="tk" x="345" y="458" text-anchor="middle">Predicted margin</text><text class="tk" x="50" y="12">Actual margin</text>')
SC = f'<svg viewBox="0 0 660 464" role="img" aria-label="Predicted against actual margin">{"".join(o)}</svg>'

# ---------- tables ----------
def row(r): return f'<tr class="{"tiny" if r.tiny else ""}"><td>{r.rank}</td><td>{esc(r.county)}, {esc(r.state)}{" <b class=tag>tiny</b>" if r.tiny else ""}</td><td>{side(r.margin)}</td><td>{side(r.predicted)}</td><td>{miss(r.error)}</td><td>{r.votes2p:,}</td></tr>'
q = p.reset_index(); q = q[["rank","county","state","margin","predicted","error","votes2p","tiny"]]
RT = "".join(row(r) for r in q.head(30).itertuples()); TT = "".join(row(r) for r in q[q.tiny].head(10).itertuples())
s = p.groupby("state").agg(n=("error","size"), e=("error","mean")).query("n>=5").sort_values("e")
def stl(z): return ", ".join(f"{a} ({abs(b):.0f})" for a, b in z)
SH, ST = stl(s.e.head(6).items()), stl(s.e.tail(6)[::-1].items())
V = p.groupby("state").error; vt = p[p.state == "Vermont"].error
assert (vt < 0).all() and len(vt) == 14

# ---------- five cases ----------
def case(i, name, facts, guess, src):
    r = p.loc[i]
    return f'''<article><h3>{name}</h3><p class="nums">Voted <b>{side(r.margin)}</b>. Model said <b>{side(r.predicted)}</b>. Miss: <b>{abs(r.error):.0f} points</b> (rank {int(r["rank"])}, {int(r.votes2p):,} votes).</p>
<p><span class="k">Known</span> {facts}</p><p><span class="k g">Guess</span> {guess}</p><p class="src">Sources: {src}</p></article>'''
ACS = link("https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/","Census ACS 2020–2024"); VH = link("https://github.com/tonmcg/US_County_Level_Election_Results_08-24","county results 2008–2024")
CASES = "".join([
 case("13117","Forsyth County, Georgia","Wealthy, 57% college-educated and 20% Asian, which nationally points to Harris. It was far more Republican not long ago: Romney won it by 64 points in 2012, against Trump's 33 in 2024. It grew from 175,511 people in 2010 to 251,283 in 2020. About 48% of its Asian adults are not citizens and so can't vote, against 28% nationally.",
  "The Census counts residents, not voters, so the model probably overrates how much the newcomers can vote. College-educated suburbs in the South also look more Republican than the national pattern: Williamson, TN and Collin, TX miss the same way by about 55 points.",
  f'{ACS} (tables B15003, B03002, B05003D); {VH}; {link("https://www.georgiaencyclopedia.org/articles/counties-cities-neighborhoods/forsyth-county/","New Georgia Encyclopedia")}; {link("https://www.ajc.com/politics/opinion-immigrant-population-fueling-democratic-rise-in-forsyth-county/CCADLDKAAVHOHKBM5475VMVMYM","AJC opinion column, 2023")}'),
 case("06045","Mendocino County, California","Rural, with about average education and income, which nationally points to Trump. Cheap land drew back-to-the-land settlers there in the 1960s and 70s, and cannabis became a major business. Local oral histories describe that group pushing law changes, including an early county ban on GMO crops.",
  "The settlers and the culture they built probably left a lasting liberal lean that no Census question captures. Neighboring Humboldt and nearby Sonoma both miss by 53 points the same way, so this looks regional.",
  f'{ACS}; {link("https://localnewsmatters.org/2026/06/13/charlie-harris-book-mendo-explores-mendocino-countys-pot-boom-and-bust/","Local News Matters")}; {link("https://current.org/local-that-works/promise-of-paradise-back-to-the-land-oral-histories-of-mendocino-county/","Current: Mendocino oral histories")}'),
 case("48507","Zavala County, Texas","93% Hispanic, and only 11% have a bachelor's degree. Its seat, Crystal City, was the birthplace of La Raza Unida, a 1970s Mexican American political party that won most local offices. The Democratic lead has collapsed, from 68 points in 2012 to 14 in 2024.",
  "Old party loyalty is probably fading more slowly here than elsewhere. The deeper problem is that the model uses one number for “Hispanic” everywhere. Hansford County in the Panhandle is 50% Hispanic, voted Trump +85, and misses by 60 points the <em>other</em> way. About 32% of Hispanic adults there aren't citizens, against 5% in Zavala, so the two electorates differ more than the populations do.",
  f'{ACS} (B03002, B05003I); {VH}; {link("https://www.texastribune.org/2022/09/19/la-raza-unida-texas","Texas Tribune")}; {link("https://en.wikipedia.org/wiki/Crystal_City,_Texas","Wikipedia: Crystal City")}'),
 case("27075","Lake County, Minnesota","Older, very white and rural, on the Lake Superior shore. Its largest town, Two Harbors, elected Socialist mayors in the 1910s. Northern Minnesota was long a Democratic stronghold, and the county went from Democratic +22 in 2012 to +2 in 2016, then held at +4 in 2024.",
  "Leftover labor-era loyalty, perhaps plus North Shore newcomers and retirees. I have no direct evidence for the second part. One fact cuts against a simple “union miners” story: the taconite operation in Silver Bay only unionized in 2023.",
  f'{VH}; {link("https://en.wikipedia.org/wiki/List_of_elected_socialist_mayors_in_the_United_States","Wikipedia: Socialist mayors")}; {link("https://www.pbs.org/newshour/show/how-northern-minnesota-went-from-democratic-stronghold-to-battleground","PBS NewsHour")}; {link("https://m.usw.org/press-release/workers-at-cleveland-cliffs-northshore-mining-join-usw/","United Steelworkers, 2023")}'),
 case("50025","Windham County, Vermont",f"All 14 Vermont counties missed toward Harris, by {abs(vt.mean()):.0f} points on average, the most of any state. Windham was an early center of the 1970s commune movement, including Total Loss Farm in Guilford. In a Pew survey, 46% of Vermonters reported no religious affiliation, the second-highest share of any state.",
  "Low religiosity and decades of liberal in-migration are the likeliest missing pieces. The model has no religion variable because the ACS doesn't ask, so I couldn't test this.",
  f'{ACS}; {link("https://www.vermontpublic.org/programs/2016-12-19/slayton-back-to-the-landers","Vermont Public")}; {link("https://www.sevendaysvt.com/arts-culture/hippie-havens-2134607/","Seven Days")}; {link("https://vtdigger.org/2025/10/09/fewer-vermonters-report-religious-affiliation-in-nationwide-survey/","VTDigger on Pew data")}')])

data = [[f"{r.county}, {r.state}", round(r.margin, 1), round(r.predicted, 1), int(r.votes2p), int(r.tiny)] for r in p.itertuples()]
CSS = """:root{color-scheme:light;--bg:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--s1:#257de0;--mut:#c2c2c2;--gop:#ec4647;--dem:#257de0;--e0:#0f4a96;--e1:#338ced;--e2:#9dc8f7;--e3:#efefef;--e4:#f7b7b2;--e5:#ec4647;--e6:#8f1d1e;--na:#c9c9c9}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--ink:#efefef;--ink2:#a6a6a6;--grid:#303030;--axis:#474747;--s1:#338ced;--mut:#5a5a5a;--gop:#eb6263;--dem:#338ced;--e0:#b6d5f8;--e1:#338ced;--e2:#174a86;--e3:#383838;--e4:#7a2f30;--e5:#eb6263;--e6:#f9c4c0;--na:#777}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}main{max-width:1000px;margin:auto;padding:40px 20px 80px}h1{font-size:32px;line-height:1.2;margin:0 0 12px;text-wrap:balance}h2{font-size:23px;margin:52px 0 8px}h3{font-size:17px;margin:0 0 4px}p,li{max-width:72ch}a{color:var(--s1)}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:20px;margin:28px 0}.kpi b{display:block;font-size:30px;line-height:1.2;font-weight:600}.kpi span,.note,.src{color:var(--ink2);font-size:14px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:32px}svg{width:100%;height:auto;display:block}.scroll{overflow-x:auto}
text{fill:var(--ink);font-size:13px}.tk{fill:var(--ink2);font-size:12px}.pt{font-weight:600;font-size:12px;paint-order:stroke;stroke:var(--bg);stroke-width:3px}.vl{font-variant-numeric:tabular-nums}
.ax{stroke:var(--axis)}.gr{stroke:var(--grid)}.wk{stroke:var(--ink);stroke-width:1.5}.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}.gop{fill:var(--gop)}.dem{fill:var(--dem)}.s1{fill:var(--s1)}.mut{fill:var(--mut)}.dot{fill:var(--s1);opacity:.3}.hot{fill:#f47230;stroke:var(--bg);stroke-width:2}
.map path{stroke:var(--bg);stroke-width:.25}.map .stb{fill:none;stroke:var(--ink2);stroke-width:.7;pointer-events:none}.map .na{fill:var(--na)}.map [data-i]:hover{stroke:var(--ink);stroke-width:1.5}
.leg{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:13px;color:var(--ink2);margin:10px 0}.leg i{display:inline-block;width:14px;height:14px;margin-right:5px;vertical-align:-2px;border-radius:3px;border:1px solid var(--grid)}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--grid)}th{color:var(--ink2);font-weight:500}.tag{font-size:12px;font-weight:500;border:1px solid var(--axis);border-radius:4px;padding:0 5px;margin-left:4px}.hide .tiny{display:none}
article{border-top:1px solid var(--grid);padding:20px 0 8px}.nums{margin:0 0 8px}.k{font-weight:600}.k::after{content:":"}.g{font-style:italic}summary{cursor:pointer;color:var(--ink2);margin:14px 0}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:13px;line-height:1.45;padding:8px 10px;border-radius:6px;display:none;max-width:280px;z-index:9}"""
CSS += "".join(f".e{n}{{fill:var(--e{n});background:var(--e{n})}}" for n in range(7))
JS = """const D=__D__,tip=document.getElementById('tip'),sd=v=>Math.abs(v)<.05?'Tie':(v>0?'Trump +':'Harris +')+Math.abs(v).toFixed(1);
function show(e){const a=e.target.closest('[data-i],[data-t]');if(!a){tip.style.display='none';return}let L;if(a.dataset.i){const d=D[a.dataset.i],m=d[1]-d[2];L=[d[0]+(d[4]?' (tiny)':''),'Actual: '+sd(d[1]),'Predicted: '+sd(d[2]),'Miss: '+Math.abs(m).toFixed(1)+' pts more '+(m>0?'Trump':'Harris'),d[3].toLocaleString()+' two-party votes']}else L=a.dataset.t.split('|');
tip.replaceChildren(...L.map((t,i)=>{const n=document.createElement(i?'div':'strong');n.textContent=t;return n}));tip.style.display='block';const r=tip.getBoundingClientRect();tip.style.left=Math.max(4,Math.min(e.clientX+14,innerWidth-r.width-8))+'px';tip.style.top=(e.clientY+r.height+20>innerHeight?e.clientY-r.height-10:e.clientY+14)+'px'}
document.addEventListener('pointermove',show);document.addEventListener('pointerdown',show);addEventListener('scroll',()=>tip.style.display='none',{passive:true});document.getElementById('ht').onchange=e=>document.getElementById('rk').classList.toggle('hide',e.target.checked)""".replace("__D__", json.dumps(data, separators=(",",":")).replace("</","<\\/"))
HTML = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>What predicts a county's 2024 vote?</title><style>{CSS}</style></head><body><main>
<h1>Education and race best predict how a county voted in 2024, but its state matters a lot too</h1>
<p>A linear model using nine Census measures explains about two-thirds of the difference between counties in the Trump–Harris margin. Its typical miss is {M['mae']:.0f} points, and those misses follow a clear regional pattern.</p>
<div class="kpi"><div><b>{M['mae']:.1f} points</b><span>average miss on counties the model hadn't seen (half are within {M['median']:.1f})</span></div><div><b>{100*M['r2']:.0f}%</b><span>of the variation in margins explained</span></div><div><b>{M['winner']:.0f}%</b><span>of county winners called correctly; always saying Trump gets {K['trump_share_of_rows']:.0f}%</span></div><div><b>{len(p):,}</b><span>places: 3,111 counties, DC and 40 Alaska house districts</span></div></div>
<p class="note">“Margin” is Trump's share minus Harris's share of the votes cast for those two. Going from Trump +10 to Trump +24 is a 14-point miss.</p>

<h2>Which factors matter most</h2>
<p>Education is the strongest single signal among these factors, both alone and with the others held equal. Black population share is close behind once everything is in the model, and removing it hurts the predictions slightly more than removing education. Race and ethnicity as a group matter more than education.</p>
<div class="two"><figure style="margin:0"><h3>Each factor alone</h3><p class="note">Correlation with Trump's margin, from −1 to +1</p>{B1}</figure><figure style="margin:0"><h3>All factors together</h3><p class="note">Change in margin, in points, for a typical-sized increase (one standard deviation), others held equal. Lines show 95% ranges.</p>{B2}</figure></div>
<p>Income flips. Alone, richer counties lean Harris. Among counties with similar education, race and density, richer ones lean slightly Trump. Age flips the same way.</p>
<p class="note">White share is left out of the combined model because the race shares add up to 100%. The other race effects are therefore measured against white, non-Hispanic residents.</p>
<details><summary>Show the numbers</summary><div class="scroll"><table><tr><th>Factor</th><th>Correlation</th><th>Weighted by votes</th><th>Effect in model (points)</th><th>95% range</th><th>Added error if removed (RMSE)</th></tr>{FT}</table></div></details>

<h2>How good the predictions are</h2>
<p>The counties were split into 10 groups. Each group was predicted by a model fitted only on the other nine. Repeating this with 20 different random splits gave an average miss between {S['repeat_mae_range'][0]:.1f} and {S['repeat_mae_range'][1]:.1f} points every time.</p>
<h3 style="margin-top:24px">Average miss, in points, by what the model knows</h3><div style="max-width:720px">{CMP}</div>
<p>Telling the model which state a county is in cuts the miss from {M['mae']:.1f} to {K['mae_with_state']:.1f} points. So much of what these demographics miss is regional. Religion, history and local party loyalty are plausible candidates, but I didn't test them.</p>
<h3 style="margin-top:24px">Predicted against actual margin</h3><p class="note">Each dot is a county. Above the line means more Trump than predicted. Orange dots are the five looked at below.</p><div style="max-width:760px">{SC}</div>

<h2>Where the model misses</h2>
<p>Red places voted more for Trump than their demographics suggest, and blue places more for Harris. Red does not mean Trump won there.</p>
<div class="leg">{LEG}<span><i style="background:var(--na)"></i>no data</span></div>{MAP}
<p class="note">Hover or tap for details. Alaska is shown by state house district and, like Hawaii, is not to scale.</p>
<p><b>More Harris than predicted, average points:</b> {SH}.<br><b>More Trump than predicted:</b> {ST}.</p>

<h2>The 30 biggest misses</h2>
<p>“Tiny” means fewer than 1,000 two-party votes. Tiny places miss by {S['errors_tiny']['mae']:.0f} points on average against {S['errors_not_tiny']['mae']:.0f} elsewhere, because a few people swing the result and Census survey estimates are shaky there. They are still a small part of the list: {K['tiny_in_top100']} of the top 100.</p>
<label class="note"><input type="checkbox" id="ht"> Hide tiny counties</label><div class="scroll"><table id="rk"><tr><th>Rank</th><th>County</th><th>Actual</th><th>Predicted</th><th>Miss</th><th>Votes</th></tr>{RT}</table></div>
<details><summary>Show the 10 biggest misses among tiny places</summary><div class="scroll"><table><tr><th>Rank</th><th>County</th><th>Actual</th><th>Predicted</th><th>Miss</th><th>Votes</th></tr>{TT}</table></div></details>

<h2>Five misses worth a closer look</h2>
<p>These all rank in the top 10. I chose them to cover different kinds of failure, and skipped near-repeats and tiny places. The explanations are guesses that fit the facts; this analysis can't prove them.</p>{CASES}

<h2>Checks</h2><ul>
<li>State totals match the Federal Election Commission's official results exactly in {K['states_exact']} of 51 cases. The rest: Oregon is short by about 21,000 votes, Virginia is over by about 2,600 (MIT's count matches mine there), and Alaska, New Hampshire and Massachusetts differ by under 400 each. National totals are within 0.02%.</li>
<li>I compared county margins with a second source, MIT's precinct returns, in the {K['medsl_states']} states and DC where that file could be used ({K['medsl_n']:,} places). {K['medsl_within_0_1']:.0f}% agree within 0.1 point. Louisiana, Alabama, New Jersey and Indiana were left out because MIT's totals there don't match the official ones, and Connecticut because MIT uses the old county codes.</li>
<li>Three counties differ by over 1 point. In Jackson County, Missouri, MIT files Kansas City separately. Cumberland, Maine differs by 1.1. Sherman, Texas (tiny, rank 26) differs by 4.7, which I didn't resolve.</li>
<li>Oregon's shortfall moves no county there by more than {K['oregon_max_diff']:.1f} points.</li>
<li>No prediction falls outside the possible range, and the average error is about zero. Dropping Alaska barely changes the average miss ({S['without_alaska_mae']:.1f}).</li></ul>

<h2>Data choices and limits</h2><ul>
<li><b>Counties, not people.</b> A pattern across counties doesn't show how any group of individuals voted, and none of this shows cause.</li>
<li><b>Alaska.</b> The state reports votes by house district, and nearly half can't be placed in a borough. I matched its 40 districts to Census data for the same districts instead of estimating borough votes.</li>
<li><b>Connecticut.</b> The votes and Census data both use the state's nine planning regions, so they line up.</li>
<li><b>Dropped.</b> Kalawao, Hawaii has no separate vote count. De Baca, New Mexico (855 votes) has no published median income.</li>
<li><b>Residents, not voters.</b> Census figures include children and non-citizens, and the 2020–2024 average is an estimate with a margin of error. In Loving, Texas, 97 votes were cast but the Census estimate is 33 residents.</li>
<li><b>Every county counts the same.</b> Loving, Texas weighs as much as Los Angeles. Weighting by votes, density edges out education as the strongest single correlation, and the average miss is {M['wmae']:.1f}.</li>
<li><b>Straight lines only.</b> A more flexible model (boosted trees) on the same nine factors misses by {K['mae_trees']:.1f}, so some real patterns are curved or depend on combinations.</li>
<li><b>Vote source.</b> County votes come from a public compilation of Fox News results, not from the states directly. That is why I checked them against two others.</li></ul>
<h2>Sources</h2><ul><li>{VH}, compiled by Tony McGovern</li><li>{ACS}: tables B01002, B01003, B03002, B05003D, B05003I, B15003, B19013</li><li>{link("https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html","Census 2024 boundary files")}: maps and land area</li><li>{link("https://www.fec.gov/documents/5645/2024presgeresults.xlsx","FEC official 2024 presidential results")}</li><li>{link("https://github.com/MEDSL/2024-elections-official","MIT Election Data + Science Lab 2024 precinct returns")}</li></ul>
</main><div id="tip" role="status"></div><script>{JS}</script></body></html>"""
(ROOT/"report.html").write_text(HTML); print("report", round(len(HTML)/1e6, 2), "MB")
