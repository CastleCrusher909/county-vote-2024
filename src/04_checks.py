"""Sanity checks. Fails loudly if something basic is wrong; writes checks.json for the report."""
from pathlib import Path
import json, numpy as np, pandas as pd, geopandas as gpd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict
D = Path(__file__).resolve().parents[1] / "data"; K = {}
p = pd.read_csv(D/"processed/predictions.csv", dtype={"id": str}).set_index("id")
ab = gpd.read_file(D/"raw/states.zip").set_index("NAME").STUSPS
f = pd.read_excel(D/"raw/fec_2024.xlsx"); f = f[f.STATE.astype(str).str.len().eq(2) & f.TRUMP.notna()].set_index("STATE")
e = pd.read_csv(D/"raw/election_2024_tonmcg.csv", dtype={"county_fips": str}); e["st"] = e.state_name.map(ab)
t = e.groupby("st")[["votes_gop","votes_dem"]].sum(); df = pd.DataFrame({"g": t.votes_gop-f.TRUMP, "d": t.votes_dem-f.HARRIS}).loc[t.index]
K["fec_trump"], K["fec_harris"] = float(f.TRUMP.loc[t.index].sum()), float(f.HARRIS.loc[t.index].sum())
K["our_trump"], K["our_harris"] = int(e.votes_gop.sum()), int(e.votes_dem.sum())
K["states_exact"] = int(((df.g == 0) & (df.d == 0)).sum()); K["states_off"] = df[(df.g != 0) | (df.d != 0)].to_dict("index")
assert len(t) == 51 and abs(K["our_trump"]/K["fec_trump"]-1) < .001
# county level against MIT precinct sums
m = pd.read_csv(D/"processed/medsl_long.csv", dtype={"fips": str})
m = m.pivot_table(index=["st","fips","party"], columns="mode", values="votes", aggfunc="sum").max(axis=1).unstack("party").reset_index("st")
m["mm"] = 100*(m.gop-m.dem)/(m.gop+m.dem); j = p.join(m[["st","mm"]], how="inner"); j["d"] = (j.mm-j.margin).abs()
ok = j[~j.st.isin(["LA","AL","NJ","IN"])]
K["medsl_n"], K["medsl_within_0_1"], K["medsl_within_1"] = len(ok), float((ok.d <= .1).mean()*100), float((ok.d <= 1).mean()*100)
K["medsl_states"] = int(ok.st.nunique() - 1)   # minus DC
K["medsl_gt1"] = ok[ok.d > 1][["county","state","d"]].round(1).to_dict("records"); K["oregon_max_diff"] = float(j[j.st == "OR"].d.max())
# structure
assert p.index.is_unique and p.margin.between(-100, 100).all() and np.allclose(p.margin-p.predicted, p.error)
R = [c for c in p if c.startswith("pct_") and c != "pct_ba"]; assert np.allclose(p[R].sum(axis=1), 100)
assert (p.state == "Connecticut").sum() == 9 and (p.state == "Alaska").sum() == 40
# is the leftover error regional / non-linear?
F = ["pct_ba","income","median_age","log_density","pct_black","pct_hispanic","pct_asian","pct_native","pct_other"]; cv = KFold(10, shuffle=True, random_state=2024)
mae = lambda q: float(np.abs(p.margin-q).mean()); X = p[F]
assert abs(mae(p.predicted) - json.load(open(D/"processed/scores.json"))["main"]["mae"]) < 1e-9
K["mae_with_state"] = mae(cross_val_predict(LinearRegression(), pd.concat([(X-X.mean())/X.std(), pd.get_dummies(p.state, dtype=float)], axis=1), p.margin, cv=cv))
K["mae_trees"] = mae(cross_val_predict(HistGradientBoostingRegressor(random_state=0), X, p.margin, cv=cv))
K["more_votes_than_people"] = p[p.total > p.population][["county","state","total","population"]].to_dict("records")
K["predicted_range"] = [float(p.predicted.min()), float(p.predicted.max())]; K["trump_share_of_rows"] = float((p.margin > 0).mean()*100)
K["tiny_in_top25"] = int(p[p["rank"] <= 25].tiny.sum()); K["tiny_in_top100"] = int(p[p["rank"] <= 100].tiny.sum())
json.dump(K, open(D/"processed/checks.json","w"), indent=1, default=float); print(json.dumps(K, indent=1, default=float))
