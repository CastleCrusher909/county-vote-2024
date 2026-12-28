"""Join 2024 votes to ACS 2020-2024 5-year data on FIPS. One row per county.
Connecticut: votes, ACS and boundaries all use the 9 planning regions, so codes match.
Alaska: votes are certified by state house district, not borough. The source labels them
02001-02040, three of which (02013, 02016, 02020) are ALSO real borough codes, so a naive
join silently mismatches. Districts are joined to ACS house-district (summary level 620) data.
DC wards are summed. Kalawao HI is dropped: its votes are reported inside Maui."""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
D = Path(__file__).resolve().parents[1] / "data"

def acs(t):
    d = pd.read_csv(D/f"raw/{t}.dat", sep="|", dtype={"GEO_ID": str})
    k = d.GEO_ID.str.match(r"0500000US\d{5}$"); a = d.GEO_ID.str.match(r"620\w{4}US02\d{3}$")
    d = d[k | a].copy(); s = d.GEO_ID.str.split("US").str[1]
    d["id"] = np.where(d.GEO_ID.str.startswith("620"), "AKHD" + s.str[-2:], s)
    d = d.set_index("id").drop(columns="GEO_ID")
    assert d.index.is_unique
    return d.where(d > -1e8)           # Census missing-value sentinels -> NaN

pop, edu, race, inc, age = (acs(t) for t in ["b01003","b15003","b03002","b19013","b01002"])
R = lambda n: race[f"B03002_E{n:03d}"]
tot = R(1)
x = pd.DataFrame({"population": pop.B01003_E001,
    "pct_ba": 100*edu[[f"B15003_E{i:03d}" for i in (22,23,24,25)]].sum(axis=1)/edu.B15003_E001,
    "pct_white": 100*R(3)/tot, "pct_black": 100*R(4)/tot, "pct_native": 100*R(5)/tot,
    "pct_asian": 100*R(6)/tot, "pct_other": 100*(R(7)+R(8)+R(9))/tot, "pct_hispanic": 100*R(12)/tot,
    "income": inc.B19013_E001, "income_moe": inc.B19013_M001, "median_age": age.B01002_E001})

c = gpd.read_file(D/"raw/cnty.zip"); c["id"] = c.GEOID
s = gpd.read_file(D/"raw/aksldl.zip"); s = s[s.STATEFP == "02"].copy(); s["id"] = "AKHD" + s.SLDLST.str[-2:]
geo = pd.concat([c[c.STATEFP != "02"], s])[["id","ALAND"]].set_index("id")
x["density"] = x.population / (geo.ALAND/2589988.11)      # people per square mile
x["log_density"] = np.log10(x.density)

e = pd.read_csv(D/"raw/election_2024_tonmcg.csv", dtype={"county_fips": str})
ak, dc = e.state_name.eq("Alaska"), e.state_name.eq("District of Columbia")
e["id"] = np.where(ak, "AKHD" + e.county_fips.str[-2:], np.where(dc, "11001", e.county_fips))
e.loc[ak, "county_name"] = e.county_name.str.replace("State House", "House")
e.loc[dc, "county_name"] = "District of Columbia"
v = e.groupby("id").agg(state=("state_name","first"), county=("county_name","first"),
    gop=("votes_gop","sum"), dem=("votes_dem","sum"), total=("total_votes","sum"))
v["votes2p"] = v.gop + v.dem
v["margin"] = 100*(v.gop - v.dem)/v.votes2p               # + = Trump, - = Harris
out = v.join(x, how="left")
need = ["pct_ba","income","median_age","log_density","pct_black","pct_hispanic","pct_asian","pct_native","pct_other"]
bad = out[out[need].isna().any(axis=1)]
print("votes rows", len(v), "| no ACS match or missing value:\n", bad[["state","county","votes2p"]+need].to_string())
print("ACS counties without votes (excl. AK, PR):", [i for i in x.index if i not in v.index and i[:2] not in ("02","72")])
out = out.drop(bad.index)
out["tiny"] = out.votes2p < 1000
out.to_csv(D/"processed/counties.csv")
print("final", len(out), "| tiny", out.tiny.sum(), "| states+DC", out.state.nunique()); print(out.describe().T.to_string())
# national ACS check: published US figures vs. sums over our rows
print("pop sum", out.population.sum(), "| BA+ pop-weighted ~", np.average(out.pct_ba, weights=out.population), "| Hispanic", np.average(out.pct_hispanic, weights=out.population))
for i in ["09190","AKHD20","48301","11001","36061","15009"]: print(out.loc[i, ["county","margin","population","density","pct_ba","income"]].tolist())
