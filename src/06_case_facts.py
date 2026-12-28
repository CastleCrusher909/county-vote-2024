"""Voting history and citizenship figures quoted for the five counties in the report."""
from pathlib import Path
import pandas as pd
D = Path(__file__).resolve().parents[1] / "data"
a = pd.read_csv(D/"raw/t0812.csv", dtype={"fips_code": str}).set_index("fips_code")
b = pd.read_csv(D/"raw/election_2020.csv", dtype={"county_fips": str}).set_index("county_fips")
p = pd.read_csv(D/"processed/predictions.csv", dtype={"id": str}).set_index("id")
m = lambda r, d: round(float(100*(r-d)/(r+d)), 1)
print("Two-party margin, + = Republican")
for i in ["13117", "06045", "48507", "27075", "50025"]:
    h = {y: m(a.loc[i, f"gop_{y}"], a.loc[i, f"dem_{y}"]) for y in (2008, 2012, 2016)}
    print(p.county[i], h | {2020: m(b.votes_gop[i], b.votes_dem[i]), 2024: round(float(p.margin[i]), 1)})
print("Non-citizen share of adults")
for t, who, ids in [("b05003d", "Asian", {"13117": "Forsyth GA"}), ("b05003i", "Hispanic", {"48195": "Hansford TX", "48507": "Zavala TX"})]:
    d = pd.read_csv(D/f"raw/{t}.dat", sep="|").set_index("GEO_ID"); E = lambda g, n: d.loc[g, f"{t.upper()}_E{n:03d}"]
    for g, n in {**{"0500000US"+k: v for k, v in ids.items()}, "0100000US": "US"}.items():
        print(who, n, f"{100*(E(g,12)+E(g,23))/(E(g,8)+E(g,19)):.0f}%")
