"""Download every raw input into data/raw (about 450 MB). Files already there are kept.
Optional argument: a different destination folder."""
import sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data/raw"
ACS = "https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/5YRData/acsdt5y2024-"
GEO = "https://www2.census.gov/geo/tiger/GENZ2024/shp/"
TON = "https://raw.githubusercontent.com/tonmcg/US_County_Level_Election_Results_08-24/master/"
MED = "https://raw.githubusercontent.com/MEDSL/2024-elections-official/main/individual_states/"
F = {f"{t}.dat": f"{ACS}{t}.dat" for t in "b01002 b01003 b03002 b05003d b05003i b15003 b19013".split()}
F |= {"cnty.zip": GEO+"cb_2024_us_county_20m.zip", "states.zip": GEO+"cb_2024_us_state_20m.zip", "aksldl.zip": GEO+"cb_2024_02_sldl_500k.zip",
      "election_2024_tonmcg.csv": TON+"2024_US_County_Level_Presidential_Results.csv", "election_2020.csv": TON+"2020_US_County_Level_Presidential_Results.csv",
      "t0812.csv": TON+"US_County_Level_Presidential_Results_08-16.csv", "fec_2024.xlsx": "https://www.fec.gov/documents/5645/2024presgeresults.xlsx"}
ST = "ak al ar az ca co ct dc de fl ga hi ia id il in ks ky la ma md me mi mn mo ms mt nc nd ne nh nj nm nv ny oh ok or pa ri sc sd tn tx ut va vt wa wi wv wy"
F |= {f"medsl/{s}24.zip": f"{MED}{s}24.zip" for s in ST.split()}

def get(item):
    name, url = item; p = OUT / name
    if p.exists(): return
    p.parent.mkdir(parents=True, exist_ok=True); tmp = p.with_name(p.name + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r, open(tmp, "wb") as f:
        while b := r.read(1 << 20): f.write(b)
    tmp.rename(p); print("got", name)

with ThreadPoolExecutor(8) as ex: list(ex.map(get, F.items()))
