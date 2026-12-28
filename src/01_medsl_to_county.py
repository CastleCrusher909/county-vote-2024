"""Sum MIT Election Data + Science Lab 2024 precinct returns (president) to county.
Independent second source for the votes. AK is summed by house district."""
import csv, io, re, sys, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
RAW = Path(__file__).resolve().parents[1] / "data"

def one(p):
    out = defaultdict(float); names = {}; labels = defaultdict(float)
    with zipfile.ZipFile(p) as z:
        n = [i for i in z.namelist() if i.endswith(".csv") and "__MACOSX" not in i]
        assert len(n) == 1, (p, n)
        for r in csv.DictReader(io.TextIOWrapper(z.open(n[0]), "utf-8", errors="replace")):
            if r["office"].strip().upper() not in ("US PRESIDENT", "PRESIDENT"): continue
            try: v = float(r["votes"].replace(",", ""))
            except ValueError: continue
            c = r["candidate"].upper()
            k = "gop" if "TRUMP" in c else "dem" if "HARRIS" in c else "oth"
            f = r["county_fips"].split(".")[0].zfill(5)
            if r["state_po"] == "AK":
                m = re.match(r"\s*(?:District )?(\d{1,3})\s*-", r["precinct"]); f = "AKHD" + (f"{int(m[1]):02d}" if m else "??")
            if f == "46113": f = "46102"          # Oglala Lakota SD, old code
            m = r["mode"].upper()
            m = "TOTAL" if m.startswith("TOTAL") else "PART"
            out[f, k, m] += v; labels[r["state_po"], k, m] += v
    return [(p.stem[:2].upper(), f, k, m, v) for (f, k, m), v in out.items()]

if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        rows = [r for part in ex.map(one, sorted((RAW/"raw/medsl").glob("*.zip"))) for r in part]
    pd.DataFrame(rows, columns=["st","fips","party","mode","votes"]).to_csv(RAW/"processed/medsl_long.csv", index=False)
