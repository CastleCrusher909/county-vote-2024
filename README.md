# What predicts a county's 2024 presidential vote?

A linear regression of the 2024 Trump–Harris two-party margin on Census demographics (education, race/ethnicity, income, age, density), cross-validated so every county is predicted by a model that didn't see it.

- **Best predictors:** education and race/ethnicity.
- **Average miss:** 14.4 points. Adding the state cuts it to 9.0.
- **Biggest miss:** Forsyth County, Georgia (predicted Harris +33, voted Trump +33).

**To read the report,** download `report.html` and open it in a browser. GitHub shows only its source code. It includes the error map, the ranked misses, sources, checks and limitations.

`data/processed/predictions.csv` has every county's actual margin, prediction, error and rank.

## Rebuild
Raw data (about 450 MB) isn't in this repo; the first script downloads it. Built with Python 3.13.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
for f in src/0*.py; do .venv/bin/python "$f" || break; done
```

## Data
Votes: [Tony McGovern's county compilation](https://github.com/tonmcg/US_County_Level_Election_Results_08-24), checked against the [FEC](https://www.fec.gov/documents/5645/2024presgeresults.xlsx) and [MIT Election Data + Science Lab](https://github.com/MEDSL/2024-elections-official). Demographics and boundaries: US Census Bureau, ACS 2020–2024 5-year and 2024 cartographic files.

Alaska is modeled by state house district, not borough, because that is how it reports votes.
