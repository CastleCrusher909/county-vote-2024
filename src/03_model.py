"""Correlations, linear regression, cross-validation, ranked misses."""
from pathlib import Path
import json, numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, LeaveOneGroupOut, cross_val_predict
from statsmodels.stats.outliers_influence import variance_inflation_factor as VIF
D = Path(__file__).resolve().parents[1] / "data/processed"
d = pd.read_csv(D/"counties.csv", dtype={"id": str}).set_index("id")
F = {"pct_ba":"Bachelor's degree or higher (%)","income":"Median household income","median_age":"Median age",
     "log_density":"Population density (log)","pct_black":"Black (%)","pct_hispanic":"Hispanic (%)",
     "pct_asian":"Asian (%)","pct_native":"Native American (%)","pct_other":"Multiracial / other (%)"}
X, y, w = d[list(F)], d.margin, d.votes2p
cv = lambda s: KFold(10, shuffle=True, random_state=s)
pred = lambda cols, s=2024: cross_val_predict(LinearRegression(), d[cols], y, cv=cv(s))
def score(p, i=None):
    i = np.ones(len(d), bool) if i is None else i
    e = (y - p)[i]; yy = y[i]; ww = w[i]
    return dict(mae=e.abs().mean(), median=e.abs().median(), rmse=(e**2).mean()**.5, r2=1-(e**2).sum()/((yy-yy.mean())**2).sum(),
        wmae=np.average(e.abs(), weights=ww), within10=100*(e.abs()<=10).mean(), winner=100*(np.sign(p[i])==np.sign(yy)).mean())

# 1. each factor alone
wc = lambda a, b: np.cov(a, b, aweights=w)[0,1]/np.sqrt(np.cov(a, aweights=w)*np.cov(b, aweights=w))
C = pd.DataFrame([{"var":k,"label":l,"r":d[k].corr(y),"rho":d[k].corr(y,"spearman"),"r_weighted":wc(d[k],y)}
                  for k,l in {**F,"pct_white":"White, non-Hispanic (%)"}.items()]).set_index("var")
# 2. all together (z-scored predictors -> points of margin per 1 SD), robust SEs clustered by state
Z = (X-X.mean())/X.std()
m = sm.OLS(y, sm.add_constant(Z)).fit(cov_type="cluster", cov_kwds={"groups": d.state.astype("category").cat.codes})
raw = sm.OLS(y, sm.add_constant(X)).fit()
C["beta"], C["lo"], C["hi"], C["p"], C["raw_coef"] = m.params, m.conf_int()[0], m.conf_int()[1], m.pvalues, raw.params
C["vif"] = pd.Series([VIF(sm.add_constant(X).values, i+1) for i in range(len(F))], index=list(F))
# 3. cross-validated prediction; every row is predicted by a model that never saw it
p = pred(list(F)); base = score(p)
C["rmse_rise_if_dropped"] = pd.Series({k: score(pred([c for c in F if c != k]))["rmse"]-base["rmse"] for k in F})
race = [k for k in F if k.startswith("pct_") and k != "pct_ba"]
S = {"main": base, "in_sample": score(m.fittedvalues), "guess_average": score(cross_val_predict(sm_mean := __import__("sklearn.dummy",fromlist=["x"]).DummyRegressor(), X, y, cv=cv(2024))),
     "race_only": score(pred(race)), "education_only": score(pred(["pct_ba"])), "without_race": score(pred([k for k in F if k not in race])),
     "without_education": score(pred([k for k in F if k!="pct_ba"])),
     "leave_state_out": score(cross_val_predict(LinearRegression(), X, y, cv=LeaveOneGroupOut(), groups=d.state)),
     "vote_weighted_fit": score(cross_val_predict(LinearRegression(), X, y, cv=cv(2024), params={"sample_weight": w})),
     "errors_not_tiny": score(p, (~d.tiny).values), "errors_tiny": score(p, d.tiny.values)}
reps = [score(pred(list(F), s))["mae"] for s in range(20)]; S["repeat_mae_range"] = [min(reps), max(reps)]
nak = d.state.ne("Alaska"); q = cross_val_predict(LinearRegression(), X[nak], y[nak], cv=cv(2024))
S["without_alaska_mae"] = float((y[nak]-q).abs().mean())
d["predicted"] = p; d["error"] = y - p; d["abs_error"] = d.error.abs()
d["leverage"] = raw.get_influence().hat_matrix_diag
d = d.sort_values("abs_error", ascending=False); d["rank"] = range(1, len(d)+1)
d.to_csv(D/"predictions.csv"); C.to_csv(D/"factors.csv"); json.dump(S, open(D/"scores.json","w"), indent=1, default=float)
if __name__ == "__main__":
    pd.set_option("display.width", 250)
    print(C.drop(columns="label").round(3).to_string()); print(pd.DataFrame({k:v for k,v in S.items() if isinstance(v,dict)}).T.round(2).to_string()); print(S["repeat_mae_range"], S["without_alaska_mae"])
    cols = ["rank","state","county","margin","predicted","error","votes2p","tiny","pct_ba","income","median_age","density","pct_black","pct_hispanic","pct_native","pct_asian","leverage"]
    print(d[cols].head(45).round(2).to_string()); print(d[~d.tiny][cols[:7]].head(5).to_string())
    print("by state:\n", d.groupby("state").agg(n=("error","size"), mean=("error","mean"), mae=("abs_error","mean")).sort_values("mean").round(1).to_string())
    print("pred range", d.predicted.min(), d.predicted.max(), "| mean error", d.error.mean(), "| >100:", (d.predicted.abs()>100).sum())
