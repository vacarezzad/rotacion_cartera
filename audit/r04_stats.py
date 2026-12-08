"""Paso 7: robustez estadística (IC, bootstrap por bloques con H0 impuesta, IC de diferenciales, pruebas múltiples)."""
import glob
import numpy as np
import pandas as pd
from scipy import stats
from common import *  # noqa
import engine as EN
from metrics import perf, yearly

rng = np.random.default_rng(7)
assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX", "BIL"])
P = pd.read_pickle(os.path.join(OUT, "preds_u30.pkl"))
S, E = scores_from(P, p, assets)
cur = pd.read_csv(os.path.join(OUT, "02_curvas.csv"), index_col=0, parse_dates=True)
base = {c.split(" | ")[1]: cur[c] for c in cur.columns if c.startswith("base")}
T1, E4, MOM = base["7 E4 + sorpresa (estrategia)"], base["5 E4 sin sorpresa"], base["3 Momentum 12-1 top5"]
SPY, EW, SUR = base["1 SPY buy&hold (retorno total)"], base["2 B&H equiponderado universo (rebal. trimestral)"], base["6 Sorpresa sin E4"]

# ---------------- IC cross-seccional en fechas de rebalanceo (no solapadas)
O = p["open"][assets]
f63 = O.shift(-64) / O.shift(-1) - 1
reb = EN.rebalance_dates(O.index, S["E4 + sorpresa (T1)"].index[0])
reb = [d for d in reb if f63.loc[d].notna().sum() > 10]
ic_rows, ic_series = [], {}
for n, sc in [("E4 + sorpresa", S["E4 + sorpresa (T1)"]), ("E4", S["E4 sin sorpresa"]), ("Sorpresa", S["Sorpresa sin E4"]),
              ("Momentum 12-1", S["Momentum 12-1"]), ("Retorno 3m", S["Top 5 retorno 3m"])]:
    ic = pd.Series({d: stats.spearmanr(sc.loc[d], f63.loc[d], nan_policy="omit")[0] for d in reb})
    ic_series[n] = ic
    # también IC diario (solapado) con t de Newey-West
    daily = pd.Series({d: stats.spearmanr(sc.loc[d], f63.loc[d], nan_policy="omit")[0]
                       for d in sc.index[::5] if f63.loc[d].notna().sum() > 10}).dropna()
    import statsmodels.api as sm
    nw = sm.OLS(daily.values, np.ones(len(daily))).fit(cov_type="HAC", cov_kwds={"maxlags": 13})
    ic_rows.append({"señal": n, "IC medio (trimestral, no solapado)": ic.mean(), "desvío": ic.std(),
                    "IC IR": ic.mean() / ic.std(), "t (n trimestres)": ic.mean() / ic.std() * np.sqrt(ic.notna().sum()),
                    "% IC>0": (ic > 0).mean(), "n": int(ic.notna().sum()),
                    "IC medio semanal (solapado)": daily.mean(), "t Newey-West semanal": nw.tvalues[0]})
icr = pd.DataFrame(ic_rows)
icr.to_csv(os.path.join(OUT, "04_ic.csv"), index=False)
pd.DataFrame(ic_series).to_csv(os.path.join(OUT, "04_ic_series.csv"))
print(icr.round(3).to_string(index=False))


# ---------------- bootstrap circular por bloques
def cbb_idx(n, L, B):
    k = int(np.ceil(n / L))
    st = rng.integers(0, n, size=(B, k))
    idx = (st[:, :, None] + np.arange(L)[None, None, :]) % n
    return idx.reshape(B, -1)[:, :n]


def boot(a: pd.Series, b: pd.Series, L=63, B=5000):
    ra, rb = a.pct_change().dropna(), b.reindex(a.index).ffill().pct_change().dropna()
    j = pd.concat([ra, rb], axis=1).dropna().values
    n = len(j)
    la, lb = np.log1p(j[:, 0]), np.log1p(j[:, 1])
    d = la - lb
    obs = d.mean() * 252
    idx = cbb_idx(n, L, B)
    bd = d[idx].mean(axis=1) * 252
    p0 = ((d - d.mean())[idx].mean(axis=1) * 252 >= obs).mean()      # H0: diferencial medio = 0 (centrado)
    yrs = n / 252
    dc = np.expm1(la[idx].sum(1) / yrs) - np.expm1(lb[idx].sum(1) / yrs)
    obs_dc = np.expm1(la.sum() / yrs) - np.expm1(lb.sum() / yrs)
    # Sharpe diferencial
    sa = j[:, 0][idx].mean(1) / j[:, 0][idx].std(1) * np.sqrt(252)
    sb = j[:, 1][idx].mean(1) / j[:, 1][idx].std(1) * np.sqrt(252)
    return {"dif log-ret anual": obs, "IC95 bajo": np.quantile(bd, .025), "IC95 alto": np.quantile(bd, .975),
            "p (una cola, H0 centrada)": p0, "dCAGR": obs_dc, "dCAGR IC95 bajo": np.quantile(dc, .025),
            "dCAGR IC95 alto": np.quantile(dc, .975), "dSharpe": (sa - sb).mean(),
            "dSharpe IC95 bajo": np.quantile(sa - sb, .025), "dSharpe IC95 alto": np.quantile(sa - sb, .975),
            "P(dSharpe>0)": (sa - sb > 0).mean()}


pairs = {"E4+sorpresa vs SPY": (T1, SPY), "E4+sorpresa vs EW universo": (T1, EW),
         "E4+sorpresa vs Momentum 12-1": (T1, MOM), "E4+sorpresa vs E4 solo (valor de la sorpresa)": (T1, E4),
         "E4 solo vs Momentum 12-1 (valor de E4)": (E4, MOM), "E4 solo vs EW": (E4, EW), "Sorpresa sola vs EW": (SUR, EW),
         "Momentum 12-1 vs EW": (MOM, EW), "EW universo vs SPY": (EW, SPY)}
br = pd.DataFrame([{"comparación": k, **boot(a, b)} for k, (a, b) in pairs.items()])
for L in [21, 126, 252]:
    x = boot(T1, EW, L=L, B=3000)
    br.loc[len(br)] = {"comparación": f"E4+sorpresa vs EW (bloque {L}d)", **x}
br.to_csv(os.path.join(OUT, "04_bootstrap.csv"), index=False)
pd.set_option("display.width", 250)
print(br.round(3).to_string(index=False))

# ---------------- pruebas múltiples: Deflated Sharpe Ratio (Bailey & López de Prado 2014)
sh = []
for f in ["results_30", "results_30e", "results_30f", "results_50", "results_red", "results_v3"]:
    for g in glob.glob(os.path.join(ROOT, "results", f, "*resumen*.csv")):
        d = pd.read_csv(g)
        d = d[~d.iloc[:, 0].astype(str).str.contains("B&H")]
        sh += list(d["Sharpe"].dropna())
sh = np.array(sh)
r = T1.pct_change().dropna()
T = len(r)
sr = r.mean() / r.std()                                  # Sharpe diario
sk, ku = stats.skew(r), stats.kurtosis(r, fisher=False)
var_trials = (sh.std() / np.sqrt(252)) ** 2
em = 0.5772156649
dsr_rows = []
for N in [10, 30, 56, 90, 150]:
    sr0 = np.sqrt(var_trials) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    dsr_rows.append({"N pruebas": N, "SR anual estrategia": sr * np.sqrt(252), "SR anual umbral (máx esperado por azar)": sr0 * np.sqrt(252),
                     "DSR (prob. SR real>0)": stats.norm.cdf(z)})
# versión más exigente: el benchmark relevante es el EW (Sharpe del exceso vs EW)
ex = (T1.pct_change() - EW.reindex(T1.index).ffill().pct_change()).dropna()
sre = ex.mean() / ex.std()
for N in [56, 90, 150]:
    sr0 = np.sqrt(var_trials) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sre - sr0) * np.sqrt(T - 1) / np.sqrt(1 - stats.skew(ex) * sre + (stats.kurtosis(ex, fisher=False) - 1) / 4 * sre ** 2)
    dsr_rows.append({"N pruebas": f"{N} (IR vs EW)", "SR anual estrategia": sre * np.sqrt(252),
                     "SR anual umbral (máx esperado por azar)": sr0 * np.sqrt(252), "DSR (prob. SR real>0)": stats.norm.cdf(z)})
dsr = pd.DataFrame(dsr_rows)
dsr.attrs["n_sharpes"] = len(sh)
dsr.to_csv(os.path.join(OUT, "04_dsr.csv"), index=False)
print(f"Sharpes de variantes documentadas: n={len(sh)}, desvío anual={sh.std():.3f}")
print(dsr.round(3).to_string(index=False))
# Bonferroni / Holm sobre p del bootstrap vs EW
pv = br.set_index("comparación")["p (una cola, H0 centrada)"]
print("Bonferroni N=90 para T1 vs EW:", min(1, pv["E4+sorpresa vs EW universo"] * 90))

# ---------------- dependencia
q = (T1.resample("QE").last().pct_change() - EW.resample("QE").last().pct_change()).dropna()
from statsmodels.stats.diagnostic import acorr_ljungbox
lb = acorr_ljungbox(q, lags=[1, 4], return_df=True)
corr = p["close"][assets].loc["2012":].pct_change().corr().values
avgc = corr[np.triu_indices_from(corr, 1)].mean()
dep = {"autocorr exceso trimestral lag1": q.autocorr(1), "Ljung-Box p lag4": lb["lb_pvalue"].iloc[-1],
       "corr media entre activos (diaria)": avgc, "n trimestres": len(q), "% trimestres exceso>0": (q > 0).mean()}
pd.Series(dep).to_csv(os.path.join(OUT, "04_dependencia.csv"))
print(pd.Series(dep).round(3).to_string())

# ---------------- por año y subperíodo
Y = pd.DataFrame({n: yearly(e) for n, e in [("E4+sorpresa", T1), ("E4 solo", E4), ("Sorpresa sola", SUR), ("Momentum 12-1", MOM),
                                             ("EW universo", EW), ("SPY", SPY)]})
Y["T1 - EW"] = Y["E4+sorpresa"] - Y["EW universo"]
Y["T1 - SPY"] = Y["E4+sorpresa"] - Y["SPY"]
Y.to_csv(os.path.join(OUT, "04_por_anio.csv"))
print(Y.round(3).to_string())
sub = []
for a, b in [("2012", "2015"), ("2016", "2019"), ("2020", "2022"), ("2023", "2026"), ("2012", "2018"), ("2019", "2026")]:
    row = {"período": f"{a}-{b}"}
    for n, e in [("E4+sorpresa", T1), ("E4 solo", E4), ("Momentum", MOM), ("EW", EW), ("SPY", SPY)]:
        x = e.loc[a:b]
        row[f"CAGR {n}"] = perf(x)["CAGR"]
        row[f"Sharpe {n}"] = perf(x)["Sharpe"]
    sub.append(row)
sub = pd.DataFrame(sub)
sub.to_csv(os.path.join(OUT, "04_subperiodos.csv"), index=False)
print(sub.round(3).to_string(index=False))
