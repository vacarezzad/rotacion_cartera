"""Paso 8: robustez económica (concentración por activo/año/episodio, sin mejores operaciones, exposición a factores)."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import *  # noqa
import engine as EN
from metrics import perf, yearly

assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX", "QQQ", "XLK", "BIL"])
O = p["open"]
cur = pd.read_csv(os.path.join(OUT, "02_curvas.csv"), index_col=0, parse_dates=True)
base = {c.split(" | ")[1]: cur[c] for c in cur.columns if c.startswith("base")}
T1, EW, SPY, MOM = (base[k] for k in ["7 E4 + sorpresa (estrategia)", "2 B&H equiponderado universo (rebal. trimestral)",
                                      "1 SPY buy&hold (retorno total)", "3 Momentum 12-1 top5"])
W = pd.read_csv(os.path.join(OUT, "02_pesos_7.csv"), index_col=0, parse_dates=True)
D = T1.index
Wd = W.reindex(D).ffill().fillna(0.0)
R = O[W.columns].reindex(D).pct_change().fillna(0.0)
contrib_d = Wd.shift(1).fillna(0.0) * R            # contribución diaria aproximada (antes de costos)

# --- por activo
ca = contrib_d.sum().sort_values(ascending=False)
days_held = (Wd > 0).sum()
by_asset = pd.DataFrame({"contribución aritmética": ca, "% del total": ca / ca.sum(),
                         "días en cartera": days_held.reindex(ca.index), "% del tiempo": (days_held / len(D)).reindex(ca.index)})
# --- operaciones (tramos continuos de tenencia por activo)
spells = []
for t in W.columns:
    h = (Wd[t] > 0).astype(int)
    grp = (h.diff().fillna(h.iloc[0]) != 0).cumsum()
    for g, s in h.groupby(grp):
        if s.iloc[0] == 1:
            a, b = s.index[0], s.index[-1]
            nxt = D[min(D.get_loc(b) + 1, len(D) - 1)]
            spells.append({"ticker": t, "entrada": a, "salida": nxt, "retorno": O.at[nxt, t] / O.at[a, t] - 1,
                           "contribución": contrib_d.loc[a:nxt, t].sum()})
sp = pd.DataFrame(spells).sort_values("contribución", ascending=False)
sp.to_csv(os.path.join(OUT, "06_operaciones.csv"), index=False)
by_asset["operaciones"] = sp.groupby("ticker").size()
by_asset["% ganadoras"] = sp.groupby("ticker")["retorno"].apply(lambda x: (x > 0).mean())
by_asset["retorno medio por operación"] = sp.groupby("ticker")["retorno"].mean()
by_asset.to_csv(os.path.join(OUT, "06_por_activo.csv"))
print(by_asset.round(3).to_string())
print(f"operaciones: {len(sp)}, ganadoras {(sp.retorno>0).mean():.2%}, mediana {sp.retorno.median():.2%}, media {sp.retorno.mean():.2%}")

# --- sin las N mejores operaciones: ese tramo rinde 0 (como si el slot quedara en efectivo)
rows = []
r_port = T1.pct_change().fillna(0.0)
for N in [0, 1, 3, 5, 10]:
    adj = r_port.copy()
    for _, s in sp.head(N).iterrows():
        m = (D > s.entrada) & (D <= s.salida)
        adj[m] = adj[m] - contrib_d.loc[m, s.ticker]
    e = (1 + adj).cumprod()
    rows.append({"sin mejores N operaciones": N, **perf(e), "CAGR EW": perf(EW)["CAGR"], "CAGR SPY": perf(SPY)["CAGR"]})
top_tr = pd.DataFrame(rows)
top_tr.to_csv(os.path.join(OUT, "06_sin_mejores_operaciones.csv"), index=False)
print(top_tr.round(3).to_string(index=False))
print(sp.head(10).round(3).to_string(index=False))

# --- por año: contribución al exceso vs EW
yr = pd.DataFrame({"E4+sorpresa": yearly(T1), "EW": yearly(EW), "SPY": yearly(SPY)})
yr["exceso vs EW"] = yr["E4+sorpresa"] - yr["EW"]
lr = np.log1p(T1.pct_change()) - np.log1p(EW.pct_change())
yr["% del exceso log total"] = lr.groupby(lr.index.year).sum() / lr.sum()
yr.to_csv(os.path.join(OUT, "06_por_anio.csv"))
print(yr.round(3).to_string())

# --- episodios de alta volatilidad
vix = p["close"]["^VIX"].reindex(D).ffill()
hi = vix > 30
ep = []
for lab, a, b in [("ago-2015 (devaluación China)", "2015-08-10", "2015-09-30"), ("Q4-2018", "2018-10-01", "2018-12-31"),
                  ("COVID feb-abr 2020", "2020-02-19", "2020-04-30"), ("2022 bajista", "2022-01-03", "2022-10-31"),
                  ("abr-2025 aranceles", "2025-03-01", "2025-04-30")]:
    seg = {n: e.loc[a:b] for n, e in [("T1", T1), ("EW", EW), ("SPY", SPY)]}
    ep.append({"episodio": lab, **{f"ret {n}": s.iloc[-1] / s.iloc[0] - 1 for n, s in seg.items()}})
r1, rE = T1.pct_change(), EW.pct_change()
ep.append({"episodio": "todos los días VIX>30", "ret T1": np.expm1(np.log1p(r1[hi]).sum()),
           "ret EW": np.expm1(np.log1p(rE[hi]).sum()), "ret SPY": np.expm1(np.log1p(SPY.pct_change()[hi]).sum())})
ep = pd.DataFrame(ep)
ep.to_csv(os.path.join(OUT, "06_episodios.csv"), index=False)
print(ep.round(3).to_string(index=False))

# --- factores: Fama-French 5 + Momentum (EE.UU., CRSP) y factores del propio universo
EXT = os.path.join(ROOT, "audit", "ext", "data", "ff")
ff = pd.read_csv(os.path.join(EXT, "F-F_Research_Data_5_Factors_2x3_daily.csv"), skiprows=3, index_col=0)
ff = ff[pd.to_numeric(ff.index, errors="coerce").notna()]
ff.index = pd.to_datetime(ff.index.astype(str), format="%Y%m%d")
mo = pd.read_csv(os.path.join(EXT, "F-F_Momentum_Factor_daily.csv"), skiprows=13, index_col=0)
mo = mo[pd.to_numeric(mo.index, errors="coerce").notna()]
mo.index = pd.to_datetime(mo.index.astype(str), format="%Y%m%d")
ff = ff.join(mo).astype(float) / 100
ff.columns = [c.strip() for c in ff.columns]
# las curvas son apertura->apertura; para alinear con factores cierre->cierre se usan retornos semanales
def wk(e):
    return e.resample("W-FRI").last().pct_change()
ffw = (1 + ff).resample("W-FRI").prod() - 1
qqq_w, ew_w, spy_w = wk(p["open"]["QQQ"].reindex(D)), wk(EW), wk(SPY)
mom_u = wk(MOM) - ew_w   # momentum dentro del universo (top5 12-1 menos EW)
fx = []
for n, e in [("E4+sorpresa", T1), ("E4 solo", base["5 E4 sin sorpresa"]), ("Momentum 12-1", MOM), ("EW universo", EW)]:
    y = (wk(e) - ffw["RF"]).dropna()
    for spec, cols in [("FF5+MOM", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"])]:
        X = ffw[cols].reindex(y.index).dropna()
        yy = y.reindex(X.index)
        m = sm.OLS(yy, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 13})
        fx.append({"estrategia": n, "modelo": spec, "alfa anual": m.params["const"] * 52, "t alfa (NW)": m.tvalues["const"],
                   **{f"b {c}": m.params[c] for c in cols}, "R2": m.rsquared})
    X = pd.DataFrame({"EW universo - RF": ew_w - ffw["RF"], "Mom universo": mom_u, "QQQ - EW": qqq_w - ew_w}).reindex(y.index).dropna()
    yy = y.reindex(X.index)
    m = sm.OLS(yy, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": 13})
    fx.append({"estrategia": n, "modelo": "Universo: EW + Mom(universo) + QQQ", "alfa anual": m.params["const"] * 52,
               "t alfa (NW)": m.tvalues["const"], **{f"b {c}": m.params[c] for c in X.columns}, "R2": m.rsquared})
fx = pd.DataFrame(fx)
fx.to_csv(os.path.join(OUT, "06_factores.csv"), index=False)
pd.set_option("display.width", 250)
print(fx.round(3).to_string(index=False))
# exposición tecnológica: % del tiempo-peso en tecnología/semis
TECH = {"NVDA", "AMD", "MSFT", "GOOGL", "META", "AAPL", "AVGO", "TSM", "ORCL", "ASML", "MRVL", "INTC", "IBM", "QQQ", "GLOB", "AMZN", "TSLA", "MELI"}
tw = Wd[[c for c in Wd.columns if c in TECH]].sum(axis=1).mean()
ew_t = len([a for a in assets if a in TECH]) / len(assets)
beta = np.cov(T1.pct_change().dropna(), SPY.reindex(T1.index).pct_change().dropna())[0, 1] / SPY.pct_change().var()
print(f"peso medio en tech/growth: {tw:.2%} (EW universo {ew_t:.2%}); beta diaria vs SPY {beta:.2f}")
pd.Series({"peso medio tech/growth": tw, "peso tech EW": ew_t, "beta vs SPY": beta}).to_csv(os.path.join(OUT, "06_exposicion.csv"))
