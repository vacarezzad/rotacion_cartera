"""Paso 4 y 6: benchmarks y ablaciones con el MISMO motor, mismas fechas, 4 escenarios de costos por lado."""
import numpy as np
import pandas as pd
from common import *  # noqa
import engine as EN
from metrics import perf, rel

assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX", "BIL"])
P = pd.read_pickle(os.path.join(OUT, "preds_u30.pkl"))
S, E = scores_from(P, p, assets)
start = S["E4 + sorpresa (T1)"].index[0]
O = p["open"][assets + ["SPY"]]
reb = EN.rebalance_dates(O.index, start)
C = p["close"]
avail = C[assets].notna() & S["E4 + sorpresa (T1)"].reindex(C.index).notna()   # mismo universo elegible que T1
mom = C[assets].shift(21) / C[assets].shift(252) - 1
mom_spy = C["SPY"].shift(21) / C["SPY"].shift(252) - 1
rf = p["close"]["BIL"].pct_change()


def fn_spy(d, held):
    return pd.Series({"SPY": 1.0})


def fn_ew(d, held):
    a = avail.loc[d]
    a = a[a].index
    return pd.Series(1.0 / len(a), index=a)


def fn_rel_mom(d, held):
    picks = EN.topk(mom.loc[d].where(avail.loc[d]), held, 5)
    w = pd.Series(0.2, index=picks)
    bad = [t for t in picks if mom.at[d, t] < mom_spy.loc[d]]   # slot a SPY si no le gana a SPY en 12-1
    w = w.drop(bad)
    if bad:
        w["SPY"] = 0.2 * len(bad)
    return w


strats = {
    "1 SPY buy&hold (retorno total)": fn_spy,
    "2 B&H equiponderado universo (rebal. trimestral)": fn_ew,
    "3 Momentum 12-1 top5": EN.strat_topk(S["Momentum 12-1"].where(avail.reindex(S["Momentum 12-1"].index))),
    "4 Momentum relativo a SPY (dual) top5": fn_rel_mom,
    "5 E4 sin sorpresa": EN.strat_topk(S["E4 sin sorpresa"]),
    "6 Sorpresa sin E4": EN.strat_topk(S["Sorpresa sin E4"]),
    "7 E4 + sorpresa (estrategia)": EN.strat_topk(S["E4 + sorpresa (T1)"]),
    "9 Top5 por retorno pasado 3m": EN.strat_topk(S["Top 5 retorno 3m"].where(avail.reindex(S["Top 5 retorno 3m"].index))),
}
COSTS = {"optimista 0,50%": 0.005, "base 0,94%": 0.0094, "conservador 1,50%": 0.015, "stress 2,00%": 0.02}
rows, curves, turn = [], {}, {}
for cn, c in COSTS.items():
    for n, fn in strats.items():
        e, tr, W = EN.backtest(O, reb, fn, cost=c, start=start)
        curves[(cn, n)] = e
        turn[n] = EN.turnover(tr, e)
        if cn.startswith("base"):
            W.to_csv(os.path.join(OUT, f"02_pesos_{n.split()[0]}.csv"))
            tr.to_csv(os.path.join(OUT, f"02_trades_{n.split()[0]}.csv"), index=False)
# control aleatorio: 1000 rankings aleatorios con el mismo buffer/top5/fechas (motor numpy equivalente)
chk = EN.backtest_fast(O[assets], reb, S["E4 + sorpresa (T1)"], cost=0.0094, start=start)
assert np.allclose(chk.values, curves[("base 0,94%", "7 E4 + sorpresa (estrategia)")].values), "motor rápido difiere"
rng = np.random.default_rng(42)
rand = {cn: [] for cn in ["base 0,94%", "stress 2,00%"]}
dates = S["E4 + sorpresa (T1)"].index
elig = avail.reindex(dates)
for i in range(1000):
    R = pd.DataFrame(rng.random((len(dates), len(assets))), index=dates, columns=assets).where(elig)
    for cn in rand:
        rand[cn].append(EN.backtest_fast(O[assets], reb, R, cost=COSTS[cn], start=start))
for cn in rand:
    M = pd.concat(rand[cn], axis=1)
    M.to_pickle(os.path.join(OUT, f"02_random_{cn.split()[0]}.pkl"))
    curves[(cn, "8 Ranking aleatorio (mediana de 1000)")] = M.median(axis=1)
for (cn, n), e in curves.items():
    spy = curves[(cn, "1 SPY buy&hold (retorno total)")]
    ew = curves[(cn, "2 B&H equiponderado universo (rebal. trimestral)")]
    r_spy, r_ew = rel(e, spy), rel(e, ew)
    rows.append({"costos": cn, "estrategia": n, **perf(e, rf), "turnover_anual": turn.get(n, np.nan),
                 "dCAGR_vs_SPY": r_spy["dCAGR"], "IR_vs_SPY": r_spy["IR"], "%Trim_>SPY": r_spy["%Trim_gana"],
                 "dCAGR_vs_EW": r_ew["dCAGR"], "IR_vs_EW": r_ew["IR"], "%Trim_>EW": r_ew["%Trim_gana"]})
res = pd.DataFrame(rows).sort_values(["costos", "estrategia"])
res.to_csv(os.path.join(OUT, "02_tabla_benchmarks.csv"), index=False)
pd.DataFrame({f"{cn} | {n}": e for (cn, n), e in curves.items()}).to_csv(os.path.join(OUT, "02_curvas.csv"))
# percentil de la estrategia en la distribución aleatoria
for cn in ["base 0,94%", "stress 2,00%"]:
    M = pd.read_pickle(os.path.join(OUT, f"02_random_{cn.split()[0]}.pkl"))
    yrs = (M.index[-1] - M.index[0]).days / 365.25
    cg = M.iloc[-1] ** (1 / yrs) - 1
    t1 = curves[(cn, "7 E4 + sorpresa (estrategia)")]
    c1 = t1.iloc[-1] ** (1 / yrs) - 1
    print(f"[{cn}] aleatorio CAGR p5/p50/p95 = {cg.quantile(.05):.3f}/{cg.median():.3f}/{cg.quantile(.95):.3f}; "
          f"estrategia {c1:.3f} -> percentil {(cg < c1).mean():.3f}")
pd.set_option("display.width", 250)
print(res[res.costos.str.startswith("base")].drop(columns="costos").round(3).to_string(index=False))
print(res.pivot(index="estrategia", columns="costos", values="CAGR").round(3).to_string())
