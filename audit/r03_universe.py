"""Paso 3: auditoría del universo. Re-entrena TODO el pipeline (features, ranks cross-seccionales, walk-forward)
en cada universo alternativo, sin tocar parámetros."""
import numpy as np
import pandas as pd
from common import *  # noqa
import engine as EN
from metrics import perf, rel

U = list(U30)
p = load_prices(U + ["SPY", "^VIX", "^TNX"])
O_all = p["open"]
# contribución por activo en la corrida base (para definir 'sin los 5 mayores contribuyentes')
W = pd.read_csv(os.path.join(OUT, "01_pesos_T1.csv"), index_col=0, parse_dates=True)
Wd = W.reindex(O_all.index).ffill().fillna(0.0)
R = O_all[W.columns].pct_change().fillna(0.0)
contrib = (Wd.shift(1) * R).loc[W.index[0]:].sum().sort_values(ascending=False)
top5c = list(contrib.index[:5])
first = p["close"][U].apply(lambda s: s.first_valid_index())
bh_ret = (p["close"][U].loc["2012-01-03":].ffill().iloc[-1] / p["close"][U].loc["2012-01-03":].bfill().iloc[0]) ** (
    1 / ((p["close"].index[-1] - pd.Timestamp("2012-01-03")).days / 365.25)) - 1
top5bh = list(bh_ret.sort_values(ascending=False).index[:5])
VARIANTS = {
    "U30 actual": U,
    "Subconjunto común (historia desde <=2010)": [t for t in U if first[t] <= pd.Timestamp("2010-12-31")],
    f"Sin 5 mayores contribuyentes ({','.join(top5c)})": [t for t in U if t not in top5c],
    "Sin NVDA, MELI, TSLA, META": [t for t in U if t not in ("NVDA", "MELI", "TSLA", "META")],
    f"Sin 5 mayores ganadores B&H ({','.join(top5bh)})": [t for t in U if t not in top5bh],
}
print("contribución aritmética por activo (base):\n", contrib.round(3).to_string())
contrib.to_csv(os.path.join(OUT, "03_contribucion_activos.csv"))
rows, curves = [], {}
for vn, assets in VARIANTS.items():
    cache = os.path.join(OUT, "preds_u30.pkl") if vn == "U30 actual" else os.path.join(OUT, f"preds_{abs(hash(tuple(assets)))%10**8}.pkl")
    print(f"[{vn}] {len(assets)} activos", flush=True)
    P = build_preds(p, assets, cache=cache, log=lambda *_: None)
    if vn == "U30 actual":
        P = P[[c for c in P.columns]]
    S, E = scores_from(P, p, assets)
    start = pd.Timestamp("2012-01-03")
    O = O_all[assets + ["SPY"]]
    reb = EN.rebalance_dates(O.index, start)
    avail = p["close"][assets].notna() & S["E4 + sorpresa (T1)"].reindex(p["close"].index).notna()
    fns = {"E4 + sorpresa": EN.strat_topk(S["E4 + sorpresa (T1)"]),
           "E4 sin sorpresa": EN.strat_topk(S["E4 sin sorpresa"]),
           "Momentum 12-1": EN.strat_topk(S["Momentum 12-1"].where(avail.reindex(S["Momentum 12-1"].index))),
           "B&H EW (rebal. trim.)": lambda d, h, a=avail: (lambda x: pd.Series(1 / len(x), index=x))(a.loc[d][a.loc[d]].index),
           "SPY": lambda d, h: pd.Series({"SPY": 1.0})}
    for n, fn in fns.items():
        e, tr, _ = EN.backtest(O, reb, fn, cost=0.0094, start=start)
        curves[(vn, n)] = e
    for n in fns:
        e = curves[(vn, n)]
        rows.append({"universo": vn, "n_activos": len(assets), "estrategia": n, **perf(e),
                     "dCAGR_vs_EW": rel(e, curves[(vn, "B&H EW (rebal. trim.)")])["dCAGR"],
                     "IR_vs_EW": rel(e, curves[(vn, "B&H EW (rebal. trim.)")])["IR"],
                     "dCAGR_vs_SPY": rel(e, curves[(vn, "SPY")])["dCAGR"]})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "03_universos.csv"), index=False)
pd.DataFrame({f"{a} | {b}": e for (a, b), e in curves.items()}).to_csv(os.path.join(OUT, "03_curvas.csv"))
pd.set_option("display.width", 250)
print(res.round(3).to_string(index=False))
