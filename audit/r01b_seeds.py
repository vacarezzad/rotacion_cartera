"""Sensibilidad de la reproducción a la semilla de LightGBM y al corte de datos (mismo código, misma config)."""
import pandas as pd
from common import *  # noqa
from tml.config import Config
from exp_v3 import walk_forward_reg
import engine as EN
from metrics import perf

assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX"])
cfg = Config()
X = F.build_features(p, assets, bench="SPY")
X = X[X["xr_ret_21"].notna() & X["tz_ret_21"].notna()]
f63 = fwd_open_to_open(p, assets, 63).stack(future_stack=True).reindex(X.index)
y63 = f63 - f63.groupby(level="date").transform("median")
base = pd.read_pickle(os.path.join(OUT, "preds_u30.pkl"))
rr = base[["ridge"]].rename(columns={"ridge": "prob"})
E = earnings_features(EARN, assets, p["close"].index)
O = p["open"][assets]
rows, preds = [], {}
for seed in range(6):
    c63 = Config(**{**cfg.__dict__, "horizon": 63, "lgb_params": {**cfg.lgb_params, "seed": seed}})
    rg = walk_forward_reg(X, y63, c63, "lgb")
    P = ens([rg, rr])["prob"].rename("reg63")
    preds[seed] = P
    T1 = (0.75 * xr(P) + 0.25 * E["xr_e_surp"].reindex(P.index).fillna(0.5)).unstack().reindex(columns=assets)
    start = T1.index[0]
    reb = EN.rebalance_dates(O.index, start)
    for lab, end in [("hasta 2026-11-24", "2026-11-24"), ("hasta 2026-12-03", None)]:
        e, _, _ = EN.backtest(O, reb, EN.strat_topk(T1, 5), cost=cfg.cost_per_side, start=start, end=end)
        rows.append({"seed": seed, "corte": lab, **perf(e)})
    print(rows[-1], flush=True)
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "01b_semillas.csv"), index=False)
pd.DataFrame(preds).to_pickle(os.path.join(OUT, "preds_seeds.pkl"))
print(res.groupby("corte")[["CAGR", "Sharpe", "MaxDD"]].describe().T.round(3).to_string())
