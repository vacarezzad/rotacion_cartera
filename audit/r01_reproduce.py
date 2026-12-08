"""Paso 1: reproducir desde cero el 48,1% (sin usar ningún CSV/pickle de resultados previos)."""
import time
import pandas as pd
from common import *  # noqa
from exp_v3 import run_weights, Strat
from tml import backtest as B
import engine as EN
from metrics import perf

t0 = time.time()
assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX"])
P = build_preds(p, assets, cache=os.path.join(OUT, "preds_u30.pkl"))
print(f"preds: {len(P):,} filas, {P.index.get_level_values('date').min().date()} a {P.index.get_level_values('date').max().date()} ({time.time()-t0:.0f}s)")
S, E = scores_from(P, p, assets)
T1 = S["E4 + sorpresa (T1)"]
start = P.index.get_level_values("date").min()
cfg = Config()
# (a) motor original de la estrategia
e_orig, to = run_weights(Strat(T1, k=5), p, assets, start, cfg, every=3)
# (b) motor independiente de la auditoría
O = p["open"][assets]
reb = EN.rebalance_dates(O.index, start)
e_aud, trades, W = EN.backtest(O, reb, EN.strat_topk(T1, 5), cost=cfg.cost_per_side, start=start)
bh = B.buy_and_hold(p, assets, start, p["close"].index[-1])
rows = {"README (publicado)": {"CAGR": 0.481, "Sharpe": 1.32, "MaxDD": -0.37},
        "results_30e/u30e_resumen.csv (pkl no versionado)": {"CAGR": 0.48139, "Sharpe": 1.32223, "MaxDD": -0.36463},
        "Reproducción: motor original run_weights": perf(e_orig),
        "Reproducción: motor independiente audit/engine.py": perf(e_aud),
        "B&H EW30 (motor original, mensual sin costos)": perf(bh)}
res = pd.DataFrame(rows).T
print(res.round(4).to_string())
print("fin de datos:", p["close"].index[-1].date(), " máx dif diaria motores:", float((e_orig.reindex(e_aud.index) / e_aud - 1).abs().max()))
res.to_csv(os.path.join(OUT, "01_reproduccion.csv"))
pd.DataFrame({"orig": e_orig, "audit": e_aud}).to_csv(os.path.join(OUT, "01_equity_T1.csv"))
trades.to_csv(os.path.join(OUT, "01_trades_T1.csv"), index=False)
W.to_csv(os.path.join(OUT, "01_pesos_T1.csv"))
T1.to_csv(os.path.join(OUT, "01_score_T1.csv"))
# comparar con la curva publicada en la web
old = pd.read_csv(os.path.join(ROOT, "results/results_30f/u30f_blend_curvas.csv"), index_col=0, parse_dates=True)
j = pd.concat([old.iloc[:, 1], e_aud], axis=1, keys=["publicada", "reproducida"]).dropna()
print("correlación de retornos diarios publicada vs reproducida:", j.pct_change().corr().iloc[0, 1].round(4))
print(f"total {time.time()-t0:.0f}s")
