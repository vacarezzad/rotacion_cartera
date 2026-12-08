"""Paso 5: auditoría de retornos y datos. Compara data/prices (yfinance auto_adjust, la fuente de la estrategia)
contra (a) yfinance sin ajustar + dividendos + splits y (b) API de Nasdaq (splits sí, dividendos no)."""
import numpy as np
import pandas as pd
from common import *  # noqa
import engine as EN
from metrics import perf

EXT = os.path.join(ROOT, "audit", "ext", "data")
assets = list(U30)
p = load_prices(assets + ["SPY", "^VIX", "^TNX"])
cal = p["close"]["SPY"].dropna().index
rows = []
for t in assets + ["SPY"]:
    s = pd.read_csv(f"{PRICES}/{t}.csv", index_col=0, parse_dates=True)
    raw = pd.read_csv(f"{EXT}/yf_raw/{t}.csv", index_col=0, parse_dates=True)
    nas = pd.read_csv(f"{EXT}/nasdaq/{t}.csv", index_col=0, parse_dates=True)
    s = s.loc["2005":]
    r = s["Close"].pct_change()
    # 1) consistencia con Adj Close de la descarga fresca
    j = pd.concat([r, raw["Adj Close"].pct_change()], axis=1, keys=["repo", "fresh"]).dropna()
    d_adj = (j.repo - j.fresh).abs()
    # 2) apertura ajustada con el mismo factor que el cierre
    fac = raw["Adj Close"] / raw["Close"]
    o_chk = (s["Open"] / (raw["Open"] * fac).reindex(s.index) - 1).abs()
    # 3) dividendos: retorno total vs precio (Nasdaq, 2017+)
    w = s.index.intersection(nas.index)
    w = w[w >= "2017-01-03"]
    yrs = (w[-1] - w[0]).days / 365.25
    tr = (s.loc[w, "Close"].iloc[-1] / s.loc[w, "Close"].iloc[0]) ** (1 / yrs) - 1
    pr = (nas.loc[w, "Close"].iloc[-1] / nas.loc[w, "Close"].iloc[0]) ** (1 / yrs) - 1
    divy = raw["Dividends"].loc["2017":].sum() / raw["Close"].loc["2017":].mean() / yrs
    # 4) Nasdaq vs yfinance (precio sin dividendos): diferencias de retorno diario
    rn = nas["Close"].pct_change()
    rp = (raw["Close"] * 1.0).pct_change()
    # yfinance Close sin ajustar NO ajusta splits en el pasado? -> usar ratio contra Adj Close sin dividendos
    jj = pd.concat([rn, s["Close"].pct_change()], axis=1, keys=["nas", "repo"]).dropna()
    jj = jj.loc["2017":]
    big_nas = (jj.nas - jj.repo).abs()
    # 5) huecos y saltos
    first = s.index[0]
    miss = cal[(cal >= max(first, pd.Timestamp("2005-01-03")))].difference(s.index)
    jumps = r[r.abs() > 0.30]
    stale = (s["Close"].diff() == 0).rolling(3).sum().eq(3).sum()
    splits = raw["Stock Splits"][raw["Stock Splits"] > 0]
    rows.append({"ticker": t, "desde": first.date(), "max|Δret| repo vs fresca": d_adj.max(),
                 "días |Δret|>0,5%": int((d_adj > 0.005).sum()), "max error apertura ajustada": o_chk.max(),
                 "CAGR total 17-26": tr, "CAGR precio Nasdaq 17-26": pr, "dif TR-PR": tr - pr, "div yield aprox": divy,
                 "días |Nasdaq-repo|>2%": int((big_nas > 0.02).sum()), "días faltantes vs NYSE": len(miss),
                 "saltos >30%": len(jumps), "fechas saltos": ";".join(str(x.date()) for x in jumps.index[:4]),
                 "rachas 3 cierres iguales": int(stale), "splits": len(splits)})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "05_auditoria_datos.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.round(4).to_string(index=False))

# Backtest de la estrategia con dos fuentes de precios para ejecución (mismas señales), 2017-2026
P = pd.read_pickle(os.path.join(OUT, "preds_u30.pkl"))
S, E = scores_from(P, p, assets)
T1 = S["E4 + sorpresa (T1)"]
nasO = pd.DataFrame({t: pd.read_csv(f"{EXT}/nasdaq/{t}.csv", index_col=0, parse_dates=True)["Open"] for t in assets + ["SPY"]})
yfO = p["open"][assets + ["SPY"]]
st = pd.Timestamp("2017-01-03")
out = {}
for lab, O in [("yfinance ajustado (retorno total)", yfO), ("Nasdaq (solo precio, sin dividendos)", nasO)]:
    O = O.loc[st:]
    reb = EN.rebalance_dates(O.index, st)
    e, _, _ = EN.backtest(O, reb, EN.strat_topk(T1.loc[st:]), cost=0.0094, start=st)
    s, _, _ = EN.backtest(O, reb, lambda d, h: pd.Series({"SPY": 1.0}), cost=0.0094, start=st)
    out[f"T1 | {lab}"] = perf(e)
    out[f"SPY | {lab}"] = perf(s)
r2 = pd.DataFrame(out).T
r2.to_csv(os.path.join(OUT, "05_fuentes_backtest.csv"))
print(r2.round(4).to_string())
