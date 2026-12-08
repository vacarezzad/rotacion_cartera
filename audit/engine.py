"""Motor de backtest independiente (escrito para la auditoría, no copia de exp_v3.run_weights).

Convenciones (las mismas que declara la estrategia):
- Decisión al CIERRE del último día hábil de ene/abr/jul/oct (rebalanceo trimestral).
- Ejecución a la APERTURA del día hábil siguiente.
- Valuación apertura->apertura con precios ajustados (retorno total de yfinance auto_adjust).
- Costo por lado = c * |Δpeso| (compra y venta cuentan por separado).
- Registra pesos objetivo, operaciones y equity diaria para trazabilidad.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def rebalance_dates(index: pd.DatetimeIndex, start, months=(1, 4, 7, 10)):
    d = index[index >= start]
    s = pd.Series(d, index=d)
    me = s.groupby([d.year, d.month]).last()
    return pd.DatetimeIndex([x for x in me.values if pd.Timestamp(x).month in months])


def topk(score_row: pd.Series, held, k=5, buffer=2, tiebreak=None):
    s = score_row.dropna()
    if tiebreak is not None:   # desempate determinista (para scores con empates, p.ej. sorpresa=0,5)
        s = pd.DataFrame({"s": s, "t": tiebreak.reindex(s.index)}).sort_values(["s", "t"], ascending=[False, True])["s"]
    else:
        s = s.sort_values(ascending=False, kind="mergesort")
    top = list(s.index[: k + buffer])
    keep = [t for t in held if t in top]
    return (keep + [t for t in s.index if t not in keep])[:k]


def backtest(O: pd.DataFrame, reb: pd.DatetimeIndex, target_fn, cost=0.00935, start=None, end=None):
    """O: aperturas ajustadas fecha x activo (incluye cualquier activo que pueda tenerse, p.ej. SPY).
    target_fn(d, held) -> Series de pesos (suma 1) decidida al cierre de d con información <= d."""
    D = O.index
    start = start or reb[0]
    D = D[(D >= start)] if end is None else D[(D >= start) & (D <= end)]
    reb = set(reb)
    w = pd.Series(0.0, index=O.columns)
    val, prev, pending = 1.0, None, None
    eq, weights_log, trades = [], [], []
    held = []
    costs_paid = 0.0
    for d in D:
        o = O.loc[d]
        if prev is not None:
            r = (o / prev - 1)
            if w[w > 0].index.difference(r.dropna().index).size:     # activo en cartera sin precio: retorno 0
                pass
            r = r.fillna(0.0)
            g = 1 + float((w * r).sum())
            val *= g
            w = w * (1 + r) / g
        if pending is not None:
            tgt = pending.reindex(O.columns).fillna(0.0)
            dw = tgt - w
            cst = float(dw.abs().sum()) * cost
            for t in dw[dw.abs() > 1e-12].index:
                trades.append({"fecha_ejec": d, "ticker": t, "dpeso": float(dw[t]), "precio_open": float(o[t])})
            val *= 1 - cst
            costs_paid += cst * val
            w = tgt.copy()
            pending = None
            weights_log.append({"fecha_ejec": d, **{t: float(x) for t, x in w[w > 0].items()}})
        prev = o
        eq.append((d, val))
        if d in reb:
            tg = target_fn(d, held)
            if tg is not None and len(tg):
                pending = tg
                held = list(tg.index[tg > 0])
    e = pd.Series(dict(eq)).sort_index()
    return e, pd.DataFrame(trades), pd.DataFrame(weights_log).set_index("fecha_ejec").fillna(0.0)


def strat_topk(score: pd.DataFrame, k=5, buffer=2, tiebreak=None):
    def fn(d, held):
        if d not in score.index:
            return None
        picks = topk(score.loc[d], held, k, buffer, tiebreak)
        return pd.Series(1.0 / len(picks), index=picks) if picks else None
    return fn


def turnover(trades: pd.DataFrame, e: pd.Series):
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    return trades["dpeso"].abs().sum() / yrs if len(trades) else 0.0


def backtest_fast(O: pd.DataFrame, reb, score: pd.DataFrame, k=5, buffer=2, cost=0.0094, start=None):
    """Versión numpy del mismo motor (solo top-k equiponderado). Se verifica contra backtest() en r02."""
    D = O.index[O.index >= start]
    Ov = O.loc[D].values
    cols = list(O.columns)
    reb_pos = {D.get_loc(d) for d in reb if d in D}
    sc = score.reindex(index=D, columns=cols).values
    n = len(cols)
    w = np.zeros(n)
    val = 1.0
    eq = np.empty(len(D))
    pending = None
    held = []
    for i in range(len(D)):
        if i > 0:
            r = Ov[i] / Ov[i - 1] - 1
            r = np.where(np.isfinite(r), r, 0.0)
            g = 1 + (w * r).sum()
            val *= g
            w = w * (1 + r) / g
        if pending is not None:
            val *= 1 - np.abs(pending - w).sum() * cost
            w = pending
            pending = None
        eq[i] = val
        if i in reb_pos:
            row = sc[i]
            ok = np.where(np.isfinite(row))[0]
            if len(ok):
                order = ok[np.argsort(-row[ok], kind="mergesort")]
                top = set(order[: k + buffer])
                keep = [j for j in held if j in top]
                picks = (keep + [j for j in order if j not in keep])[:k]
                held = picks
                pending = np.zeros(n)
                pending[picks] = 1.0 / len(picks)
    return pd.Series(eq, index=D)
