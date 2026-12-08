from __future__ import annotations
import numpy as np
import pandas as pd


def perf(e: pd.Series, rf: pd.Series | None = None) -> dict:
    e = e.dropna()
    r = e.pct_change().dropna()
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    ex = r - (rf.reindex(r.index).fillna(0) if rf is not None else 0)
    sharpe = ex.mean() / r.std() * np.sqrt(252)
    dn = np.sqrt((np.minimum(ex, 0) ** 2).mean()) * np.sqrt(252)
    mdd = (e / e.cummax() - 1).min()
    q = e.resample("QE").last().pct_change().dropna()
    return {"CAGR": cagr, "Vol": vol, "Sharpe": sharpe, "Sortino": ex.mean() * 252 / dn if dn > 0 else np.nan,
            "MaxDD": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan, "%Trim_pos": (q > 0).mean()}


def rel(e: pd.Series, b: pd.Series) -> dict:
    """Diferencial vs benchmark: diferencia de CAGR, tracking error, IR y % de trimestres que le gana."""
    b = b.reindex(e.index).ffill()
    pe, pb = perf(e), perf(b)
    r, rb = e.pct_change().dropna(), b.pct_change().dropna()
    a = (r - rb).dropna()
    q = e.resample("QE").last().pct_change().dropna() - b.resample("QE").last().pct_change().dropna()
    return {"dCAGR": pe["CAGR"] - pb["CAGR"], "TE": a.std() * np.sqrt(252),
            "IR": a.mean() / a.std() * np.sqrt(252) if a.std() > 0 else np.nan, "%Trim_gana": (q > 0).mean()}


def yearly(e: pd.Series) -> pd.Series:
    y = e.resample("YE").last()
    out = y.pct_change()
    out.iloc[0] = y.iloc[0] / e.iloc[0] - 1
    out.index = out.index.year
    return out
