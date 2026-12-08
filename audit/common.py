"""Utilidades compartidas de la auditoría. Reusa SOLO el código de la estrategia que se audita
(features, earnings, walk-forward); el motor de backtest y las métricas son independientes."""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
OUT = os.path.join(ROOT, "audit", "out")
os.makedirs(OUT, exist_ok=True)

from tml.config import Config                       # noqa: E402
from tml import data as D, features as F            # noqa: E402
from exp_30 import U30                              # noqa: E402
from exp_v3 import walk_forward_reg                 # noqa: E402
from exp_mejoras import ens, fwd_open_to_open       # noqa: E402
from exp_30f import earnings_features               # noqa: E402

PRICES = os.path.join(ROOT, "data", "prices")
EARN = os.path.join(ROOT, "data", "earnings")


def load_prices(tickers):
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        return D.download(list(tickers), "2003-01-01", None, PRICES)


def build_preds(p, assets, cache=None, log=print):
    """E4 desde cero: features -> target 63d relativo -> walk-forward LGBM(huber)+Ridge -> ensamble por rank."""
    if cache and os.path.exists(cache):
        return pd.read_pickle(cache)
    cfg = Config()
    X = F.build_features(p, assets, bench="SPY")
    X = X[X["xr_ret_21"].notna() & X["tz_ret_21"].notna()]
    f63 = fwd_open_to_open(p, assets, 63).stack(future_stack=True).reindex(X.index)
    y63 = f63 - f63.groupby(level="date").transform("median")
    c63 = Config(**{**cfg.__dict__, "horizon": 63})
    log(f"  walk-forward LGBM ({len(assets)} activos, {len(X):,} filas)")
    rg = walk_forward_reg(X, y63, c63, "lgb")
    log("  walk-forward Ridge")
    rr = walk_forward_reg(X, y63, c63, "ridge")
    P = pd.DataFrame({"reg63": ens([rg, rr])["prob"], "lgb": rg["prob"], "ridge": rr["prob"]})
    if cache:
        P.to_pickle(cache)
    return P


def xr(s):
    return s.groupby(level="date").rank(pct=True)


def scores_from(P, p, assets):
    """Scores (fecha x ticker, mayor = mejor) de la estrategia y de las ablaciones. Todos con info al cierre de t."""
    E = earnings_features(EARN, assets, p["close"].index)
    rE4 = xr(P["reg63"])
    rS = E["xr_e_surp"].reindex(P.index).fillna(0.5)
    C = p["close"][assets]
    idx = P.index
    mom = (C.shift(21) / C.shift(252) - 1)
    r63 = C.pct_change(63)
    S = {
        "E4 + sorpresa (T1)": (0.75 * rE4 + 0.25 * rS),
        "E4 sin sorpresa": rE4,
        "Sorpresa sin E4": rS,
    }
    S = {k: v.unstack().reindex(columns=assets) for k, v in S.items()}
    dates = S["E4 + sorpresa (T1)"].index
    S["Momentum 12-1"] = mom.reindex(dates)
    S["Top 5 retorno 3m"] = r63.reindex(dates)
    return S, E
