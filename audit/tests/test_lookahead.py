"""Tests de look-ahead, alineación temporal y ejecución de la estrategia E4 + sorpresa.
Correr: cd audit && python -m pytest -q tests"""
import numpy as np
import pandas as pd
import pytest

from common import U30, load_prices, F, fwd_open_to_open, earnings_features, EARN, walk_forward_reg, Config
import engine as EN

ASSETS = list(U30)


@pytest.fixture(scope="module")
def p():
    return load_prices(ASSETS + ["SPY", "^VIX", "^TNX"])


def _trunc(p, t):
    return {k: v.loc[:t] for k, v in p.items()}


CHECK_DATES = ["2013-04-30", "2016-07-29", "2018-12-24", "2020-03-16", "2022-10-31", "2025-04-08"]


@pytest.mark.parametrize("t", CHECK_DATES)
def test_features_only_use_past(p, t):
    """Las features de la fecha t calculadas con TODA la historia son idénticas a las calculadas
    con los datos cortados en t: ninguna feature mira el futuro."""
    t = p["close"].index[p["close"].index.searchsorted(pd.Timestamp(t))]
    full = F.build_features(p, ASSETS, bench="SPY").xs(t, level="date")
    cut = F.build_features(_trunc(p, t), ASSETS, bench="SPY").xs(t, level="date")
    full, cut = full.sort_index(), cut.sort_index()
    pd.testing.assert_frame_equal(full, cut, check_exact=False, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("t", CHECK_DATES)
def test_earnings_only_use_reports_before_t(p, t):
    """La sorpresa visible en t usa solo reportes con fecha < t (estrictamente: el reporte del propio día t,
    aunque sea pre-apertura, recién se usa al día hábil siguiente)."""
    idx = p["close"].index
    t = idx[idx.searchsorted(pd.Timestamp(t))]
    E = earnings_features(EARN, ASSETS, idx).xs(t, level="date")
    for tk in E.index:
        e = pd.read_csv(f"{EARN}/{tk}.csv")
        e["d"] = pd.to_datetime(e.iloc[:, 0].astype(str).str[:10])
        e = e.dropna(subset=["Reported EPS"]).sort_values("d").drop_duplicates("d")
        past = e[e.d < t]
        if past.empty or pd.isna(E.at[tk, "e_surp"]):
            continue
        assert np.isclose(E.at[tk, "e_surp"], np.clip(past["Surprise(%)"].iloc[-1], -50, 50)), tk


def test_report_day_not_visible_same_day(p):
    """Caso concreto: NVDA reportó el 2026-11-17 después del cierre (+8,27%). No debe verse el 17, sí el 18."""
    idx = p["close"].index
    E = earnings_features(EARN, ["NVDA"], idx).xs("NVDA", level="ticker")["e_surp"]
    if pd.Timestamp("2026-11-18") not in E.index:
        pytest.skip("datos no llegan a esa fecha")
    assert not np.isclose(E.loc["2026-11-17"], 8.27)
    assert np.isclose(E.loc["2026-11-18"], 8.27)


def test_label_alignment(p):
    """El target de la fecha t es el retorno apertura(t+1) -> apertura(t+1+63)."""
    f = fwd_open_to_open(p, ASSETS, 63)
    O = p["open"][ASSETS]
    i = O.index.get_loc(pd.Timestamp("2019-06-28"))
    exp = O.iloc[i + 64] / O.iloc[i + 1] - 1
    pd.testing.assert_series_equal(f.iloc[i], exp, check_names=False)


def test_walk_forward_purging(p):
    """En cada fold, la última etiqueta usada para entrenar/validar termina ANTES de la primera fecha de test."""
    from tml.model import _bdays_before
    cfg = Config(**{**Config().__dict__, "horizon": 63})
    udates = p["close"].index
    gap = cfg.horizon + cfg.embargo_days
    for ts in pd.date_range("2012-01-01", "2026-10-01", freq="3MS"):
        train_end = _bdays_before(udates, ts, gap)
        last_used = udates[udates < train_end][-1]
        j = udates.get_loc(last_used)
        label_end = udates[min(j + 1 + 63, len(udates) - 1)]
        first_test = udates[udates >= ts][0]
        assert label_end < first_test, (ts, label_end, first_test)


def test_predictions_invariant_to_future_prices(p):
    """Si se alteran todos los precios POSTERIORES a T, las predicciones OOS hasta T no cambian."""
    T = pd.Timestamp("2020-02-14")
    rng = np.random.default_rng(0)
    q = {k: v.copy() for k, v in p.items()}
    fut = q["close"].index > T
    noise = np.exp(rng.normal(0, 0.05, size=q["close"].loc[fut].shape))
    for k in ["open", "high", "low", "close"]:
        q[k].loc[fut] = q[k].loc[fut].values * noise
    cfg = Config(**{**Config().__dict__, "horizon": 63, "first_test_year": 2020})

    def run(pp):
        X = F.build_features(pp, ASSETS, bench="SPY")
        X = X[X["xr_ret_21"].notna() & X["tz_ret_21"].notna()]
        X = X[X.index.get_level_values("date") < "2020-04-01"]
        f = fwd_open_to_open(pp, ASSETS, 63).stack(future_stack=True).reindex(X.index)
        y = f - f.groupby(level="date").transform("median")
        return walk_forward_reg(X, y, cfg, "lgb")["prob"]

    a, b = run(p), run(q)
    a = a[a.index.get_level_values("date") <= T]
    b = b.reindex(a.index)
    assert len(a) > 0
    np.testing.assert_allclose(a.values, b.values, rtol=1e-10)


def _toy():
    idx = pd.bdate_range("2020-01-01", "2020-06-30")
    O = pd.DataFrame({"A": 100.0, "B": 100.0}, index=idx)
    return O


def test_execution_next_open():
    """Decisión al cierre del rebalanceo, ejecución a la apertura siguiente: un salto que ocurre entre la apertura
    del día de decisión y la del día siguiente NO se captura."""
    O = _toy()
    reb = EN.rebalance_dates(O.index, O.index[0])
    d = reb[0]                       # 2020-01-31
    nxt = O.index[O.index.get_loc(d) + 1]
    O.loc[nxt:, "A"] = 200.0         # A duplica en la apertura siguiente a la decisión
    score = pd.DataFrame({"A": 1.0, "B": 0.0}, index=O.index)
    e, tr, W = EN.backtest(O, reb, EN.strat_topk(score, k=1, buffer=0), cost=0.0, start=O.index[0])
    assert e.iloc[-1] == pytest.approx(1.0)          # compra A ya a 200: no gana el salto
    assert tr.iloc[0]["fecha_ejec"] == nxt


def test_costs_per_side():
    """Comprar 100% cuesta c; rotar todo (vender A y comprar B) cuesta 2c."""
    O = _toy()
    reb = EN.rebalance_dates(O.index, O.index[0])
    sc = pd.DataFrame({"A": 1.0, "B": 0.0}, index=O.index)
    sc.loc[reb[1]:, ["A", "B"]] = [0.0, 1.0]
    e, tr, W = EN.backtest(O, reb, EN.strat_topk(sc, k=1, buffer=0), cost=0.01, start=O.index[0])
    assert e.iloc[-1] == pytest.approx(0.99 * (1 - 0.02))


def test_asset_not_scored_before_history(p):
    """Ningún activo recibe score antes de tener ~1 año de historia (requisito de features)."""
    X = F.build_features(p, ASSETS, bench="SPY")
    X = X[X["xr_ret_21"].notna() & X["tz_ret_21"].notna()]
    first = X.reset_index().groupby("ticker")["date"].min()
    first_px = p["close"][ASSETS].apply(lambda s: s.first_valid_index())
    gap = (first - first_px.reindex(first.index)).dt.days
    assert (gap >= 365).all(), gap[gap < 365]
