"""Entrena (walk-forward, mismo esquema auditado) los modelos de la fase de mejora en U30 y U50.
Guarda predicciones OOS por modelo en audit/out/mejora_preds_<U>.pkl"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from common import *  # noqa
from exp_50 import NEW20
from tml import model as M

U50 = list(U30) + NEW20


def wf_et(X, y, cfg):
    """Walk-forward idéntico a exp_v3.walk_forward_reg (folds, purga, embargo) con ExtraTrees."""
    dates = X.index.get_level_values("date")
    udates = pd.DatetimeIndex(sorted(dates.unique()))
    gap = cfg.horizon + cfg.embargo_days
    starts = pd.date_range(f"{cfg.first_test_year}-01-01", udates[-1], freq=f"{cfg.retrain_months}MS")
    cols = M.feature_cols(X)
    out = []
    for i, ts in enumerate(starts):
        te = starts[i + 1] if i + 1 < len(starts) else udates[-1] + pd.Timedelta(days=1)
        test_m = (dates >= ts) & (dates < te)
        if not test_m.any():
            continue
        train_end = M._bdays_before(udates, ts, gap)
        val_start = ts - pd.DateOffset(months=cfg.val_months)
        fit_end = M._bdays_before(udates, val_start, gap)
        fit_m = (dates < fit_end) & y.notna().values
        val_m = (dates >= val_start) & (dates < train_end) & y.notna().values
        if fit_m.sum() < 5000 or val_m.sum() < 500:      # mismos folds que LGBM/Ridge
            continue
        tr = (dates < train_end) & y.notna().values      # sin early stopping: usa fit + validación
        yy = y[tr]
        m = make_pipeline(SimpleImputer(strategy="median"),
                          ExtraTreesRegressor(n_estimators=300, min_samples_leaf=200, max_features=0.5,
                                              n_jobs=4, random_state=0))
        m.fit(X.loc[tr, cols], yy.clip(yy.quantile(0.01), yy.quantile(0.99)))
        out.append(pd.DataFrame({"prob": m.predict(X.loc[test_m, cols])}, index=X.loc[test_m].index))
    return pd.concat(out)


def run(name, assets):
    path = os.path.join(OUT, f"mejora_preds_{name}.pkl")
    if os.path.exists(path):
        return
    t0 = time.time()
    p = load_prices(assets + ["SPY", "^VIX", "^TNX"])
    cfg = Config()
    X = F.build_features(p, assets, bench="SPY")
    X = X[X["xr_ret_21"].notna() & X["tz_ret_21"].notna()]
    f63 = fwd_open_to_open(p, assets, 63).stack(future_stack=True).reindex(X.index)
    y = f63 - f63.groupby(level="date").transform("median")
    P = {}
    for s in range(5):
        c = Config(**{**cfg.__dict__, "horizon": 63, "lgb_params": {**cfg.lgb_params, "seed": s, "n_jobs": 4}})
        P[f"lgb_s{s}"] = walk_forward_reg(X, y, c, "lgb")["prob"]
        print(name, "lgb seed", s, f"{time.time()-t0:.0f}s", flush=True)
    c63 = Config(**{**cfg.__dict__, "horizon": 63})
    P["ridge"] = walk_forward_reg(X, y, c63, "ridge")["prob"]
    P["et"] = wf_et(X, y, c63)["prob"]
    print(name, "ET", f"{time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(P).to_pickle(path)


if __name__ == "__main__":
    run("U30", list(U30))
    run("U50", U50)
