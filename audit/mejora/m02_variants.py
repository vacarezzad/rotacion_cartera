"""Corre las 20 variantes pre-registradas (PRE_REGISTRO.md) con el motor auditado."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from scipy import stats
from common import *  # noqa
from exp_50 import NEW20
import engine as EN
from metrics import perf, rel

U50 = list(U30) + NEW20
p = load_prices(U50 + ["SPY", "^VIX", "^TNX", "BIL"])
C, Op = p["close"], p["open"]
rf = C["BIL"].pct_change()
SEL, HOLD = ("2012-01-01", "2021-12-31"), ("2022-01-01", "2026-12-31")


def xrank_df(s):   # Series (date,ticker) -> rank pct por fecha
    return s.groupby(level="date").rank(pct=True)


def signals(name):
    P = pd.read_pickle(os.path.join(OUT, f"mejora_preds_{name}.pkl"))
    lgb5 = P[[f"lgb_s{s}" for s in range(5)]].mean(axis=1)
    e41 = (xrank_df(P["lgb_s0"]) + xrank_df(P["ridge"])) / 2
    e45 = (xrank_df(lgb5) + xrank_df(P["ridge"])) / 2
    eet = (xrank_df(lgb5) + xrank_df(P["ridge"]) + xrank_df(P["et"])) / 3
    return {"E4-1": e41.unstack(), "E4-5": e45.unstack(), "E4+ET": eet.unstack()}


SIG = {"U30": signals("U30"), "U50": signals("U50")}
vol63 = np.log(C).diff().rolling(63).std()
mom = C.shift(21) / C.shift(252) - 1
dv60 = (C * p["volume"]).rolling(60).mean()
spy_ma = C["SPY"] > C["SPY"].rolling(200).mean()


def pit_mask(assets, n=30):
    d = dv60[assets]
    r = d.rank(axis=1, ascending=False)
    return r <= n


PIT = pit_mask(U50)


def make_fn(score, k, weights="ew", core=0.0, regime=False, elig=None):
    def fn(d, held):
        if d not in score.index:
            return None
        row = score.loc[d]
        if elig is not None:
            row = row.where(elig.loc[d].reindex(row.index).fillna(False))
        picks = EN.topk(row, held, k)
        if not picks:
            return None
        if weights == "iv":
            iv = 1 / vol63.loc[d, picks].clip(lower=1e-4)
            w = iv / iv.sum()
        else:
            w = pd.Series(1.0 / len(picks), index=picks)
        if core > 0:
            a = row.dropna().index
            w = ((1 - core) * w).add(pd.Series(core / len(a), index=a), fill_value=0.0)
        if regime and not spy_ma.loc[d]:
            w = w * 0.5
            w["BIL"] = 0.5
        return w
    return fn


def ew_fn(score, elig=None):
    def fn(d, held):
        row = score.loc[d].dropna()
        if elig is not None:
            row = row[elig.loc[d].reindex(row.index).fillna(False)]
        return pd.Series(1 / len(row), index=row.index)
    return fn


S30, S50 = SIG["U30"], SIG["U50"]
m30 = (0.5 * S30["E4-5"].rank(axis=1, pct=True) + 0.5 * mom[U30].reindex(S30["E4-5"].index).where(S30["E4-5"].notna()).rank(axis=1, pct=True))
V = {
    "V01": ("U30", S30["E4-1"], 5, "ew", {}),
    "V02": ("U30", S30["E4-5"], 5, "ew", {}),
    "V03": ("U30", S30["E4-5"], 8, "ew", {}),
    "V04": ("U30", S30["E4-5"], 10, "ew", {}),
    "V05": ("U30", S30["E4-5"], 8, "iv", {}),
    "V06": ("U30", S30["E4-5"], 10, "iv", {}),
    "V07": ("U30", S30["E4+ET"], 5, "ew", {}),
    "V08": ("U30", S30["E4+ET"], 8, "ew", {}),
    "V09": ("U30", S30["E4+ET"], 8, "iv", {}),
    "V10": ("U30", m30, 8, "ew", {}),
    "V11": ("U50", S50["E4-5"], 5, "ew", {}),
    "V12": ("U50", S50["E4-5"], 8, "ew", {}),
    "V13": ("U50", S50["E4-5"], 10, "iv", {}),
    "V14": ("U50", S50["E4+ET"], 8, "ew", {}),
    "V15": ("PIT30", S50["E4-5"], 5, "ew", {"elig": PIT}),
    "V16": ("PIT30", S50["E4-5"], 8, "ew", {"elig": PIT}),
    "V17": ("PIT30", S50["E4-5"], 10, "iv", {"elig": PIT}),
    "V18": ("PIT30", S50["E4+ET"], 8, "ew", {"elig": PIT}),
    "V19": ("U30", S30["E4-5"], 5, "ew", {"core": 0.5}),
    "V20": ("U30", S30["E4-5"], 8, "iv", {"regime": True}),
}
DESC = {k: f"{v[0]} | {'E4-1' if k=='V01' else ('E4+ET' if k in ('V07','V08','V09','V14','V18') else ('E4-5+Mom' if k=='V10' else 'E4-5'))} | k={v[2]} | {v[3].upper()}" + (" | 50% EW core" if k == "V19" else "") + (" | régimen SMA200" if k == "V20" else "") for k, v in V.items()}

start = pd.Timestamp("2012-01-03")
cols = U50 + ["SPY", "BIL"]
O = Op[cols]
reb = EN.rebalance_dates(O.index, start)
curves = {}
for cost_lab, c in [("base", 0.0094), ("stress", 0.02)]:
    curves[(cost_lab, "SPY")] = EN.backtest(O, reb, lambda d, h: pd.Series({"SPY": 1.0}), cost=c, start=start)[0]
    curves[(cost_lab, "EW U30")] = EN.backtest(O, reb, ew_fn(S30["E4-1"]), cost=c, start=start)[0]
    curves[(cost_lab, "EW U50")] = EN.backtest(O, reb, ew_fn(S50["E4-5"]), cost=c, start=start)[0]
    curves[(cost_lab, "EW PIT30")] = EN.backtest(O, reb, ew_fn(S50["E4-5"], PIT), cost=c, start=start)[0]
    for k, (u, sc, kk, w, ex) in V.items():
        e, tr, _ = EN.backtest(O, reb, make_fn(sc, kk, w, **ex), cost=c, start=start)
        curves[(cost_lab, k)] = e
        if cost_lab == "base":
            curves[("turnover", k)] = EN.turnover(tr, e)
    print("listo", cost_lab, flush=True)


def seg(e, a, b):
    x = e.loc[a:b]
    return x / x.iloc[0]


rows = []
for k in list(V) + ["EW U30", "EW U50", "EW PIT30", "SPY"]:
    u = V[k][0] if k in V else None
    ewk = f"EW {u}" if u else None
    row = {"id": k, "descripción": DESC.get(k, k)}
    for lab, (a, b) in [("sel", SEL), ("hold", HOLD), ("total", ("2012", "2026"))]:
        e = seg(curves[("base", k)], a, b)
        pf = perf(e, rf)
        row.update({f"CAGR_{lab}": pf["CAGR"], f"Sharpe_{lab}": pf["Sharpe"], f"MaxDD_{lab}": pf["MaxDD"]})
        if ewk:
            pe = perf(seg(curves[("base", ewk)], a, b), rf)
            row[f"Sharpe_EW_{lab}"] = pe["Sharpe"]
            row[f"dCAGR_EW_{lab}"] = pf["CAGR"] - pe["CAGR"]
        row[f"dCAGR_SPY_{lab}"] = pf["CAGR"] - perf(seg(curves[("base", "SPY")], a, b))["CAGR"]
    row["CAGR_total_stress"] = perf(curves[("stress", k)])["CAGR"]
    row["turnover"] = curves.get(("turnover", k), np.nan)
    rows.append(row)
R = pd.DataFrame(rows)
# criterio pre-registrado
R["pasa_sel"] = (R["Sharpe_sel"] >= R["Sharpe_EW_sel"]) & (R["MaxDD_sel"] >= -0.45)
cand = R[R.id.str.startswith("V")].sort_values(["pasa_sel", "Sharpe_sel", "MaxDD_sel"], ascending=[False, False, False])
R["rank_sel"] = R.id.map({k: i + 1 for i, k in enumerate(cand.id)})


# bootstrap por bloques del exceso contra EW en el holdout y total + DSR
rng = np.random.default_rng(11)


def boot_p(a, b, L=63, B=4000):
    ra, rb = np.log1p(a.pct_change()).dropna(), np.log1p(b.reindex(a.index).pct_change()).dropna()
    d = (ra - rb).dropna().values
    n = len(d)
    k = int(np.ceil(n / L))
    st = rng.integers(0, n, size=(B, k))
    idx = ((st[:, :, None] + np.arange(L)) % n).reshape(B, -1)[:, :n]
    return ((d - d.mean())[idx].mean(1) >= d.mean()).mean()


em = 0.5772156649
pv, dsr = {}, {}
irs = []
for k in V:
    ewk = f"EW {V[k][0]}"
    a, b = curves[("base", k)], curves[("base", ewk)]
    pv[k] = boot_p(a, b)
    ex = (a.pct_change() - b.pct_change()).dropna()
    irs.append(ex.mean() / ex.std())
sd_ir = np.std(irs)
for i, k in enumerate(V):
    ewk = f"EW {V[k][0]}"
    ex = (curves[("base", k)].pct_change() - curves[("base", ewk)].pct_change()).dropna()
    sr = ex.mean() / ex.std()
    N = 110
    sr0 = sd_ir * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(len(ex) - 1) / np.sqrt(1 - stats.skew(ex) * sr + (stats.kurtosis(ex, fisher=False) - 1) / 4 * sr ** 2)
    dsr[k] = stats.norm.cdf(z)
R["p_boot_vs_EW_total"] = R.id.map(pv)
R["p_Bonferroni_N110"] = (R["p_boot_vs_EW_total"] * 110).clip(upper=1)
R["DSR_IR_vs_EW_N110"] = R.id.map(dsr)
# holdout: p del exceso contra EW solo en 2022-2026
R["p_boot_vs_EW_hold"] = R.id.map({k: boot_p(seg(curves[("base", k)], *HOLD), seg(curves[("base", f"EW {V[k][0]}")], *HOLD)) for k in V})
R.to_csv(os.path.join(OUT, "mejora_resultados.csv"), index=False)
pd.DataFrame({f"{a}|{b}": e for (a, b), e in curves.items() if a != "turnover"}).to_csv(os.path.join(OUT, "mejora_curvas.csv"))
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 40)
show = ["id", "descripción", "rank_sel", "pasa_sel", "CAGR_sel", "Sharpe_sel", "Sharpe_EW_sel", "MaxDD_sel", "CAGR_hold", "Sharpe_hold",
        "Sharpe_EW_hold", "MaxDD_hold", "dCAGR_EW_hold", "CAGR_total", "Sharpe_total", "MaxDD_total", "CAGR_total_stress", "turnover",
        "p_boot_vs_EW_total", "p_Bonferroni_N110", "DSR_IR_vs_EW_N110", "p_boot_vs_EW_hold"]
print(R.sort_values("rank_sel")[show].round(3).to_string(index=False))
