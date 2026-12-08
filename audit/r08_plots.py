import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import OUT
cur = pd.read_csv(f"{OUT}/02_curvas.csv", index_col=0, parse_dates=True)
b = {c.split(" | ")[1]: cur[c] for c in cur.columns if c.startswith("base")}
M = pd.read_pickle(f"{OUT}/02_random_base.pkl")
fig, ax = plt.subplots(2, 1, figsize=(11, 9), dpi=130, gridspec_kw={"height_ratios": [3, 1.3]})
ax[0].fill_between(M.index, M.quantile(.05, axis=1), M.quantile(.95, axis=1), color="#ccc", alpha=.6, label="Ranking aleatorio (p5-p95, 1000 corridas)")
for k, c, lw in [("7 E4 + sorpresa (estrategia)", "#c0392b", 2.2), ("5 E4 sin sorpresa", "#e67e22", 1.2), ("3 Momentum 12-1 top5", "#2980b9", 1.2),
                 ("2 B&H equiponderado universo (rebal. trimestral)", "#27ae60", 1.6), ("1 SPY buy&hold (retorno total)", "#333", 1.6)]:
    ax[0].plot(b[k].index, b[k], color=c, lw=lw, label=k[2:])
ax[0].set_yscale("log"); ax[0].legend(fontsize=8, loc="upper left"); ax[0].grid(alpha=.3)
ax[0].set_title("Curvas recalculadas desde cero, 2012-2026, neto de costos base (0,94% por lado), motor único", fontsize=10)
t1, ew = b["7 E4 + sorpresa (estrategia)"], b["2 B&H equiponderado universo (rebal. trimestral)"]
for e, c, lab in [(t1, "#c0392b", "E4 + sorpresa"), (ew, "#27ae60", "B&H EW universo"), (b["1 SPY buy&hold (retorno total)"], "#333", "SPY")]:
    ax[1].plot(e.index, e / e.cummax() - 1, color=c, lw=1, label=lab)
ax[1].set_title("Drawdown", fontsize=10); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(f"{OUT}/curvas_auditoria.png")
print("ok")
