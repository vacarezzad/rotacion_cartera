"""Proyecto Alpha: descarga de datos de investigación (corre en GitHub Actions; el container no llega a estas APIs).

Partes (argumento opcional: lista separada por comas; por defecto todas las que falten):
  french  -> alpha/data/french/*.csv    Ken French Data Library (factores y carteras, sin sesgo de supervivencia)
  aqr     -> alpha/data/aqr/*.xlsx       AQR data sets (QMJ, BAB, TSMOM, value/momentum everywhere)
  fred    -> alpha/data/fred.csv         series macro (FRED, historia completa)
  shiller -> alpha/data/shiller.xls      CAPE / dividendos / earnings del S&P desde 1871
  prices  -> alpha/data/px_*.parquet     precios diarios de todos los tickers que estuvieron en el S&P 500 desde 1996
                                         + CEDEARs + ETFs (adj close, close, adj open, volumen)
  edgar   -> alpha/data/edgar.parquet    SEC EDGAR companyfacts (fundamentales con fecha de presentación)
FORCE=1 vuelve a bajar todo.
"""
from __future__ import annotations

import io
import os
import sys
import time
import zipfile

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
FORCE = os.environ.get("FORCE") == "1"
BROWSER = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
SEC_UA = {"User-Agent": os.environ.get("SEC_UA") or "estrategias_trading research github-actions@users.noreply.github.com",
          "Accept-Encoding": "gzip, deflate"}

FRENCH = [
    "F-F_Research_Data_Factors", "F-F_Research_Data_Factors_daily", "F-F_Research_Data_5_Factors_2x3",
    "F-F_Research_Data_5_Factors_2x3_daily", "F-F_Momentum_Factor", "F-F_Momentum_Factor_daily",
    "F-F_ST_Reversal_Factor", "F-F_LT_Reversal_Factor",
    "6_Portfolios_ME_Prior_12_2", "25_Portfolios_ME_Prior_12_2", "6_Portfolios_ME_Prior_12_2_Daily",
    "6_Portfolios_2x3", "25_Portfolios_5x5", "6_Portfolios_ME_OP_2x3", "6_Portfolios_ME_INV_2x3",
    "25_Portfolios_ME_OP_5x5", "25_Portfolios_ME_INV_5x5", "25_Portfolios_BEME_OP_5x5",
    "32_Portfolios_ME_BEME_OP_2x4x4", "32_Portfolios_ME_OP_INV_2x4x4", "32_Portfolios_ME_BEME_INV_2x4x4",
    "6_Portfolios_ME_AC_2x3", "6_Portfolios_ME_BETA_2x3", "6_Portfolios_ME_VAR_2x3", "6_Portfolios_ME_RESVAR_2x3",
    "6_Portfolios_ME_NI_2x3", "Portfolios_Formed_on_BETA", "Portfolios_Formed_on_VAR", "Portfolios_Formed_on_RESVAR",
    "Portfolios_Formed_on_ME", "10_Portfolios_Prior_12_2", "Portfolios_Formed_on_E-P", "Portfolios_Formed_on_CF-P",
    "Portfolios_Formed_on_D-P", "Portfolios_Formed_on_OP", "Portfolios_Formed_on_INV", "Portfolios_Formed_on_BE-ME",
    "Portfolios_Formed_on_AC", "Portfolios_Formed_on_NI",
    "49_Industry_Portfolios", "12_Industry_Portfolios", "10_Industry_Portfolios", "12_Industry_Portfolios_daily",
    "Developed_ex_US_5_Factors", "Developed_ex_US_Mom_Factor", "Developed_ex_US_6_Portfolios_ME_Prior_12_2",
    "Emerging_5_Factors", "Emerging_MOM_Factor",
]
AQR = {
    "qmj": "Quality-Minus-Junk-Factors-Monthly.xlsx",
    "bab": "Betting-Against-Beta-Equity-Factors-Monthly.xlsx",
    "tsmom": "Time-Series-Momentum-Factors-Monthly.xlsx",
    "vme": "Value-and-Momentum-Everywhere-Factors-Monthly.xlsx",
    "century": "Century-of-Factor-Premia-Monthly.xlsx",
    "hml_devil": "The-Devil-in-HMLs-Details-Factors-Monthly.xlsx",
}
FRED = ["DGS10", "DGS2", "DGS3MO", "TB3MS", "GS10", "GS1", "FEDFUNDS", "T10Y3M", "T10Y2Y", "BAA", "AAA", "BAA10Y",
        "UNRATE", "CPIAUCSL", "CPILFESL", "INDPRO", "PAYEMS", "ICSA", "NFCI", "ANFCI", "STLFSI4", "WALCL", "M2SL",
        "DTWEXBGS", "TWEXMMTH", "USREC", "UMCSENT", "PERMIT", "HOUST", "CFNAI", "SAHMREALTIME", "VIXCLS",
        "T5YIE", "DFII10", "DCOILWTICO", "RECPROUSM156N", "BAMLC0A0CM", "CP", "GDPC1", "RSAFS", "TOTALSL",
        "DRTSCILM", "MANEMP", "AWHMAN", "NEWORDER", "WTISPLC"]
ETFS = ["SPY", "QQQ", "DIA", "IWM", "VTI", "VOO", "IVV", "VEA", "VWO", "EFA", "EEM", "IEMG", "ACWI", "XLK", "SOXX",
        "SMH", "XLF", "XLE", "XLI", "XLV", "XLY", "XLP", "XLU", "XLB", "XLC", "XLRE", "VIG", "SCHD", "JEPI", "DVY",
        "SDY", "RSP", "SPHQ", "IVE", "IVW", "IJH", "IJR", "MTUM", "QUAL", "USMV", "VLUE", "SPLV", "GLD", "SLV",
        "GDX", "TLT", "IEF", "SHY", "BIL", "SHV", "LQD", "HYG", "TIP", "DBC", "USO", "EWZ", "EWJ", "FXI", "ILF",
        "IBB", "ITA", "ARKK", "CIBR", "COPX", "URA", "ICLN", "XME", "IEUR", "EWY", "SPXL", "UPRO", "SSO", "TQQQ",
        "QLD", "^GSPC", "^IRX", "^VIX", "^TNX", "^SP500TR"]


def _get(url, headers=BROWSER, tries=4, timeout=120):
    for i in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout)
            if r.status_code == 200:
                return r
            print(f"  {r.status_code} {url}")
        except Exception as e:  # noqa: BLE001
            print(f"  error {e} {url}")
        time.sleep(3 * (i + 1))
    return None


def french():
    out = os.path.join(DATA, "french")
    os.makedirs(out, exist_ok=True)
    base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    for name in FRENCH:
        dest = os.path.join(out, name + ".csv")
        if os.path.exists(dest) and not FORCE:
            continue
        r = _get(base + name + "_CSV.zip")
        if r is None:
            print("french FALTA", name)
            continue
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            inner = z.namelist()[0]
            with open(dest, "wb") as f:
                f.write(z.read(inner))
        print("french ok", name)


def aqr():
    out = os.path.join(DATA, "aqr")
    os.makedirs(out, exist_ok=True)
    base = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/"
    for k, fn in AQR.items():
        dest = os.path.join(out, k + ".xlsx")
        if os.path.exists(dest) and not FORCE:
            continue
        r = _get(base + fn, tries=1, timeout=30)
        if r is None or not r.content[:2] == b"PK":
            print("aqr FALTA", k)
            continue
        open(dest, "wb").write(r.content)
        print("aqr ok", k)


def fred():
    dest = os.path.join(DATA, "fred.csv")
    if os.path.exists(dest) and not FORCE:
        return
    cols = []
    fails = 0
    for s in FRED:
        r = _get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", tries=2, timeout=25)
        if r is None:
            print("fred FALTA", s, flush=True)
            fails += 1
            if fails >= 4 and not cols:
                print("fred inaccesible desde Actions, abandono")
                return
            continue
        d = pd.read_csv(io.StringIO(r.text))
        d.columns = ["date", s]
        d["date"] = pd.to_datetime(d["date"])
        d[s] = pd.to_numeric(d[s], errors="coerce")
        cols.append(d.set_index("date")[s])
        print("fred ok", s, d.date.min().date())
        time.sleep(0.5)
    pd.concat(cols, axis=1).sort_index().to_csv(dest)


def shiller():
    dest = os.path.join(DATA, "shiller.xls")
    if os.path.exists(dest) and not FORCE:
        return
    for url in ["http://www.econ.yale.edu/~shiller/data/ie_data.xls", "https://img1.wsimg.com/blobby/go/e5e77e0b-59d1-44d9-ab25-4763ac982e53/downloads/ie_data.xls"]:
        r = _get(url, tries=1, timeout=30)
        if r is not None and len(r.content) > 100000:
            open(dest, "wb").write(r.content)
            print("shiller ok", url)
            return
    print("shiller FALTA")


def _universe():
    h = pd.read_csv(os.path.join(DATA, "sp500_hist_components.csv"))
    s = set()
    for x in h.tickers:
        s.update(x.split(","))
    ced = pd.read_csv(os.path.join(DATA, "cedear_ratios.csv")).ticker.tolist()
    tick = sorted(s | set(ced) | set(ETFS))
    return [t.replace(".", "-") if not t.startswith("^") else t for t in tick]


def prices():
    dest = os.path.join(DATA, "px_adjclose.parquet")
    if os.path.exists(dest) and not FORCE:
        return
    import yfinance as yf
    tick = _universe()
    print("prices: tickers", len(tick))
    frames = {k: [] for k in ("adjclose", "close", "adjopen", "volume")}
    got = set()
    for i in range(0, len(tick), 80):
        chunk = [t for t in tick[i:i + 80]]
        for attempt in range(3):
            todo = [t for t in chunk if t not in got]
            if not todo:
                break
            try:
                raw = yf.download(todo, start="1995-01-01", auto_adjust=False, actions=False, progress=False,
                                  group_by="ticker", threads=True)
            except Exception as e:  # noqa: BLE001
                print("  error", e)
                time.sleep(20)
                continue
            for t in todo:
                try:
                    df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
                    df = df.dropna(subset=["Close"])
                except KeyError:
                    continue
                if len(df) < 20:
                    continue
                adj = df["Adj Close"] if "Adj Close" in df else df["Close"]
                f = adj / df["Close"]
                frames["adjclose"].append(adj.rename(t))
                frames["close"].append(df["Close"].rename(t))
                frames["adjopen"].append((df["Open"] * f).rename(t))
                frames["volume"].append(df["Volume"].rename(t))
                got.add(t)
            time.sleep(5)
        print(f"  {i + len(chunk)}/{len(tick)} con datos {len(got)}")
    for k, v in frames.items():
        w = pd.concat(v, axis=1).sort_index()
        w.index.name = "Date"
        w.astype("float32").to_parquet(os.path.join(DATA, f"px_{k}.parquet"), compression="zstd")
    missing = sorted(set(tick) - got)
    pd.Series(missing, name="ticker").to_csv(os.path.join(DATA, "px_missing.csv"), index=False)
    print("prices: con datos", len(got), "sin datos", len(missing))


EDGAR_TAGS = {
    "us-gaap": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense", "InterestAndDividendIncomeOperating", "GrossProfit", "CostOfRevenue",
                "CostOfGoodsAndServicesSold", "OperatingIncomeLoss", "NetIncomeLoss", "IncomeTaxExpenseBenefit",
                "InterestExpense", "DepreciationDepletionAndAmortization", "DepreciationAndAmortization",
                "EarningsPerShareDiluted", "EarningsPerShareBasic", "Assets", "AssetsCurrent", "Liabilities",
                "LiabilitiesCurrent", "StockholdersEquity", "RetainedEarningsAccumulatedDeficit", "LongTermDebt",
                "LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings",
                "CashAndCashEquivalentsAtCarryingValue", "NetCashProvidedByUsedInOperatingActivities",
                "PaymentsToAcquirePropertyPlantAndEquipment", "ResearchAndDevelopmentExpense",
                "PaymentsForRepurchaseOfCommonStock", "PaymentsOfDividends", "PaymentsOfDividendsCommonStock",
                "CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding",
                "SellingGeneralAndAdministrativeExpense", "InventoryNet", "AccountsReceivableNetCurrent",
                "PropertyPlantAndEquipmentNet", "Goodwill"],
    "ifrs-full": ["Revenue", "GrossProfit", "ProfitLossFromOperatingActivities", "ProfitLoss",
                  "ProfitLossAttributableToOwnersOfParent", "DilutedEarningsLossPerShare", "Assets", "CurrentAssets",
                  "Liabilities", "CurrentLiabilities", "Equity", "CashAndCashEquivalents",
                  "CashFlowsFromUsedInOperatingActivities",
                  "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"],
    "dei": ["EntityCommonStockSharesOutstanding"],
}


def edgar():
    dest = os.path.join(DATA, "edgar.parquet")
    if os.path.exists(dest) and not FORCE:
        return
    r = _get("https://www.sec.gov/files/company_tickers.json", headers=SEC_UA)
    cik = {v["ticker"].upper().replace(".", "-"): int(v["cik_str"]) for v in r.json().values()}
    tick = [t for t in _universe() if t in cik]
    print("edgar: tickers con CIK", len(tick))
    rows = []
    for n, t in enumerate(tick):
        r = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik[t]:010d}.json", headers=SEC_UA, tries=2, timeout=40)
        time.sleep(0.12)
        if r is None:
            continue
        js = r.json().get("facts", {})
        for tax, tags in EDGAR_TAGS.items():
            for tag in tags:
                node = js.get(tax, {}).get(tag)
                if not node:
                    continue
                for unit, obs in node["units"].items():
                    for o in obs:
                        rows.append((t, tag, unit, o.get("start"), o.get("end"), o.get("val"), o.get("fy"),
                                     o.get("fp"), o.get("form"), o.get("filed")))
        if n % 100 == 0:
            print(f"  {n}/{len(tick)} filas {len(rows)}")
    d = pd.DataFrame(rows, columns=["ticker", "tag", "unit", "start", "end", "val", "fy", "fp", "form", "filed"])
    for c in ("start", "end", "filed"):
        d[c] = pd.to_datetime(d[c], errors="coerce")
    d["val"] = pd.to_numeric(d["val"], errors="coerce")
    d = d.drop_duplicates(["ticker", "tag", "unit", "start", "end", "val", "filed"])
    for c in ("ticker", "tag", "unit", "fp", "form"):
        d[c] = d[c].astype("category")
    d.to_parquet(dest, compression="zstd")
    print("edgar filas", len(d))


def splits():
    dest = os.path.join(DATA, "px_splits.parquet")
    if os.path.exists(dest) and not FORCE:
        return
    import yfinance as yf
    tick = [t for t in _universe() if not t.startswith("^")]
    cols = []
    for i in range(0, len(tick), 100):
        chunk = tick[i:i + 100]
        try:
            raw = yf.download(chunk, start="1995-01-01", actions=True, auto_adjust=False, progress=False,
                              group_by="ticker", threads=True, timeout=30)
        except Exception as e:  # noqa: BLE001
            print("  error", e)
            continue
        for t in chunk:
            try:
                s_ = raw[t]["Stock Splits"]
            except KeyError:
                continue
            s_ = s_[s_.fillna(0) > 0]
            if len(s_):
                cols.append(s_.rename(t))
        print(f"  splits {i + len(chunk)}/{len(tick)}", flush=True)
    w = pd.concat(cols, axis=1).sort_index()
    w.index.name = "Date"
    w.to_parquet(dest)
    print("splits: tickers con splits", w.shape[1])


PARTS = {"french": french, "aqr": aqr, "fred": fred, "shiller": shiller, "prices": prices, "edgar": edgar, "splits": splits}

if __name__ == "__main__":
    want = sys.argv[1].split(",") if len(sys.argv) > 1 else list(PARTS)
    for p in want:
        print("==", p)
        try:
            PARTS[p]()
        except Exception as e:  # noqa: BLE001
            print("FALLÓ", p, e)
