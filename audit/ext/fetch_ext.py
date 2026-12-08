"""Corre en GitHub Actions (el entorno de la auditoría no tiene acceso a APIs de mercado).
Baja fuentes de contraste para la auditoría y las guarda en audit/ext/data/:
  - nasdaq/<T>.csv : API pública de Nasdaq (ajustada por splits, SIN dividendos)  -> segunda fuente de precios
  - yf_raw/<T>.csv : yfinance auto_adjust=False con Close, Adj Close, Dividends y Stock Splits -> auditoría de ajustes
  - ff/            : factores Fama-French 5 + Momentum diarios (Kenneth French Data Library)
Tiingo no se usa: no hay TIINGO_API_KEY en el repo.
"""
import io, os, sys, time, zipfile
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from tml.sources import nasdaq

U30 = ["NVDA", "GOOGL", "AMD", "QQQ", "MELI", "VIST", "META", "MSFT", "AMZN", "GLD", "AVGO", "MCD", "TSM",
       "ORCL", "TSLA", "MRNA", "GLOB", "AAPL", "KO", "BABA", "INTC", "PEP", "PBR", "V", "IBM", "WMT", "JPM",
       "ASML", "MRVL", "UNH"]
T = U30 + ["SPY"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
for d in ["nasdaq", "yf_raw", "ff"]:
    os.makedirs(os.path.join(OUT, d), exist_ok=True)

for t in T:
    try:
        df = nasdaq(t, "2005-01-01")
        df.to_csv(os.path.join(OUT, "nasdaq", f"{t}.csv"))
        print("nasdaq", t, len(df), df.index.min().date())
    except Exception as e:
        print("nasdaq FALLA", t, e)
    time.sleep(1.5)

import yfinance as yf
for t in T:
    try:
        df = yf.Ticker(t).history(start="2005-01-01", auto_adjust=False, actions=True)
        df.index = df.index.tz_localize(None).normalize()
        df[["Open", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]].round(6).to_csv(
            os.path.join(OUT, "yf_raw", f"{t}.csv"))
        print("yf_raw", t, len(df))
    except Exception as e:
        print("yf_raw FALLA", t, e)

UA = {"User-Agent": "Mozilla/5.0"}
base = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
for name in ["F-F_Research_Data_5_Factors_2x3_daily_CSV.zip", "F-F_Momentum_Factor_daily_CSV.zip"]:
    try:
        z = zipfile.ZipFile(io.BytesIO(requests.get(base + name, headers=UA, timeout=60).content))
        for n in z.namelist():
            open(os.path.join(OUT, "ff", n), "wb").write(z.read(n))
        print("ff", name, "ok")
    except Exception as e:
        print("ff FALLA", name, e)
