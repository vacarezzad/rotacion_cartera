"""Temporal Proyecto Alpha: series macro desde Supabase (cma_series_obs, lectura anon) y desempleo largo de BLS."""
import json, os, time, urllib.request
import pandas as pd
URL = "https://phhpiqwryhqlierztmky.supabase.co"
KEY = (os.environ.get("SUPABASE_ANON_KEY") or "").strip()
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def fetch(path):
    rows = []
    while True:
        q = f"{URL}/rest/v1/{path}&offset={len(rows)}&limit=1000"
        req = urllib.request.Request(q, headers={"apikey": KEY, "Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            page = json.load(r)
        rows += page
        if len(page) < 1000:
            return rows

try:
    d = pd.DataFrame(fetch("cma_series_obs?select=series_key,fecha,value&order=series_key.asc,fecha.asc"))
    d.to_csv(os.path.join(OUT, "cma_series_obs.csv"), index=False)
    print("supabase filas", len(d), d.series_key.nunique())
except Exception as e:
    print("supabase error", e)

rows = []
for y0 in range(1948, 2027, 10):
    for sid in ("LNS14000000",):
        body = json.dumps({"seriesid": [sid], "startyear": str(y0), "endyear": str(min(y0 + 9, 2026))}).encode()
        req = urllib.request.Request("https://api.bls.gov/publicAPI/v1/timeseries/data/", data=body,
                                     headers={"Content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                js = json.load(r)
            for s in js["Results"]["series"]:
                for o in s["data"]:
                    if o["period"].startswith("M") and o["period"] != "M13":
                        rows.append((sid, int(o["year"]), int(o["period"][1:]), float(o["value"])))
            print("bls ok", y0, js.get("status"))
        except Exception as e:
            print("bls error", y0, e)
        time.sleep(2)
if rows:
    pd.DataFrame(rows, columns=["serie", "anio", "mes", "valor"]).to_csv(os.path.join(OUT, "bls_unrate.csv"), index=False)
