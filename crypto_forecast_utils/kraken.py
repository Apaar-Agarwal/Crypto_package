import time
import requests
import pandas as pd
from typing import Optional

KRAKEN_API_URL = "https://api.kraken.com/0/public/OHLC"

def get_ohlc(pair="XRPUSD", interval=1440):
    """
    Fetch OHLC data for Kraken pair and return a clean, typed DataFrame.
    - Ensures numeric dtypes for OHLC/VWAP/volume/count
    - Ensures tz-aware datetime for 'time'
    - Drops the last (potentially partial) candle
    """
    url = f"{KRAKEN_API_URL}?pair={pair}&interval={interval}"
    r = requests.get(url, timeout=15)
    r.raise_for_status()
    payload = r.json()

    if payload.get("error"):
        raise ValueError(f"Kraken API error: {payload['error']}")

    # Kraken returns a dynamic key like XXRPZUSD, so detect it
    result_key = next(k for k in payload["result"].keys() if k != "last")
    table = payload["result"][result_key]

    cols = ["time","open","high","low","close","vwap","volume","count"]
    df = pd.DataFrame(table, columns=cols)

    # Types
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    for c in ["open","high","low","close","vwap","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["count"] = pd.to_numeric(df["count"], errors="coerce").astype("Int64")

    # Drop the live/partial last candle (safer for daily bars)
    if len(df) > 0:
        df = df.iloc[:-1].copy()

    return df.sort_values("time").reset_index(drop=True)

