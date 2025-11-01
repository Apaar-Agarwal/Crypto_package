import numpy as np
import pandas as pd

DEFAULT_FEATURES = [
    "open","low","close","volume","marketcap",
    "price_change","volatility_abs","ret_1d","ret_7d",
    "ma_7","ma_30","vol_ma_7","vol_ma_30"
]

def make_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build model-ready features from typed OHLC DataFrame.
    Expects columns: time, open, high, low, close, vwap, volume, count
    """
    df = df.copy()

    # Ensure numeric (defensive)
    for c in ["open","high","low","close","vwap","volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Core engineered features
    df["price_change"]   = df["close"] - df["open"]
    df["volatility_abs"] = df["high"]  - df["low"]
    df["ret_1d"]         = df["close"].pct_change(1)
    df["ret_7d"]         = df["close"].pct_change(7)

    df["ma_7"]      = df["close"].rolling(7, min_periods=1).mean()
    df["ma_30"]     = df["close"].rolling(30, min_periods=1).mean()
    df["vol_ma_7"]  = df["volume"].rolling(7, min_periods=1).mean()
    df["vol_ma_30"] = df["volume"].rolling(30, min_periods=1).mean()

    # Market cap isn’t provided by Kraken. Keep column to satisfy some models.
    if "marketcap" not in df.columns:
        df["marketcap"] = np.nan  # you can also set to 0.0 if your model expects it

    # Rename time column to a consistent label the rest of your code expects (optional)
    # Keep 'time' as is; your predict.py uses ohlc["time"] for asof

    return df

