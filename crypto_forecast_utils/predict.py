from typing import Optional, Literal
import pandas as pd
import numpy as np
from .kraken import get_ohlc
from .features import make_daily_features
from .model_io import load_model, load_feature_list


def predict_next_high(
    model_path: str,
    pair: str = "XRPUSD",
    interval: int = 1440,
    use_rows: int = 60,
    engine: Literal["xgb", "arima"] = "xgb",
    feature_list_path: Optional[str] = None
) -> dict:
    """
    Pull the latest OHLC candles from Kraken, build features, and predict tomorrow's HIGH price.
    Returns a dictionary ready for FastAPI JSON response.
    """

    # Fetch OHLC data
    ohlc = get_ohlc(pair=pair, interval=interval)
    if ohlc.empty:
        raise ValueError(f"No OHLC data returned for {pair} from Kraken.")

    # Keep the most recent 'use_rows' committed daily rows
    ohlc = ohlc.tail(use_rows).reset_index(drop=True)

    # ========================================================
    # ARIMA branch
    # ========================================================
    if engine == "arima":
        from statsmodels.tsa.arima.model import ARIMAResults
        arima_model = load_model(model_path)
        fc = arima_model.get_forecast(steps=1)
        yhat = float(fc.predicted_mean.iloc[0])
        return {
            "pair": pair,
            "engine": engine,
            "asof": ohlc["time"].iloc[-1].isoformat(),
            "predicted_high": yhat,
        }

    # ========================================================
    # XGBoost / tree-based regression branch
    # ========================================================
    feats = make_daily_features(ohlc)
    feature_cols = load_feature_list(feature_list_path)

    # Ensure features exist
    for col in feature_cols:
        if col not in feats.columns:
            feats[col] = np.nan

    # Clean and fill
    feats = feats[feature_cols].fillna(method="ffill").fillna(0.0)

    # Use last row safely
    if feats.empty:
        raise ValueError("Feature DataFrame is empty after processing.")
    row = feats.iloc[[-1]]

    model = load_model(model_path)
    yhat = float(model.predict(row)[0])

    return {
        "pair": pair,
        "engine": engine,
        "asof": ohlc['time'].iloc[-1].isoformat(),
        "predicted_high": yhat,
        "features_used": feature_cols,
        "rows_used": len(ohlc),
    }

