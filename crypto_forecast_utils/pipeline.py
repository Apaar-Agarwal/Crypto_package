from crypto_forecast_utils.kraken import get_ohlc
from crypto_forecast_utils.features import make_daily_features
from crypto_forecast_utils.model_io import load_model
from crypto_forecast_utils.predict import predict_next_high
import pandas as pd

def run_realtime_prediction(model_path: str, pair="XRPUSD", engine="xgb"):
    """Fetch latest OHLC data, build features, and run prediction."""
    df = get_ohlc(pair, interval=1440)
    feats = make_daily_features(df)

    # Drop NA rows and select last one for prediction
    feats = feats.dropna().reset_index(drop=True)
    latest = feats.tail(1)

    model = load_model(model_path)
    yhat = model.predict(latest.drop(columns=["timeopen", "high"], errors="ignore"))[0]

    return {
        "pair": pair,
        "engine": engine,
        "asof": str(latest["timeopen"].values[-1]),
        "predicted_high": float(yhat)
    }
