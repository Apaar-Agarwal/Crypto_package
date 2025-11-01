import joblib, os, json
from typing import Any

def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    return joblib.load(model_path)

def load_feature_list(path: str = None):
    """
    Optionally ship a feature list txt/json with your package (or embed in code).
    """
    if path and os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    # Default to the list used during training:
    return ["open","low","close","volume","marketcap","price_change","volatility_abs",
            "ret_1d","ret_7d","ma_7","ma_30","vol_ma_7","vol_ma_30"]
