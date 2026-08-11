import joblib
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

FEATURE_COLUMNS = [
    'close_lag_1', 'close_lag_2', 'close_lag_3', 'close_lag_5', 'close_lag_7',
    'close_lag_14', 'close_lag_21', 'close_lag_30',
    'return_lag_1', 'return_lag_2', 'return_lag_3', 'return_lag_5', 'return_lag_7',
    'return_lag_14', 'return_lag_21',
    'delta_lag_1', 'delta_lag_7', 'delta_lag_14', 'delta_lag_21',
    'ma_7', 'ma_14', 'ma_21', 'ma_30', 'ma_60',
    'std_7', 'std_14', 'std_21', 'std_30',
    'min_21', 'max_21', 'range_21',
    'ema_7', 'ema_14', 'ema_21',
    'mom_7', 'mom_14', 'mom_21',
    'weekday', 'month'
]

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "ridge_model.pkl"
DATA_PATH = Path("gold.csv")
SELECTED_TARGET = "raw_close"


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    lags = [1, 2, 3, 5, 7, 14, 21, 30]
    for lag in lags:
        data[f"close_lag_{lag}"] = data["close"].shift(lag)
        data[f"return_lag_{lag}"] = data["close"].pct_change(lag)
        data[f"delta_lag_{lag}"] = data["close"].diff(lag)

    windows = [7, 14, 21, 30, 60]
    for w in windows:
        data[f"ma_{w}"] = data["close"].rolling(w).mean()
        data[f"std_{w}"] = data["close"].rolling(w).std()
        data[f"min_{w}"] = data["close"].rolling(w).min()
        data[f"max_{w}"] = data["close"].rolling(w).max()
        data[f"range_{w}"] = data[f"max_{w}"] - data[f"min_{w}"]
        data[f"ema_{w}"] = data["close"].ewm(span=w, adjust=False).mean()
        data[f"mom_{w}"] = data["close"] / data["close"].shift(w) - 1

    data["weekday"] = data["date"].dt.weekday
    data["month"] = data["date"].dt.month
    return data


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def prepare_training_data(df: pd.DataFrame):
    df_features = build_features(df)
    df_features[SELECTED_TARGET] = df["close"].shift(-1)
    df_features_clean = df_features.dropna().reset_index(drop=True)
    n = len(df_features_clean)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    train = df_features_clean.iloc[:train_end].copy()
    val = df_features_clean.iloc[train_end:val_end].copy()
    train_val = pd.concat([train, val], ignore_index=True)
    return train_val


def train_model(df: pd.DataFrame):
    train_val = prepare_training_data(df)
    model = Ridge(alpha=10.0)
    model.fit(train_val[FEATURE_COLUMNS], train_val[SELECTED_TARGET])
    return model


def save_model(model):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


if __name__ == "__main__":
    df = load_data()
    model = train_model(df)
    save_model(model)
    print(f"Saved Ridge model to {MODEL_PATH}")
