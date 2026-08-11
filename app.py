import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
NOTEBOOK_TEST_METRICS = {
    "MAE": 27.984202,
    "RMSE": 47.526323,
    "R2": 0.997731,
}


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


def prepare_training_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_features = build_features(df)
    df_features[SELECTED_TARGET] = df["close"].shift(-1)
    df_features_clean = df_features.dropna().reset_index(drop=True)

    n = len(df_features_clean)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train = df_features_clean.iloc[:train_end].copy()
    val = df_features_clean.iloc[train_end:val_end].copy()
    test = df_features_clean.iloc[val_end:].copy()
    train_val = pd.concat([train, val], ignore_index=True)

    return train_val, test, df_features, df_features_clean


def train_model(df: pd.DataFrame) -> Ridge:
    train_val, test, _, _ = prepare_training_data(df)
    model = Ridge(alpha=10.0)
    model.fit(train_val[FEATURE_COLUMNS], train_val[SELECTED_TARGET])
    return model


def save_model(model: Ridge) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)


def load_model() -> Ridge | None:
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


def get_model(df: pd.DataFrame) -> Ridge:
    model = load_model()
    if model is not None:
        return model

    model = train_model(df)
    save_model(model)
    return model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    st.set_page_config(page_title="Prediksi Harga Emas", layout="wide")
    st.title("Prediksi Harga Emas")

    df = load_data()
    model = get_model(df)

    train_val, test, df_features, df_features_clean = prepare_training_data(df)
    latest_feature_row = df_features.iloc[[-1]]
    prediction = model.predict(latest_feature_row[FEATURE_COLUMNS])[0]

    last_close = float(df["close"].iloc[-1])
    delta_value = float(prediction - last_close)
    delta_pct = float(delta_value / last_close * 100)

    st.subheader("Ringkasan Dataset")
    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah data", f"{len(df):,}")
    col2.metric("Tanggal awal", str(df["date"].min().date()))
    col3.metric("Tanggal akhir", str(df["date"].max().date()))

    st.markdown(f"**Harga emas terakhir:** Rp {last_close:,.2f}")

    st.subheader("Grafik Harga Emas Historis")
    st.line_chart(df.set_index("date")["close"])

    st.subheader("Prediksi Harga Emas Berikutnya")
    pred_col1, pred_col2, pred_col3 = st.columns(3)
    pred_col1.metric("Harga emas terakhir", f"Rp {last_close:,.2f}")
    pred_col2.metric("Prediksi harga emas berikutnya", f"Rp {prediction:,.2f}", delta=f"Rp {delta_value:,.2f}")
    pred_col3.metric("Persentase perubahan", f"{delta_pct:.3f}%")

    st.subheader("Actual vs Prediction")
    test_plot = test[["date", SELECTED_TARGET]].copy()
    test_plot["Prediction"] = model.predict(test[FEATURE_COLUMNS])
    test_plot = test_plot.rename(columns={SELECTED_TARGET: "Actual"})

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(test_plot["date"], test_plot["Actual"], label="Actual", linewidth=2)
    ax.plot(test_plot["date"], test_plot["Prediction"], label="Prediction", linewidth=1)
    ax.set_xlabel("Date")
    ax.set_ylabel("Gold Price")
    ax.legend()
    ax.grid(True)
    st.pyplot(fig)

    st.subheader("Metrik Model")
    st.markdown(
        "Final test set metrics dari notebook:"
        f" MAE = {NOTEBOOK_TEST_METRICS['MAE']},"
        f" RMSE = {NOTEBOOK_TEST_METRICS['RMSE']},"
        f" R² = {NOTEBOOK_TEST_METRICS['R2']}"
    )
    computed_metrics = compute_metrics(test[SELECTED_TARGET].values, test_plot["Prediction"].values)

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("MAE", f"{computed_metrics['MAE']:.6f}")
    metric_col2.metric("RMSE", f"{computed_metrics['RMSE']:.6f}")
    metric_col3.metric("R²", f"{computed_metrics['R2']:.6f}")

    st.info(
        "Model dilatih dengan Ridge alpha=10.0 pada target raw_close menggunakan pipeline feature engineering yang sama seperti di notebook."
    )


if __name__ == "__main__":
    main()
