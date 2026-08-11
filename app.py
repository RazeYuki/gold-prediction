"""Aplikasi Streamlit untuk prediksi harga emas satu langkah ke depan.

Model dan definisi fitur mengikuti gold_optimized.ipynb.  Model tidak dilatih
di aplikasi; file model/ridge_model.pkl hanya dimuat untuk inferensi.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "gold.csv"
MODEL_PATH = BASE_DIR / "model" / "ridge_model.pkl"


@st.cache_data
def load_history() -> pd.DataFrame:
    """Load the same chronological close-price history used by the notebook."""
    data = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return data.sort_values("date").reset_index(drop=True)


@st.cache_resource
def load_model():
    """Load the already-trained Ridge model once per Streamlit process."""
    return joblib.load(MODEL_PATH)


def build_features(data: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the feature engineering from gold_optimized.ipynb exactly."""
    frame = data.copy()

    for lag in [1, 2, 3, 5, 7, 14, 21, 30]:
        frame[f"close_lag_{lag}"] = frame["close"].shift(lag)
        frame[f"return_lag_{lag}"] = frame["close"].pct_change(lag)
        frame[f"delta_lag_{lag}"] = frame["close"].diff(lag)

    for window in [7, 14, 21, 30, 60]:
        frame[f"ma_{window}"] = frame["close"].rolling(window).mean()
        frame[f"std_{window}"] = frame["close"].rolling(window).std()
        frame[f"min_{window}"] = frame["close"].rolling(window).min()
        frame[f"max_{window}"] = frame["close"].rolling(window).max()
        frame[f"range_{window}"] = frame[f"max_{window}"] - frame[f"min_{window}"]
        frame[f"ema_{window}"] = frame["close"].ewm(span=window, adjust=False).mean()
        frame[f"mom_{window}"] = frame["close"] / frame["close"].shift(window) - 1

    frame["weekday"] = frame["date"].dt.weekday
    frame["month"] = frame["date"].dt.month
    return frame


def prediction_dates(last_history_date: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Treat the input as the latest price available on the next business day."""
    today = pd.Timestamp.now().normalize()
    candidate = max(today, last_history_date.normalize() + pd.offsets.BDay(1))
    observation_date = pd.offsets.BDay().rollforward(candidate)
    next_date = observation_date + pd.offsets.BDay(1)
    return observation_date, next_date


def features_from_user_price(
    history: pd.DataFrame, current_price: float, observation_date: pd.Timestamp, model
) -> pd.DataFrame:
    """Append the user price to history, then construct the model's 39 features."""
    prices = history[["date", "close"]].copy()
    prices = pd.concat(
        [
            prices,
            pd.DataFrame({"date": [observation_date], "close": [float(current_price)]}),
        ],
        ignore_index=True,
    )
    featured = build_features(prices)
    feature_row = featured.loc[:, list(model.feature_names_in_)].tail(1)

    if feature_row.isna().any(axis=None):
        raise ValueError("Riwayat harga belum cukup untuk menghitung seluruh fitur model.")
    return feature_row


def main() -> None:
    st.set_page_config(page_title="Prediksi Harga Emas", page_icon="🟡", layout="wide")
    st.title("Prediksi Harga Emas")
    st.caption("Prediksi satu hari bursa berikutnya dengan model Ridge yang telah dilatih.")

    try:
        history = load_history()
        model = load_model()
    except FileNotFoundError as error:
        st.error(f"File yang diperlukan tidak ditemukan: {error.filename}")
        st.stop()

    required_columns = {"date", "close"}
    if not required_columns.issubset(history.columns):
        st.error("gold.csv harus memiliki kolom `date` dan `close`.")
        st.stop()

    if getattr(model, "n_features_in_", None) != 39:
        st.error("Model Ridge tidak memiliki struktur 39 fitur yang diharapkan.")
        st.stop()

    last_price = float(history["close"].iloc[-1])
    observation_date, next_prediction_date = prediction_dates(history["date"].iloc[-1])

    with st.form("prediction_form"):
        current_price = st.number_input(
            "Masukkan Harga Emas Saat Ini (USD)",
            min_value=0.01,
            value=last_price,
            step=1.0,
            format="%.2f",
            help="Masukkan harga penutupan/latest price dalam USD.",
        )
        submitted = st.form_submit_button("Prediksi Harga", type="primary")

    if submitted:
        try:
            model_features = features_from_user_price(history, current_price, observation_date, model)
            predicted_price = float(model.predict(model_features)[0])
        except (ValueError, KeyError) as error:
            st.error(f"Prediksi tidak dapat dibuat: {error}")
        else:
            change = predicted_price - current_price
            percent_change = (change / current_price) * 100
            direction = "NAIK" if change > 0 else "TURUN" if change < 0 else "TETAP"

            st.subheader("Prediksi Harga Emas Berikutnya")
            first, second, third = st.columns(3)
            first.metric("Harga saat ini", f"USD {current_price:,.2f}")
            second.metric(
                "Prediksi berikutnya",
                f"USD {predicted_price:,.2f}",
                delta=f"{change:+,.2f} USD",
            )
            third.metric("Persentase perubahan", f"{percent_change:+.2f}%")
            st.info(f"Prediksi: **{direction}** untuk {next_prediction_date:%d %B %Y}.")
            st.caption(
                f"Input diperlakukan sebagai harga terbaru pada {observation_date:%d %B %Y}; "
                "riwayat pada gold.csv digunakan untuk menghitung fitur lag dan rolling."
            )

    st.divider()
    st.subheader("Dashboard Historis Harga Emas")
    chart_data = history.set_index("date")[["close"]].rename(columns={"close": "Harga penutupan (USD)"})
    st.line_chart(chart_data, use_container_width=True)

    left, right = st.columns(2)
    left.metric("Harga historis terakhir", f"USD {last_price:,.2f}")
    right.metric("Tanggal data historis terakhir", history["date"].iloc[-1].strftime("%d %B %Y"))

    with st.expander("Metode prediksi"):
        st.write(
            "Model Ridge menggunakan 39 fitur yang dibangun dari riwayat harga: lag, return, "
            "delta, statistik rolling, EMA, momentum, hari dalam minggu, dan bulan. "
            "Aplikasi tidak melakukan retraining dan tidak mengubah evaluasi model."
        )


if __name__ == "__main__":
    main()
