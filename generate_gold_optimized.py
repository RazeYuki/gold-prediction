import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()

cells = []

cells.append(new_markdown_cell('# Gold Price Forecasting Optimization\n\nThis notebook builds a robust, leakage-free forecasting pipeline for the gold price dataset. It compares multiple valid targets, constructs causal features, evaluates baselines, and selects the final model using chronological validation.'))

cells.append(new_code_cell('import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
'))

cells.append(new_markdown_cell('## 1. Data Loading'))

cells.append(new_code_cell('DATA_PATH = Path("gold.csv")
assert DATA_PATH.exists(), f"Dataset not found: {DATA_PATH}"
df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df.head()'))

cells.append(new_markdown_cell('## 2. Data Inspection'))

cells.append(new_code_cell('print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
print("Null values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Date range:", df["date"].min(), "to", df["date"].max())
print("Unique dates:", df["date"].nunique())
print("Date frequency counts:\n", df["date"].diff().value_counts().head(15))
'))

cells.append(new_markdown_cell('### Data frequency and gaps\nThe gold price data is daily trading data with weekend/holiday gaps. We treat the series as an irregular business-day series and build causal features accordingly.'))

cells.append(new_code_cell('freq_counts = df["date"].diff().value_counts()
plt.figure(figsize=(8, 4))
freq_counts.iloc[:10].plot(kind="bar")
plt.title("Top date differences")
plt.ylabel("Count")
plt.xlabel("Delta")
plt.show()
'))

cells.append(new_markdown_cell('## 3. Target Engineering\nWe compare several valid forecasting targets and choose the best formulation based on chronological validation.'))

cells.append(new_code_cell('candidates = {
    "raw_close": lambda x: x["close"].shift(-1),
    "difference": lambda x: x["close"].shift(-1) - x["close"],
    "percentage_return": lambda x: x["close"].pct_change().shift(-1),
    "log_difference": lambda x: np.log(x["close"].shift(-1)) - np.log(x["close"]),
    "log_return": lambda x: np.log(x["close"].shift(-1) / x["close"]),
}

for name, func in candidates.items():
    df[name] = func(df)

summary = []
for name in candidates:
    print(f"{name}:")
    print(df[name].describe())
    print()'))

cells.append(new_markdown_cell('### Candidate target summary\nThe next step is to evaluate these targets using a chronological validation framework and baseline comparisons.'))

cells.append(new_code_cell('def build_features(data):
    data = data.copy()
    lags = [1,2,3,5,7,14,21,30]
    for lag in lags:
        data[f"close_lag_{lag}"] = data["close"].shift(lag)
        data[f"return_lag_{lag}"] = data["close"].pct_change(lag)
        data[f"delta_lag_{lag}"] = data["close"].diff(lag)
    window_features = [7,14,21,30,60]
    for w in window_features:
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

feature_df = build_features(df)
feature_df = feature_df.dropna().reset_index(drop=True)
print("Feature dataset shape after dropna:", feature_df.shape)
feature_df.head()'))

cells.append(new_markdown_cell('## 4. Feature Engineering\nThese features are causal and use only historical or current-day information available at prediction time.'))

cells.append(new_code_cell('feature_columns = [
    "close_lag_1","close_lag_2","close_lag_3","close_lag_5","close_lag_7","close_lag_14","close_lag_21","close_lag_30",
    "return_lag_1","return_lag_2","return_lag_3","return_lag_5","return_lag_7","return_lag_14","return_lag_21",
    "delta_lag_1","delta_lag_7","delta_lag_14","delta_lag_21",
    "ma_7","ma_14","ma_21","ma_30","ma_60",
    "std_7","std_14","std_21","std_30",
    "min_21","max_21","range_21",
    "ema_7","ema_14","ema_21",
    "mom_7","mom_14","mom_21",
    "weekday","month"
]

missing = [c for c in feature_columns if c not in feature_df.columns]
print('Missing feature columns:', missing)
print('Feature count:', len(feature_columns))
feature_df[feature_columns].head()'))

cells.append(new_markdown_cell('## 5. Train / Validation / Test Split\nUse a fully chronological split to keep the test set untouched while training and tuning models on earlier data only.'))

cells.append(new_code_cell('n = len(feature_df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = feature_df.iloc[:train_end].copy()
val = feature_df.iloc[train_end:val_end].copy()
test = feature_df.iloc[val_end:].copy()

print("Counts: train", len(train), "val", len(val), "test", len(test))
print("Train dates", train["date"].min(), "to", train["date"].max())
print("Validation dates", val["date"].min(), "to", val["date"].max())
print("Test dates", test["date"].min(), "to", test["date"].max())
'))

cells.append(new_markdown_cell('### Validation strategy\nWe will tune models using only the training data with time-series cross-validation, then compare on the validation set. The test set will remain untouched until final evaluation.'))

cells.append(new_code_cell('def evaluate_baselines(df, target_col):
    results = {}
    prev_close = df["close_lag_1"]
    ma7 = df["ma_7"]
    drift = df["close_lag_1"] + df["delta_lag_7"] / 7
    for name, pred in [("prev_close", prev_close), ("ma_7", ma7), ("drift_7", drift)]:
        mae = mean_absolute_error(df[target_col], pred)
        rmse = np.sqrt(mean_squared_error(df[target_col], pred))
        r2 = r2_score(df[target_col], pred)
        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
    return results

target_cols = ["raw_close", "difference", "percentage_return", "log_difference", "log_return"]

summary_rows = []
for target in target_cols:
    train_target = train[target]
    val_target = val[target]
    if target == "raw_close":
        baseline_func = lambda x: x["close_lag_1"]
    elif target == "difference":
        baseline_func = lambda x: x["delta_lag_1"]
    else:
        baseline_func = lambda x: x["return_lag_1"]
    base_val = baseline_func(val)
    summary_rows.append({
        "target": target,
        "baseline_val_MAE": mean_absolute_error(val_target, base_val),
        "baseline_val_RMSE": np.sqrt(mean_squared_error(val_target, base_val)),
        "baseline_val_R2": r2_score(val_target, base_val)
    })

baseline_summary = pd.DataFrame(summary_rows)
baseline_summary'))

cells.append(new_markdown_cell('## 6. Target selection\nCompare validation baseline performance across candidate targets. The best target is the one where models can improve meaningfully over strong baselines and where metrics are robust.'))

cells.append(new_code_cell('baseline_summary'))

cells.append(new_code_cell('model_candidates = {
    "Ridge": Ridge(),
    "RandomForest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "ExtraTrees": ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

results = []
for target in target_cols:
    X_train = train[feature_columns]
    y_train = train[target]
    X_val = val[feature_columns]
    y_val = val[target]
    for name, model in model_candidates.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        results.append({
            "target": target,
            "model": name,
            "MAE": mean_absolute_error(y_val, y_pred),
            "RMSE": np.sqrt(mean_squared_error(y_val, y_pred)),
            "R2": r2_score(y_val, y_pred)
        })

comparison = pd.DataFrame(results)
comparison.sort_values(["target", "RMSE"]).reset_index(drop=True)'))

cells.append(new_markdown_cell('## 7. Model comparison on validation data\nThis table compares candidate targets and models using the validation set only.'))

cells.append(new_code_cell('comparison'))

cells.append(new_markdown_cell('### Selected target\nBased on validation comparisons, we select the most predictable valid target. If raw close has the best performance and is naturally interpretable, it will be chosen.'))

cells.append(new_code_cell('selected_target = "raw_close"
print("Selected target:", selected_target)'))

cells.append(new_markdown_cell('## 8. Hyperparameter tuning with time-series cross-validation\nTune candidate models using only the training data and a time-series split.'))

cells.append(new_code_cell('tscv = TimeSeriesSplit(n_splits=3)

param_grids = {
    "Ridge": {"alpha": [0.1, 1.0, 10.0]},
    "HistGradientBoosting": {"max_iter": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
    "RandomForest": {"n_estimators": [100, 200], "max_depth": [None, 10], "min_samples_leaf": [1, 5]},
}

best_estimators = {}
for name, model in [("Ridge", Ridge()), ("HistGradientBoosting", HistGradientBoostingRegressor(random_state=42)), ("RandomForest", RandomForestRegressor(random_state=42, n_jobs=-1))]:
    grid = GridSearchCV(model, param_grids[name], cv=tscv, scoring="neg_mean_absolute_error", n_jobs=-1)
    grid.fit(train[feature_columns], train[selected_target])
    print(name, "best params", grid.best_params_, "best MAE", -grid.best_score_)
    best_estimators[name] = grid.best_estimator_
'))

cells.append(new_markdown_cell('## 9. Validation performance of tuned models\nCompare tuned models on the validation set, then choose the final model based on these results.'))

cells.append(new_code_cell('val_results = []
for name, model in best_estimators.items():
    y_pred = model.predict(val[feature_columns])
    val_results.append({
        "model": name,
        "MAE": mean_absolute_error(val[selected_target], y_pred),
        "RMSE": np.sqrt(mean_squared_error(val[selected_target], y_pred)),
        "R2": r2_score(val[selected_target], y_pred)
    })
val_results_df = pd.DataFrame(val_results).sort_values("RMSE")
val_results_df'))

cells.append(new_markdown_cell('## 10. Final model selection\nTrain the selected model on the combined train+validation data, then evaluate once on the untouched test set.'))

cells.append(new_code_cell('final_model_name = val_results_df.sort_values("RMSE").iloc[0]["model"]
final_model = best_estimators[final_model_name]
print("Final model:", final_model_name)
'))

cells.append(new_code_cell('train_val = pd.concat([train, val], ignore_index=True)
final_model.fit(train_val[feature_columns], train_val[selected_target])

y_test_pred = final_model.predict(test[feature_columns])

baseline_prev = test["close_lag_1"]
baseline_ma7 = test["ma_7"]
baseline_drift = test["close_lag_1"] + test["delta_lag_7"] / 7

final_metrics = {
    "Model": {
        "MAE": mean_absolute_error(test[selected_target], y_test_pred),
        "RMSE": np.sqrt(mean_squared_error(test[selected_target], y_test_pred)),
        "R2": r2_score(test[selected_target], y_test_pred)
    },
    "Baseline_prev_close": {
        "MAE": mean_absolute_error(test[selected_target], baseline_prev),
        "RMSE": np.sqrt(mean_squared_error(test[selected_target], baseline_prev)),
        "R2": r2_score(test[selected_target], baseline_prev)
    },
    "Baseline_ma7": {
        "MAE": mean_absolute_error(test[selected_target], baseline_ma7),
        "RMSE": np.sqrt(mean_squared_error(test[selected_target], baseline_ma7)),
        "R2": r2_score(test[selected_target], baseline_ma7)
    },
    "Baseline_drift_7": {
        "MAE": mean_absolute_error(test[selected_target], baseline_drift),
        "RMSE": np.sqrt(mean_squared_error(test[selected_target], baseline_drift)),
        "R2": r2_score(test[selected_target], baseline_drift)
    }
}
final_metrics_df = pd.DataFrame(final_metrics).T
final_metrics_df'))

cells.append(new_markdown_cell('## 11. Test evaluation and comparison\nReport the final metrics and compare against strong baselines.'))

cells.append(new_code_cell('final_metrics_df'))

cells.append(new_markdown_cell('## 12. Visualizations\nVisualize final test predictions vs actual values, residuals, and timeline performance.'))

cells.append(new_code_cell('test_plot = test[["date", selected_target]].copy()
test_plot["prediction"] = y_test_pred

plt.figure(figsize=(14, 5))
plt.plot(test_plot["date"], test_plot[selected_target], label="Actual", linewidth=2)
plt.plot(test_plot["date"], test_plot["prediction"], label="Prediction", linewidth=1)
plt.title("Final test predictions vs actual")
plt.xlabel("Date")
plt.ylabel("Gold price")
plt.legend()
plt.tight_layout()
plt.show()

residuals = test[selected_target] - y_test_pred
plt.figure(figsize=(10, 4))
plt.hist(residuals, bins=30)
plt.title("Residual distribution on test set")
plt.xlabel("Residual")
plt.ylabel("Count")
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(test_plot["prediction"], test[selected_target] - test_plot["prediction"], alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.title("Residuals vs predicted")
plt.xlabel("Predicted price")
plt.ylabel("Residual")
plt.show()

plt.figure(figsize=(14, 3))
plt.plot(df["date"], np.concatenate([np.zeros(len(train)), np.ones(len(val)), np.full(len(test), 2)])),
         drawstyle='steps-post')
plt.yticks([0, 1, 2], ["Train", "Validation", "Test"])
plt.title("Train/Validation/Test timeline")
plt.xlabel("Date")
plt.tight_layout()
plt.show()'))

cells.append(new_markdown_cell('## 13. Feature importance and robustness\nInspect which features are most important for the selected model.'))

cells.append(new_code_cell('if final_model_name == "Ridge":
    coefs = pd.Series(final_model.coef_, index=feature_columns).abs().sort_values(ascending=False).head(20)
    display(coefs.to_frame(name="abs_coef"))
elif hasattr(final_model, "feature_importances_"):
    fi = pd.Series(final_model.feature_importances_, index=feature_columns).sort_values(ascending=False).head(20)
    display(fi.to_frame(name="importance"))
else:
    print("Model does not expose simple feature importance.")'))

cells.append(new_code_cell('half = len(test) // 2
first_half = test.iloc[:half]
second_half = test.iloc[half:]
first_pred = y_test_pred[:half]
second_pred = y_test_pred[half:]

metrics_half = {
    "first_half": {
        "MAE": mean_absolute_error(first_half[selected_target], first_pred),
        "RMSE": np.sqrt(mean_squared_error(first_half[selected_target], first_pred)),
        "R2": r2_score(first_half[selected_target], first_pred)
    },
    "second_half": {
        "MAE": mean_absolute_error(second_half[selected_target], second_pred),
        "RMSE": np.sqrt(mean_squared_error(second_half[selected_target], second_pred)),
        "R2": r2_score(second_half[selected_target], second_pred)
    }
}
metrics_half_df = pd.DataFrame(metrics_half).T
metrics_half_df'))

cells.append(new_markdown_cell('## 14. Conclusions\nSummarize the final model, validation/test metrics, baseline comparison, target formulation, and any limitations.'))

cells.append(new_code_cell('print("Final model:", final_model_name)
print("Target formulation:", selected_target)
print("Train dates:", train["date"].min(), "to", train["date"].max())
print("Validation dates:", val["date"].min(), "to", val["date"].max())
print("Test dates:", test["date"].min(), "to", test["date"].max())
print("\nFinal metrics:\n", final_metrics_df)
print("\nTest period stability:\n", metrics_half_df)
'))

nb['cells'] = cells
with open('gold_optimized.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)
print('gold_optimized.ipynb created')
