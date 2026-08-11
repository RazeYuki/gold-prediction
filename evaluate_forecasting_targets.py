import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

df = pd.read_csv('gold.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

def add_features(data):
    df = data.copy()
    lags = [1,2,3,5,7,14,21,30]
    for lag in lags:
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'return_lag_{lag}'] = df['close'].pct_change(lag)
        df[f'delta_lag_{lag}'] = df['close'].diff(lag)
    for w in [3,5,7,14,21,30,60]:
        df[f'ma_{w}'] = df['close'].rolling(w).mean()
        df[f'std_{w}'] = df['close'].rolling(w).std()
        df[f'min_{w}'] = df['close'].rolling(w).min()
        df[f'max_{w}'] = df['close'].rolling(w).max()
        df[f'range_{w}'] = df[f'max_{w}'] - df[f'min_{w}']
        df[f'ema_{w}'] = df['close'].ewm(span=w, adjust=False).mean()
        df[f'mom_{w}'] = df['close'] / df['close'].shift(w) - 1
    df['weekday'] = df['date'].dt.weekday
    df['month'] = df['date'].dt.month
    return df

print('initial rows', len(df))
print('date min/max', df['date'].min(), df['date'].max())
print('date diffs:\n', df['date'].diff().value_counts().head(10).to_string())
print('duplicates', df.duplicated().sum())

ndf = add_features(df)

for target in ['target_close','target_delta','target_return','target_logdiff','target_logreturn']:
    if target == 'target_close':
        ndf[target] = ndf['close'].shift(-1)
    elif target == 'target_delta':
        ndf[target] = ndf['close'].shift(-1) - ndf['close']
    elif target == 'target_return':
        ndf[target] = ndf['close'].pct_change().shift(-1)
    elif target == 'target_logdiff':
        ndf[target] = np.log(ndf['close'].shift(-1)) - np.log(ndf['close'])
    elif target == 'target_logreturn':
        ndf[target] = np.log(ndf['close'].shift(-1) / ndf['close'])

features = [
    'close_lag_1','close_lag_2','close_lag_3','close_lag_5','close_lag_7','close_lag_14','close_lag_21','close_lag_30',
    'return_lag_1','return_lag_2','return_lag_3','return_lag_5','return_lag_7','return_lag_14','return_lag_21',
    'delta_lag_1','delta_lag_7','delta_lag_14','delta_lag_21',
    'ma_7','ma_14','ma_21','ma_30','ma_60',
    'std_7','std_14','std_21','std_30',
    'min_21','max_21','range_21',
    'ema_7','ema_14','ema_21',
    'mom_7','mom_14','mom_21',
    'weekday','month'
]

ndf = ndf.dropna().reset_index(drop=True)
print('after dropna', len(ndf), 'cols', len(ndf.columns))

n = len(ndf)
train_end = int(n*0.70)
val_end = int(n*0.85)
print('train', train_end, 'val', val_end, 'test', n-val_end)
print('train dates', ndf['date'].iloc[0], ndf['date'].iloc[train_end-1])
print('val dates', ndf['date'].iloc[train_end], ndf['date'].iloc[val_end-1])
print('test dates', ndf['date'].iloc[val_end], ndf['date'].iloc[-1])

models = [
    ('Ridge', Ridge()),
    ('RandomForest', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)),
    ('HistGB', HistGradientBoostingRegressor(random_state=42))
]

metrics = {}

for target in ['target_close','target_delta','target_return','target_logdiff','target_logreturn']:
    X = ndf[features]
    y = ndf[target]
    X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
    y_train, y_val, y_test = y.iloc[:train_end], y.iloc[train_end:val_end], y.iloc[val_end:]

    if target == 'target_close':
        baseline_val = X_val['close_lag_1']
        baseline_test = X_test['close_lag_1']
    elif target in ['target_delta','target_logdiff']:
        baseline_val = ndf['delta_lag_1'].iloc[train_end:val_end]
        baseline_test = ndf['delta_lag_1'].iloc[val_end:]
    else:
        baseline_val = ndf['return_lag_1'].iloc[train_end:val_end]
        baseline_test = ndf['return_lag_1'].iloc[val_end:]

    def metric_scores(y_true, y_pred):
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        return mae, rmse, r2

    print('\n===', target, '===')
    print('baseline val', metric_scores(y_val, baseline_val))
    print('baseline test', metric_scores(y_test, baseline_test))

    for name, model in models:
        model.fit(X_train, y_train)
        y_val_pred = model.predict(X_val)
        y_test_pred = model.predict(X_test)
        mae_val, rmse_val, r2_val = metric_scores(y_val, y_val_pred)
        mae_test, rmse_test, r2_test = metric_scores(y_test, y_test_pred)
        print(name, 'val', (round(mae_val,4), round(rmse_val,4), round(r2_val,4)), 'test', (round(mae_test,4), round(rmse_test,4), round(r2_test,4)))
        metrics[(target, name)] = {'val': (mae_val, rmse_val, r2_val), 'test': (mae_test, rmse_test, r2_test)}

print('\nDone')
