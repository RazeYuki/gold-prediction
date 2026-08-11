import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)

df = pd.read_csv('gold.csv')
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

# Build features only based on past data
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

# date features
[df.pop('year') if 'year' in df else None,
 df.pop('month') if 'month' in df else None,
 df.pop('day') if 'day' in df else None]

df['weekday'] = df['date'].dt.weekday
ndf = df.copy()

# targets
ndf['target_close'] = ndf['close'].shift(-1)
ndf['target_delta'] = ndf['close'].shift(-1) - ndf['close']
ndf['target_return'] = ndf['close'].pct_change().shift(-1)
ndf['target_logdiff'] = np.log(ndf['close'].shift(-1)) - np.log(ndf['close'])
ndf['target_logreturn'] = np.log(ndf['close'].shift(-1) / ndf['close'])

# useful features selection
features = [
    'close_lag_1','close_lag_2','close_lag_3','close_lag_5','close_lag_7','close_lag_14','close_lag_21','close_lag_30',
    'return_lag_1','return_lag_2','return_lag_3','return_lag_5','return_lag_7','return_lag_14','return_lag_21',
    'delta_lag_1','delta_lag_7','delta_lag_14','delta_lag_21',
    'ma_7','ma_14','ma_21','ma_30','ma_60',
    'std_7','std_14','std_21','std_30',
    'min_21','max_21','range_21',
    'ema_7','ema_14','ema_21',
    'mom_7','mom_14','mom_21',
    'weekday'
]

ndf = ndf.dropna().copy()
print('after dropna', len(ndf))

n = len(ndf)
train_end = int(n*0.70)
val_end = int(n*0.85)
print('train_end', train_end, 'val_end', val_end, 'test', n-val_end)
print('train dates', ndf['date'].iloc[0], ndf['date'].iloc[train_end-1])
print('val dates', ndf['date'].iloc[train_end], ndf['date'].iloc[val_end-1])
print('test dates', ndf['date'].iloc[val_end], ndf['date'].iloc[-1])

for target in ['target_close','target_delta','target_return','target_logdiff','target_logreturn']:
    print('\nTARGET', target)
    X = ndf[features]
    y = ndf[target]
    X_train, X_val, X_test = X.iloc[:train_end], X.iloc[train_end:val_end], X.iloc[val_end:]
    y_train, y_val, y_test = y.iloc[:train_end], y.iloc[train_end:val_end], y.iloc[val_end:]
    # learn on training; evaluate on val
    clf = Ridge()
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    print('Ridge', mean_absolute_error(y_val, y_pred), np.sqrt(mean_squared_error(y_val, y_pred)), r2_score(y_val, y_pred))
    clf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    print('RF', mean_absolute_error(y_val, y_pred), np.sqrt(mean_squared_error(y_val, y_pred)), r2_score(y_val, y_pred))
    clf = HistGradientBoostingRegressor(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_val)
    print('HGB', mean_absolute_error(y_val, y_pred), np.sqrt(mean_squared_error(y_val, y_pred)), r2_score(y_val, y_pred))
    if target == 'target_close':
        baseline = X_test['close_lag_1']
        baseline_val = X_val['close_lag_1']
    elif target in ['target_delta','target_logdiff']:
        baseline = ndf['delta_lag_1'].iloc[val_end:]
        baseline_val = ndf['delta_lag_1'].iloc[train_end:val_end]
    else:
        baseline = ndf['return_lag_1'].iloc[val_end:]
        baseline_val = ndf['return_lag_1'].iloc[train_end:val_end]
    print('baseline', mean_absolute_error(y_val, baseline_val), np.sqrt(mean_squared_error(y_val, baseline_val)), r2_score(y_val, baseline_val))
PY