"""
╔══════════════════════════════════════════════════════════╗
║   Sales & Demand Forecasting System                      ║
║   Machine Learning Task 1 (2026) — Future Interns        ║
╚══════════════════════════════════════════════════════════╝
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')


# ══════════════════════════════════════════════════════════════
#  STEP 1: DATA GENERATION (replace with pd.read_csv for real data)
# ══════════════════════════════════════════════════════════════

def generate_synthetic_sales(start='2022-01-01', end='2024-12-31', seed=42):
    """Generate realistic retail sales data with trend, seasonality, and noise."""
    np.random.seed(seed)
    dates = pd.date_range(start=start, end=end, freq='D')
    n = len(dates)
    trend   = np.linspace(1000, 1600, n)
    weekly  = pd.Series(dates).dt.dayofweek.map(
        {0:0.85, 1:0.88, 2:0.90, 3:0.92, 4:1.05, 5:1.30, 6:1.25}).values
    monthly = pd.Series(dates).dt.month.map(
        {1:0.80, 2:0.82, 3:0.90, 4:0.95, 5:1.00, 6:1.05,
         7:1.10, 8:1.08, 9:1.00, 10:1.05, 11:1.15, 12:1.50}).values
    holiday = np.ones(n)
    for i, d in enumerate(dates):
        if d.month == 12 and d.day in range(20, 32): holiday[i] = 1.8
        if d.month == 11 and d.day in range(24, 30): holiday[i] = 1.6
        if d.month == 1  and d.day in range(1, 4):  holiday[i] = 0.6
    sales = trend * weekly * monthly * holiday + np.random.normal(0, 50, n)
    return pd.DataFrame({'Date': dates, 'Sales': np.clip(sales, 100, None).round(2)})


# ══════════════════════════════════════════════════════════════
#  STEP 2: DATA CLEANING
# ══════════════════════════════════════════════════════════════

def clean_data(df):
    """Clean and validate sales dataframe."""
    df = df.copy().sort_values('Date').reset_index(drop=True)
    df['Date']  = pd.to_datetime(df['Date'])
    df['Sales'] = pd.to_numeric(df['Sales'], errors='coerce')
    # Fill missing via interpolation
    missing = df['Sales'].isnull().sum()
    if missing > 0:
        print(f"  ⚠ Interpolating {missing} missing values")
        df['Sales'] = df['Sales'].interpolate(method='time')
    # Remove negative values
    df = df[df['Sales'] >= 0]
    print(f"  ✔ Cleaned data: {len(df)} rows, date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ══════════════════════════════════════════════════════════════
#  STEP 3: FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════

FEATURE_COLS = [
    'Year','Month','Day','DayOfWeek','WeekOfYear','Quarter',
    'IsWeekend','DayOfYear','TimeIndex',
    'Lag7','Lag14','Lag30','Roll7','Roll30',
    'SinMonth','CosMonth','SinDOW','CosDOW',
]

def engineer_features(df):
    """Create time-based and lag features for ML models."""
    df = df.copy()
    df['Year']       = df['Date'].dt.year
    df['Month']      = df['Date'].dt.month
    df['Day']        = df['Date'].dt.day
    df['DayOfWeek']  = df['Date'].dt.dayofweek
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Quarter']    = df['Date'].dt.quarter
    df['IsWeekend']  = (df['DayOfWeek'] >= 5).astype(int)
    df['DayOfYear']  = df['Date'].dt.dayofyear
    df['TimeIndex']  = (df['Date'] - df['Date'].min()).dt.days
    # Lag features
    df['Lag7']  = df['Sales'].shift(7)
    df['Lag14'] = df['Sales'].shift(14)
    df['Lag30'] = df['Sales'].shift(30)
    # Rolling means
    df['Roll7']  = df['Sales'].shift(1).rolling(7).mean()
    df['Roll30'] = df['Sales'].shift(1).rolling(30).mean()
    # Cyclical encodings
    df['SinMonth'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['CosMonth'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['SinDOW']   = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['CosDOW']   = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    return df.dropna().reset_index(drop=True)


# ══════════════════════════════════════════════════════════════
#  STEP 4: TRAIN & EVALUATE MODELS
# ══════════════════════════════════════════════════════════════

def train_models(train, test):
    """Train multiple models and return evaluation results."""
    X_train, y_train = train[FEATURE_COLS], train['Sales']
    X_test,  y_test  = test[FEATURE_COLS],  test['Sales']

    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest':     RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                                       max_depth=5, random_state=42),
    }
    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        results[name] = {
            'model': model,
            'preds': preds,
            'MAE':  mean_absolute_error(y_test, preds),
            'RMSE': np.sqrt(mean_squared_error(y_test, preds)),
            'R2':   r2_score(y_test, preds),
            'MAPE': np.mean(np.abs((y_test - preds) / y_test)) * 100,
        }
        print(f"  {name:25s} MAE={results[name]['MAE']:7.1f}  "
              f"RMSE={results[name]['RMSE']:7.1f}  "
              f"R²={results[name]['R2']:.4f}  MAPE={results[name]['MAPE']:.2f}%")
    return results


# ══════════════════════════════════════════════════════════════
#  STEP 5: FORECAST FUTURE DATES
# ══════════════════════════════════════════════════════════════

def forecast_future(df, model, days=30):
    """Iteratively forecast `days` future dates using the trained model."""
    last   = df['Date'].max()
    future = pd.date_range(last + pd.Timedelta(days=1), periods=days)
    ext    = pd.concat([df, pd.DataFrame({'Date': future, 'Sales': np.nan})],
                       ignore_index=True)
    for i in range(len(df), len(ext)):
        d = ext.iloc[i]['Date']
        row = {
            'Year': d.year, 'Month': d.month, 'Day': d.day,
            'DayOfWeek': d.dayofweek,
            'WeekOfYear': d.isocalendar()[1],
            'Quarter': (d.month - 1) // 3 + 1,
            'IsWeekend': int(d.dayofweek >= 5),
            'DayOfYear': d.timetuple().tm_yday,
            'TimeIndex': (d - df['Date'].min()).days,
            'Lag7':  ext.iloc[i-7]['Sales'],
            'Lag14': ext.iloc[i-14]['Sales'],
            'Lag30': ext.iloc[i-30]['Sales'],
            'Roll7': ext.iloc[max(0, i-7):i]['Sales'].mean(),
            'Roll30': ext.iloc[max(0, i-30):i]['Sales'].mean(),
            'SinMonth': np.sin(2 * np.pi * d.month / 12),
            'CosMonth': np.cos(2 * np.pi * d.month / 12),
            'SinDOW': np.sin(2 * np.pi * d.dayofweek / 7),
            'CosDOW': np.cos(2 * np.pi * d.dayofweek / 7),
        }
        X = np.array([[row[f] for f in FEATURE_COLS]])
        ext.at[i, 'Sales'] = model.predict(X)[0]

    return ext[ext['Date'] > last].copy()


# ══════════════════════════════════════════════════════════════
#  MAIN PIPELINE
# ══════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*60)
    print("  Sales Forecasting Pipeline")
    print("="*60)

    print("\n[1] Generating / Loading Data...")
    df_raw = generate_synthetic_sales()
    # For real data: df_raw = pd.read_csv('your_data.csv')

    print("\n[2] Cleaning Data...")
    df_clean = clean_data(df_raw)

    print("\n[3] Engineering Features...")
    df_feat = engineer_features(df_clean)
    print(f"  ✔ {len(FEATURE_COLS)} features created")

    print("\n[4] Splitting Train / Test (last 90 days = test)...")
    split = df_feat['Date'].max() - pd.Timedelta(days=90)
    train = df_feat[df_feat['Date'] <= split]
    test  = df_feat[df_feat['Date'] >  split]
    print(f"  Train: {len(train)} rows  |  Test: {len(test)} rows")

    print("\n[5] Training & Evaluating Models...")
    results = train_models(train, test)

    best_name = min(results, key=lambda k: results[k]['MAPE'])
    print(f"\n  ✅ Best model: {best_name} (MAPE = {results[best_name]['MAPE']:.2f}%)")

    print("\n[6] Generating 30-Day Forecast...")
    forecast = forecast_future(df_feat, results[best_name]['model'], days=30)
    forecast.to_csv('forecast_output.csv', index=False)
    print(f"  Forecast saved to forecast_output.csv")
    print(f"  Projected total (30 days): ${forecast['Sales'].sum():,.0f}")
    print(f"  Projected daily average:  ${forecast['Sales'].mean():,.0f}")

    print("\n[7] Exporting Results...")
    metrics_out = pd.DataFrame(
        {k: {m: results[k][m] for m in ['MAE','RMSE','R2','MAPE']} for k in results}).T
    metrics_out.to_csv('model_metrics.csv')
    print("  model_metrics.csv saved\n")
    print("="*60)
    print("  Pipeline complete!")
    print("="*60 + "\n")
