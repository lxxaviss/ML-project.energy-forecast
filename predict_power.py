"""
Прогноз энергопотребления на основе обученной модели.
Автор: Аспандияр
Дата: 2025
"""

import logging
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model.pkl"
DATA_PATH = ROOT / "data" / "household_power_consumption.txt"

def load_model(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    model = joblib.load(model_path)
    model.n_jobs = 1
    logger.info(f"✅ Модель загружена из {model_path}")
    return model

def load_and_prepare_features(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Файл данных не найден: {path}")

    df = pd.read_csv(path, sep=';', low_memory=False)
    df.replace('?', pd.NA, inplace=True)
    df = df[['Date', 'Time', 'Global_active_power']].dropna()
    df['Global_active_power'] = df['Global_active_power'].astype(float)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['DateTime'])
    df = df.set_index('DateTime')
    df = df[['Global_active_power']].resample('h').mean().fillna(method='ffill')

    X = pd.DataFrame(index=df.index)
    X['hour'] = df.index.hour
    X['day'] = df.index.day
    X['weekday'] = df.index.weekday
    X['month'] = df.index.month
    X['lag_1'] = df['Global_active_power'].shift(1)
    X['lag_24'] = df['Global_active_power'].shift(24)
    X['rolling_24_mean'] = df['Global_active_power'].rolling(window=24, min_periods=1).mean()

    X["lat"] = 43.2383
    X["lng"] = 76.9455
    X["population"] = 2000000

    X = X.dropna()
    logger.info(f"🔧 Признаки подготовлены: {X.shape[0]} строк, {X.shape[1]} колонок")
    return X, df

def forecast(model, X: pd.DataFrame, steps: int = 24) -> pd.DataFrame:
    last_index = X.index[-1]
    preds = []
    X_future = X.copy()

    for i in range(steps):
        row = X_future.iloc[-1].copy()
        row_df = pd.DataFrame([row], columns=X.columns)
        y_pred = model.predict(row_df)[0]
        preds.append(y_pred)

        next_time = last_index + pd.Timedelta(hours=1)
        new_row = {
            'hour': next_time.hour,
            'day': next_time.day,
            'weekday': next_time.weekday(),
            'month': next_time.month,
            'lag_1': y_pred,
            'lag_24': X_future['lag_1'].iloc[-24] if len(X_future) >= 24 else y_pred,
            'rolling_24_mean': np.mean([*X_future['lag_1'].iloc[-23:], y_pred]) if len(X_future) >= 23 else y_pred,
            'lat': 43.2383,
            'lng': 76.9455,
            'population': 2000000
        }
        X_future.loc[next_time] = new_row
        last_index = next_time

    preds_series = pd.Series(
        preds,
        index=pd.date_range(start=X.index[-1] + pd.Timedelta(hours=1), periods=steps, freq='h'),
        name="Прогноз"
    )
    logger.info(f"📈 Прогноз рассчитан на {steps} часов вперёд.")
    return preds_series.to_frame()
