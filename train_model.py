import os
import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib

logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "model.pkl"
METRICS_PATH = ROOT / "metrics.json"

POWER_FILE = DATA_DIR / "household_power_consumption.txt"
CITIES_FILE = DATA_DIR / "kz.csv"

def load_power_data(path: Path):
    df = pd.read_csv(path, sep=';', low_memory=False)
    df.replace('?', pd.NA, inplace=True)
    df = df[['Date', 'Time', 'Global_active_power']].dropna()
    df['Global_active_power'] = df['Global_active_power'].astype(float)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], dayfirst=True, errors='coerce')
    df = df.dropna(subset=['DateTime'])
    df = df.set_index('DateTime')
    df = df[['Global_active_power']].resample('h').mean().ffill()

    df = df.iloc[-5000:]
    logger.info(f"Энергетические данные загружены: {df.shape}")
    return df

def load_city_data(path: Path):
    df = pd.read_csv(path)
    df = df.sample(30, random_state=42)  
    return df[['city', 'lat', 'lng', 'population']]

def create_features(df_power, df_cities):
    X_time = pd.DataFrame(index=df_power.index)
    X_time['hour'] = df_power.index.hour
    X_time['day'] = df_power.index.day
    X_time['weekday'] = df_power.index.weekday
    X_time['month'] = df_power.index.month
    X_time['lag_1'] = df_power['Global_active_power'].shift(1)
    X_time['lag_24'] = df_power['Global_active_power'].shift(24)
    X_time['rolling_24_mean'] = df_power['Global_active_power'].rolling(24, min_periods=1).mean()
    X_time = X_time.dropna()
    y = df_power['Global_active_power'].loc[X_time.index]

    city_features, city_names = [], []
    for _, row in df_cities.iterrows():
        feat = X_time.copy()
        feat['lat'] = row['lat']
        feat['lng'] = row['lng']
        feat['population'] = row['population']
        city_features.append(feat)
        city_names.extend([row['city']] * len(feat))

    X = pd.concat(city_features, axis=0)
    y_full = pd.concat([y] * len(df_cities), axis=0)
    X['city'] = city_names
    return X, y_full

def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X.drop(columns=['city']), y, test_size=0.2, shuffle=False, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=50, max_depth=8, n_jobs=-1, random_state=42
    )
    logger.info("Обучение модели (ускоренный режим)...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    metrics = {"MAE": mae, "RMSE": rmse}
    logger.info(f"MAE={mae:.4f}, RMSE={rmse:.4f}")
    return model, metrics

def save_results(model, metrics):
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"✅ Модель сохранена в {MODEL_PATH}")
    logger.info(f"📊 Метрики сохранены в {METRICS_PATH}")

def main():
    df_power = load_power_data(POWER_FILE)
    df_cities = load_city_data(CITIES_FILE)
    X, y = create_features(df_power, df_cities)
    model, metrics = train_model(X, y)
    save_results(model, metrics)

if __name__ == "__main__":
    main()
