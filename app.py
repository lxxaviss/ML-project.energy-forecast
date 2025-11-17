import streamlit as st
from datetime import datetime
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from dotenv import load_dotenv
import os
import logging

from predict_power import load_model, load_and_prepare_features, forecast
from gemini_client import ai_analysis_gemini


logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "model.pkl"
DATA_PATH = ROOT / "data" / "household_power_consumption.txt"


load_dotenv()

st.set_page_config(
    page_title="Прогноз энергопотребления по городам Казахстана",
    page_icon="⚡",
    layout="wide"
)

st.title("Прогноз потребления электроэнергии ")
st.write("Академический прогноз на основе модели RandomForest и анализа ИИ Gemini.")

# ==============================
# Загрузка модели и данных
# ==============================
try:
    model = load_model(MODEL_PATH)
    X, df = load_and_prepare_features(DATA_PATH)
except Exception as e:
    st.error(f"Ошибка при загрузке модели или данных: {e}")
    st.stop()

# ==============================
# Список городов (пример)
# ==============================
cities = ['Алматы', 'Астана', 'Шымкент', 'Караганда', 'Актобе']
selected_city = st.sidebar.selectbox("Выберите город", cities)


st.sidebar.header("Выбор периода")
start_date = st.sidebar.date_input("Начало периода", datetime(2010, 1, 1))
end_date = st.sidebar.date_input("Конец периода", datetime(2025, 12, 31))
start_datetime = pd.to_datetime(start_date)
end_datetime = pd.to_datetime(end_date) + pd.Timedelta(hours=23, minutes=59)
df_plot = df.loc[start_datetime:end_datetime]


st.sidebar.header("Прогноз")
steps = st.sidebar.number_input("Шаги прогноза (часов)", min_value=1, max_value=168, value=24)
preds = forecast(model, X, steps=steps)

st.subheader(f"Прогноз энергопотребления на следующие {steps} часов для города {selected_city}")
st.line_chart(preds)


st.subheader(f"Исторические данные энергопотребления для {selected_city}")
fig_hist = px.line(
    df_plot,
    x=df_plot.index,
    y='Global_active_power',
    labels={'Global_active_power': 'Энергопотребление (кВт)', 'index': 'Дата'}
)
st.plotly_chart(fig_hist, use_container_width=True)


st.subheader("Карта энергопотребления по городам Казахстана (примерные данные)")

city_coords = {
    'Алматы': [43.2383, 76.9455],
    'Астана': [51.1605, 71.4704],
    'Шымкент': [42.3417, 69.5901],
    'Караганда': [49.8067, 73.0853],
    'Актобе': [50.2839, 57.1669]
}

city_power = {
    city: df['Global_active_power'].mean() + np.random.randn() * 0.5
    for city in cities
}

map_df = pd.DataFrame({
    'Город': list(city_coords.keys()),
    'Широта': [coord[0] for coord in city_coords.values()],
    'Долгота': [coord[1] for coord in city_coords.values()],
    'Энергопотребление': list(city_power.values())
})

fig_map = px.scatter_mapbox(
    map_df,
    lat="Широта",
    lon="Долгота",
    size="Энергопотребление",
    color="Энергопотребление",
    hover_name="Город",
    hover_data={"Широта": False, "Долгота": False},
    color_continuous_scale=px.colors.sequential.Viridis,
    size_max=50,
    zoom=4
)
fig_map.update_layout(mapbox_style="open-street-map")
fig_map.update_layout(margin={"r":0,"t":0,"l":0,"b":0})
st.plotly_chart(fig_map, use_container_width=True)


st.subheader("Анализ текста с помощью ИИ")
user_input = st.text_input("Спроси что-то про энергопотребление")
if user_input:
    answer = ai_analysis_gemini(user_input)
    st.markdown(f"**Вопрос:** {user_input}")
    st.markdown(f"**Ответ ИИ:** {answer}")


st.markdown("""
Прогноз строится на основе модели RandomForest, обученной на исторических данных.
Использование ИИ Gemini позволяет анализировать текстовые запросы и давать интерпретации в академическом стиле.
Автор: Аспандияр  
Дата: 2025
""")
