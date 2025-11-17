Прогноз энергопотребления по городам Казахстана 
Академический проект для прогнозирования потребления электроэнергии на основе модели RandomForest и анализа текстовых запросов с помощью ИИ Gemini.
Проект позволяет:
Строить прогноз энергопотребления на следующие часы.
Визуализировать исторические данные энергопотребления.
Отображать карту потребления по городам Казахстана.
Задавать текстовые запросы ИИ Gemini и получать аналитические ответы.
Структура проекта
ML-project.energy-forecast/
│
├─ app.py
├─ gemini_client.py
├─ predict_power.py
├─ train_model.py
├─ model.pkl
├─ metrics.json
├─ .env
├─ data/
│   ├─ household_power_consumption.txt
│   └─ kz.csv
├─ requirements.txt
└─ README.md

Git Ignore

В проекте игнорируются:

venv/
.env
*.env
__pycache__/
*.pyc
*.pkl
*.joblib
*.h5
metrics.json
data/**/*.txt
data/**/*.csv
data/**/*.zip
.streamlit/
.DS_Store
.vscode/
.idea/
Игнорируются файлы виртуального окружения, секретные ключи, модели и конфиденциальные данные.
