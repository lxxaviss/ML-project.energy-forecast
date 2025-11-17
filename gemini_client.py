import os
import requests

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_API_URL = "https://api.deepmind.com/v1/engines/text-bison-001:generate"

def ai_analysis_gemini(prompt: str) -> str:
    if not GEMINI_API_KEY:
        return "ИИ-чат недоступен. Укажите GEMINI_API_KEY в .env"
    
    headers = {"Authorization": f"Bearer {GEMINI_API_KEY}"}
    data = {
        "prompt": prompt,
        "temperature": 0.5,
        "max_output_tokens": 300
    }
    
    try:
        response = requests.post(GEMINI_API_URL, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result["candidates"][0]["content"]
    except Exception as e:
        return f"Ошибка Gemini API: {e}"
