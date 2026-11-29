# Bank Churn ML Service 🏦

Сервис для предсказания оттока клиентов банка. Проект состоит из ML-модели (CatBoost), REST API (FastAPI) и веб-интерфейса (Streamlit), упакованных в Docker.

## 🚀 Как запустить проект

Убедитесь, что у вас установлены **Docker** и **Docker Compose**.

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/michanator23/banking-ml-service.git
   cd banking-ml-service
   ```

2. Запустите проект одной командой:
   ```bash
   docker compose up --build
   ```

3. Откройте интерфейс в браузере:
   👉 [http://localhost:8501](http://localhost:8501)

4. Загрузите CSV-файл с данными клиентов и получите прогноз.

## 🛠 Технологии
* **ML:** Python, CatBoost, SHAP, Pandas, Scikit-learn
* **Backend:** FastAPI, Uvicorn
* **Frontend:** Streamlit
* **Инфраструктура:** Docker, Docker Compose

## 📂 Структура проекта
* `app.py` — Интерфейс на Streamlit (фронтенд).
* `docker-compose.yml` — Оркестрация контейнеров.
* `Dockerfile` — Инструкция сборки контейнера для фронтенда.
* `requirements.txt` — Python-зависимости для фронтенда.
* *(Папка `backend/` будет добавлена после завершения работы над API)*

## ⚠️ Статус проекта
* ✅ Фронтенд (Streamlit + Docker) — готов.
* 🔄 Бэкенд (FastAPI) — в разработке.
* 🔄 ML-модель (CatBoost) — в разработке.

---
*Проект разработан в рамках хакатона.*