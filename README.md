# Bank Churn ML Service 🏦

Сервис для предсказания оттока клиентов банка. Проект состоит из ML-модели (CatBoost), REST API (FastAPI) и веб-интерфейса (Streamlit), упакованных в Docker.

## 🚀 Как запустить проект

Убедитесь, что у вас установлены **Docker** и **Docker Compose**.

1. Клонируйте репозиторий:
   ```bash
   git clone https://github.com/michanator23/banking-ml-service.git
   cd banking-ml-service
   ```

2. Создайте файл переменных окружения из шаблона:
   ```bash
   cp .env.example .env
   ```

3. Запустите проект одной командой:
   ```bash
   docker compose up -d --build
   ```

4. Откройте интерфейс в браузере:
   👉 [http://localhost:8501](http://localhost:8501)

5. Загрузите CSV-файл с данными клиентов и получите прогноз.

## 🔄 Переключение на реальный бэкенд (после готовности FastAPI)
1. В файле `.env` поменяйте `DEMO_MODE=false`.
2. В `docker-compose.yml` замените `condition: service_started` на `condition: service_healthy`.
3. Перезапустите сборку:
   ```bash
   docker compose up -d --build
   ```

## 🛠 Технологии
* **ML:** Python, CatBoost, SHAP, Pandas, Scikit-learn
* **Backend:** FastAPI, Uvicorn
* **Frontend:** Streamlit
* **Инфраструктура:** Docker, Docker Compose

## 📂 Структура проекта
* `app.py` — Интерфейс на Streamlit (фронтенд).
* `Dockerfile` — Multi-stage сборка контейнера для фронтенда.
* `docker-compose.yml` — Оркестрация контейнеров и сети.
* `.dockerignore` — Исключение лишних файлов из контекста сборки Docker.
* `.env.example` — Шаблон переменных окружения.
* `requirements.txt` — Python-зависимости для фронтенда.
* *(Папка `backend/` будет добавлена после завершения работы над API)*

## ⚠️ Статус проекта
* ✅ Фронтенд (Streamlit + Docker) — готов.
* 🔄 Бэкенд (FastAPI) — в разработке.
* 🔄 ML-модель (CatBoost) — в разработке.

---
*Проект разработан в рамках хакатона.*
