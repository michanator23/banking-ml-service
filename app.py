import os
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://fastapi:8000/api/v1/predict-batch")
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

st.set_page_config(page_title="Bank Churn Dashboard", layout="wide")
st.title("🏦 Анализ оттока клиентов банка")
st.markdown("Загрузите CSV-файл с данными клиентов для получения прогнозов и анализа рисков.")

if DEMO_MODE:
    st.info("🧪 Включен ДЕМО-РЕЖИМ. Данные генерируются локально (бэкенд не используется).")

uploaded_file = st.file_uploader("Выберите CSV файл", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Файл загружен! Найдено {len(df)} клиентов.")
        uploaded_file.seek(0)

        with st.spinner("Отправка данных в модель..."):
            if DEMO_MODE:
                data = {
                    "clients_at_risk": 2,
                    "total_sum_at_risk": 1250000.00,
                    "predictions": [
                        {"client_id": 1, "risk_level": "High", "shap_factors": ["Высокий возраст", "Низкий баланс", "Частые жалобы"]},
                        {"client_id": 2, "risk_level": "Medium", "shap_factors": ["Мало продуктов", "Снижение активности", "Средний доход"]},
                        {"client_id": 3, "risk_level": "Low", "shap_factors": ["Высокий баланс", "Лояльный клиент", "Долгий срок"]},
                        {"client_id": 4, "risk_level": "High", "shap_factors": ["Кредитная нагрузка", "Низкий рейтинг", "Нет ипотеки"]},
                        {"client_id": 5, "risk_level": "Low", "shap_factors": ["Активный клиент", "Без жалоб", "Хорошая история"]}
                    ]
                }
            else:
                try:
                    files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
                    response = requests.post(API_URL, files=files, timeout=30)
                    response.raise_for_status()
                    data = response.json()
                except requests.exceptions.ConnectionError:
                    st.error("❌ Ошибка соединения с API. Убедитесь, что сервер FastAPI запущен.")
                    st.stop()
                except requests.exceptions.Timeout:
                    st.error("⏳ Превышено время ожидания ответа от сервера FastAPI.")
                    st.stop()
                except Exception as e:
                    st.error(f"❌ Ошибка при обработке ответа API: {e}")
                    st.stop()

            col1, col2 = st.columns(2)
            with col1:
                st.metric(label="Клиенты в зоне риска", value=f"{data.get('clients_at_risk', 0)} чел.")
            with col2:
                st.metric(label="Сумма под угрозой", value=f"${data.get('total_sum_at_risk', 0):,.2f}")

            st.subheader("Список клиентов")
            predictions = data.get("predictions", [])

            if predictions:
                df_res = pd.DataFrame(predictions)

                # Фильтр по уровню риска (по ТЗ)
                if "risk_level" in df_res.columns:
                    risk_options = df_res["risk_level"].unique().tolist()
                    selected_risks = st.multiselect(
                        "Фильтр по уровню риска:",
                        options=risk_options,
                        default=risk_options
                    )
                    df_filtered = df_res[df_res["risk_level"].isin(selected_risks)]
                else:
                    df_filtered = df_res

                def color_risk(val):
                    val_str = str(val).lower()
                    if val_str in ["high", "красный"]:
                        return "color: red; font-weight: bold;"
                    elif val_str in ["medium", "желтый"]:
                        return "color: orange; font-weight: bold;"
                    return "color: green; font-weight: bold;"

                if "risk_level" in df_filtered.columns:
                    st.dataframe(
                        df_filtered.style.map(color_risk, subset=["risk_level"]),
                        width="stretch"  # <--- было use_container_width=True
                    )
                else:
                    st.dataframe(df_filtered, width="stretch")  # <--- было use_container_width=True


                st.subheader("Детальный просмотр причин риска")
                id_col = "client_id" if "client_id" in df_filtered.columns else (df_filtered.columns[0] if len(df_filtered.columns) > 0 else None)

                if id_col and not df_filtered.empty:
                    selected_client = st.selectbox("Выберите ID клиента", df_filtered[id_col])
                    if selected_client is not None:
                        client_data = df_filtered[df_filtered[id_col] == selected_client].iloc[0]
                        st.info(f"**Клиент {selected_client}** — Уровень риска: **{client_data.get('risk_level', 'N/A')}**")
                        st.write("**Топ-3 причины ухода (SHAP):**")

                        factors = client_data.get("shap_factors", [])
                        if factors:
                            for i, factor in enumerate(factors[:3], 1):
                                st.write(f"{i}. {factor}")
                        else:
                            st.write("Причины не переданы API.")
                else:
                    st.info("Нет клиентов, подходящих под выбранный фильтр.")
            else:
                st.write("Нет данных для отображения.")

    except Exception as e:
        st.error(f"Ошибка при чтении файла: {e}")
