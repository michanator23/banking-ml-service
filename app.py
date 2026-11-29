import streamlit as st
import pandas as pd
import requests

# Адрес API (в Docker это имя сервиса, локально - localhost)
API_URL = "http://fastapi:8000/api/v1/predict-batch"

st.set_page_config(page_title="Bank Churn Dashboard", layout="wide")
st.title("🏦 Анализ оттока клиентов банка")
st.markdown("Загрузите CSV-файл с данными клиентов для получения прогнозов и анализа рисков.")

uploaded_file = st.file_uploader("Выберите CSV файл", type=["csv"])

if uploaded_file is not None:
    try:
        # Читаем файл для отображения
        df = pd.read_csv(uploaded_file)
        st.success(f"Файл загружен! Найдено {len(df)} клиентов.")
        
        # Сбрасываем указатель, чтобы отправить файл повторно
        uploaded_file.seek(0)
        
        with st.spinner("Отправка данных в модель..."):
            files = {"file": (uploaded_file.name, uploaded_file, "text/csv")}
            
            try:
                # Отправляем запрос к FastAPI Вани
                response = requests.post(API_URL, files=files)
                response.raise_for_status()
                data = response.json()
                
                # --- Метрики ---
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(label="Клиенты в зоне риска", value=f"{data.get('clients_at_risk', 0)} чел.")
                with col2:
                    st.metric(label="Сумма под угрозой", value=f"${data.get('total_sum_at_risk', 0):,.2f}")
                
                # --- Таблица ---
                st.subheader("Список клиентов")
                predictions = data.get('predictions', [])
                
                if predictions:
                    df_res = pd.DataFrame(predictions)
                    
                    def color_risk(val):
                        val_str = str(val).lower()
                        if val_str in ['high', 'красный']:
                            return 'color: red; font-weight: bold;'
                        elif val_str in ['medium', 'желтый']:
                            return 'color: orange; font-weight: bold;'
                        else:
                            return 'color: green; font-weight: bold;'
                    
                    if 'risk_level' in df_res.columns:
                        st.dataframe(df_res.style.map(color_risk, subset=['risk_level']), use_container_width=True)
                    else:
                        st.dataframe(df_res, use_container_width=True)
                    
                    # --- Детальный просмотр ---
                    st.subheader("Детальный просмотр причин риска")
                    id_col = 'client_id' if 'client_id' in df_res.columns else df_res.columns[0]
                    
                    if id_col in df_res.columns:
                        selected_client = st.selectbox("Выберите ID клиента", df_res[id_col])
                        if selected_client:
                            client_data = df_res[df_res[id_col] == selected_client].iloc[0]
                            st.info(f"**Клиент {selected_client}** — Уровень риска: **{client_data.get('risk_level', 'N/A')}**")
                            st.write("**Топ-3 причины ухода (SHAP):**")
                            
                            factors = client_data.get('shap_factors', [])
                            if factors:
                                for i, factor in enumerate(factors[:3], 1):
                                    st.write(f"{i}. {factor}")
                            else:
                                st.write("Причины не переданы API.")
                
            except requests.exceptions.ConnectionError:
                st.error("❌ Ошибка соединения с API. Убедитесь, что сервер FastAPI запущен.")
            except Exception as e:
                st.error(f"❌ Ошибка при обработке ответа API: {e}")

    except Exception as e:
        st.error(f"Ошибка при чтении файла: {e}")