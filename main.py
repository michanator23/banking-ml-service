import io
from catboost import CatBoostClassifier
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import shap


# Создаем приложение FastAPI
app = FastAPI(title="Bank Churn Batch Prediction API", version="1.0.0")

# Разрешаем кросс-доменные запросы (CORS) для фронтенда
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Загружаем модель и SHAP-explainer один раз при старте сервера
model = CatBoostClassifier()
model.load_model('churn_model.cbm')
explainer = shap.TreeExplainer(model)

RAW_REQUIRED_COLS = [
    "Customer_Age",
    "Gender",
    "Dependent_count",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
]

MODEL_FEATURE_COLS = RAW_REQUIRED_COLS + [
    "Avg_Trans_Amt",
    "Ct_to_Amt_Chng_ratio",
    "Is_Zero_Revolving",
    "Zero_Dept_And_High_Contacts",
]

def validate_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    # Проверяем наличие всех 19 колонок
    missing_cols = [col for col in RAW_REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        raise HTTPException (
            status_code=400,
            detail=f'В CSV отсутствуют обязательные колонки {missing_cols}',
        )

    X = df[RAW_REQUIRED_COLS].copy()

    # Досчитываем созданные нами признаки
    X["Avg_Trans_Amt"] = X["Total_Trans_Amt"] / (X["Total_Trans_Ct"] + 1e-5)
    X["Ct_to_Amt_Chng_ratio"] = X["Total_Ct_Chng_Q4_Q1"] / (
        X["Total_Amt_Chng_Q4_Q1"] + 1e-5
        )
    X["Is_Zero_Revolving"] = (X["Total_Revolving_Bal"] == 0).astype(int)
    X["Zero_Dept_And_High_Contacts"] = (
            (X["Total_Revolving_Bal"] == 0) & (X["Contacts_Count_12_mon"] > 3)
        ).astype(int)

    return X[MODEL_FEATURE_COLS]

def get_top_shap_factors(
    shap_row: np.ndarray, feature_row: pd.Series, top_n: int=3) -> list[dict]:
    # Сортируем признаки по убыванию положительного вклада в отток
    top_indices = np.argsort(shap_row)[::-1][:top_n]
    factors = []
    for idx in top_indices:
        col_name = MODEL_FEATURE_COLS[idx]
        val = feature_row[col_name]
        # Приводим numpy-типы к стандартным типам Python для корректной сериализации в JSON
        if isinstance(val, (np.integer, np.floating)):
            val = round(float(val), 2)
        factors.append(
            {
                'feature': col_name,
                'value': val,
                'impact': round(float(shap_row[idx]), 4),
            }
        )
    return factors

FEATURE_LABELS_RU = {
    "Total_Trans_Ct": "Транзакций за год",
    "Total_Trans_Amt": "Сумма транзакций ($)",
    "Total_Revolving_Bal": "Остаток долга по карте ($)",
    "Total_Ct_Chng_Q4_Q1": "Динамика числа транзакций (Q4/Q1)",
    "Total_Amt_Chng_Q4_Q1": "Динамика суммы трат (Q4/Q1)",
    "Total_Relationship_Count": "Количество продуктов банка",
    "Contacts_Count_12_mon": "Обращений в поддержку за год",
    "Months_Inactive_12_mon": "Месяцев без активности",
    "Credit_Limit": "Кредитный лимит ($)",
    "Avg_Open_To_Buy": "Доступный остаток лимита ($)",
    "Avg_Utilization_Ratio": "Утилизация кредитного лимита",
    "Customer_Age": "Возраст клиента",
    "Dependent_count": "Количество иждивенцев",
    "Months_on_book": "Стаж клиента (мес.)",
    "Gender": "Пол клиента",
    "Education_Level": "Уровень образования",
    "Marital_Status": "Семейное положение",
    "Income_Category": "Категория дохода",
    "Card_Category": "Тип карты",
    "Avg_Trans_Amt": "Средний чек транзакции ($)",
    "Ct_to_Amt_Chng_ratio": "Соотношение динамики числа и суммы трат",
    "Is_Zero_Revolving": "Нулевой остаток долга по карте (флаг)",
    "Zero_Dept_And_High_Contacts": "Нулевой долг + частые обращения в поддержку",
}


def format_shap_list(raw_factors: list[dict], shap_row: np.ndarray) -> list[str]:
    # Считаем сумму только положительных вкладов (тех, что повышают риск оттока)
    shap_arr = np.asarray(shap_row, dtype=float)
    total_positive_impact = float(shap_arr[shap_arr > 0].sum())


    result = []
    for item in raw_factors[:3]:
        name = FEATURE_LABELS_RU.get(item["feature"], item["feature"])
        val = item["value"]
        # Убираем .0 у целых чисел (например, 37.0 -> 37)
        if isinstance(val, float) and val.is_integer():
            val = int(val)

        impact = item["impact"]
        if impact > 0 and total_positive_impact > 0:
            share = round(impact / total_positive_impact * 100)
            result.append(f"{name}: {val} (вклад в риск: {share}% от всех факторов риска)")
        else:
            result.append(f"{name}: {val} (снижает риск)")

    return result


@app.post('/api/v1/predict-batch')
async def predict_batch(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=400, detail="Поддерживаются только файлы формата .csv"
        )
    try:
        contents = await  file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(
            status_code=400, detail=f"Ошибка чтения CSV-файла: {str(e)}"
        )
    if df.empty:
        raise HTTPException(status_code=400, detail="Загруженный CSV-файл пуст")

    # 1. Валидируем и готовим признаки
    X_prepared = validate_and_prepare(df)

    # 2. Считаем вероятности и SHAP-значения для всего батча
    probas = model.predict_proba(X_prepared)[:, 1]
    shap_matrix = explainer.shap_values(X_prepared)

    # 3. Агрегированная аналитика
    is_churn_mask = probas >= 0.5
    clients_at_risk = int(is_churn_mask.sum())
    amount_at_risk = round(
        float(df.loc[is_churn_mask, "Total_Trans_Amt"].sum()), 2
    )

    # 4. Формируем список предиктов по каждому клиенту
    client_ids = (
        df['CLIENTNUM'].tolist()
        if 'CLIENTNUM' in df.columns
        else list (range(1, len(df) + 1))
    )

    predictions = []
    for i in range(len(df)):
        prob = float(probas[i])
        risk_level = 'High' if prob >= 0.7 else ('Medium' if prob >= 0.4 else 'Low')
        raw_factors = get_top_shap_factors(shap_matrix[i], X_prepared.iloc[i])
        predictions.append(
            {
                'client_id': client_ids[i],
                "churn_probability": round(prob, 4),
                "is_churn": bool(prob >= 0.5),
                "risk_level": risk_level,
                "shap_factors": format_shap_list(raw_factors, shap_matrix[i]),
            }
        )
    predictions.sort(key=lambda x: x["churn_probability"], reverse=True)

    return {
    "clients_at_risk": clients_at_risk,
    "total_sum_at_risk": round(float(amount_at_risk), 2),
    "summary": {
        "total_clients": len(df),
        "clients_at_risk": clients_at_risk,
        "churn_rate_percent": round(clients_at_risk / len(df) * 100, 2),
        "amount_at_risk": round(float(amount_at_risk), 2),
    },
    "predictions": predictions,
}