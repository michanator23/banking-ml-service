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
        predictions.append(
            {
                'client_id': client_ids[i],
                "churn_probability": round(prob, 4),
                "is_churn": bool(prob >= 0.5),
                "risk_level": risk_level,
                "shap_factors": get_top_shap_factors(
                    shap_matrix[i], X_prepared.iloc[i]
                ),
            }

        )
    predictions.sort(key=lambda x: x["churn_probability"], reverse=True)

    return {
        'summary': {
            'total_clients': len(df),
            'clients_at_risk': clients_at_risk,
            'churn_rate_percent': round(clients_at_risk / len(df) * 100, 2),
            'amount_at_risk': amount_at_risk,
        },
        'predictions': predictions,
    }