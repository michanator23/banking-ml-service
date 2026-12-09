from catboost import CatBoostClassifier
import pandas as pd
from pandas.core.common import random_state
from sklearn.model_selection import train_test_split

if __name__ == '__main__':
    # Загрузка данных
    df = pd.read_csv('bank_churners_clean.csv')

    # Разделение данных
    X = df.drop(columns=['Target', 'Attrition_Flag'])
    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,random_state=42, stratify=y)

    cat_features = ['Gender',
        'Education_Level',
        'Marital_Status',
        'Income_Category',
        'Card_Category']


    model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.04,
        depth=6,
        cat_features=cat_features,
        auto_class_weights='Balanced',
        eval_metric='PRAUC',
        random_seed=42,
        verbose=100,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50,
    )

    from sklearn.metrics import (
        average_precision_score,
        classification_report,
        roc_auc_score,
    )

    # Получаем предсказания на тестовой выборке
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    roc_auc = roc_auc_score(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    print(X.columns.tolist())

    print(f'\nROC-AUC: {roc_auc:.4f}')
    print(f'PR-AUC: {pr_auc:.4f}\n')
    print('Подробный отчет по классам:')
    print(classification_report(y_test, y_pred))

    # 8. Сохраняем модель для бэкенда
    model.save_model("churn_model.cbm")
    print("Модель успешно сохранена в churn_model.cbm")