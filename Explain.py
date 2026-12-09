from catboost import CatBoostClassifier
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

if __name__ == '__main__':
    # Загружаем данные и повторяем сплит
    df = pd.read_csv('bank_churners_clean.csv')

    X = df.drop(columns=['Target', 'Attrition_Flag'])
    y = df['Target']

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Загружаем модель из файла
    model = CatBoostClassifier()
    model.load_model('churn_model.cbm')

    # Инициализируем explainer и считаем значения Шепли на тесте
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Строим график "пчелиный рой" и сохраняем файл
    plt.figure(figsize=(10,8))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('shap_summary.png', dpi=300, bbox_inches='tight')
    plt.close()

    print('График сохранен в shap_summary.png')
    importances = model.get_feature_importance(prettified=True)
    print(importances)